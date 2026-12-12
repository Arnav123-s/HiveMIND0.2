"""Black-box Engine B policy tests, independent of the private P3b checkpoint."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess

import pytest

HERE = Path(__file__).resolve().parent


@pytest.fixture(scope="session")
def engine():
    subprocess.run(["make", "binary_engine"], cwd=HERE, check=True)
    return HERE / "binary_engine"


@pytest.fixture(scope="session")
def portable(tmp_path_factory):
    # Link the same baseline objects to a vector-free kernel object, even on an
    # AVX-512 host. This checks the real startup resolver and forced-path error.
    root = tmp_path_factory.mktemp("portable")
    for pattern in ("*.cpp", "*.h", "Makefile"):
        for src in HERE.glob(pattern):
            shutil.copy(src, root)
    subprocess.run(["make", "AVX512=0", "binary_engine"], cwd=root, check=True)
    return root / "binary_engine"


@pytest.fixture(scope="session")
def checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp("fixture")
    packed = root / "packed.bin"
    packed.write_bytes(bytes(10_616_832))
    scales = {"packed_sha256": hashlib.sha256(packed.read_bytes()).hexdigest()}
    shapes = [(2304, 768), (768, 768), (3072, 768), (768, 3072)]
    for i, shape in enumerate(shapes * 12):
        scales[f"layer_{i}_shape"] = shape
        scales[f"layer_{i}_alpha"] = [1] * shape[0]
        scales[f"layer_{i}_beta"] = [0] * shape[0]
    (root / "scales.json").write_text(json.dumps(scales))
    (root / "shared.bin").write_bytes(b"HMP3SH01" + struct.pack("<5I", 256, 768, 12, 12, 512)
                                      + bytes(235_008 * 4))
    return root


def invoke(engine, checkpoint, *extra, error=None):
    out = checkpoint / "out.json"
    cmd = [engine, "--plan", "--packed", checkpoint / "packed.bin",
           "--scales", checkpoint / "scales.json", "--shared", checkpoint / "shared.bin",
           "--json-out", out, *extra]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if error is not None:
        assert result.returncode == 1 and error in result.stderr, result
        assert "Loaded packed weights" not in result.stdout
        return
    assert result.returncode == 0, result.stderr
    return json.loads(out.read_text())


@pytest.mark.parametrize("bad", ["-1", "1e9", "123x", "18446744073709551616", ""])
def test_invalid_limit(engine, checkpoint, bad):
    invoke(engine, checkpoint, "--ram-cap-bytes", bad, error="unsigned decimal integer")


@pytest.mark.parametrize("limit", ["0", "1", "64000000"])
def test_refuse_before_loading(engine, checkpoint, limit):
    invoke(engine, checkpoint, "--packed", "missing", "--ram-cap-bytes", limit, error="RAM cap")


def test_sparse_files_rejected_before_read(engine, checkpoint, tmp_path):
    huge = tmp_path / "oversized"
    with huge.open("wb") as f:
        f.truncate(12_000_000_000)
    invoke(engine, checkpoint, "--scales", huge, error="RAM cap")
    invoke(engine, checkpoint, "--packed", huge, error="packed weights length")


def test_untrusted_shape_and_array_sizes(engine, checkpoint, tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"packed_sha256":"", "layer_0_shape":[1e30,768]}')
    invoke(engine, checkpoint, "--scales", path, error="Wrong shape")
    path.write_text('{"packed_sha256":"", "layer_0_shape":[2304,768,1]}')
    invoke(engine, checkpoint, "--scales", path, error="Too many values")


def test_default_and_clamped_cap(engine, checkpoint):
    for args in ([], ["--ram-cap-bytes", "12000000000"]):
        result = invoke(engine, checkpoint, "--threads", "1", *args)
        assert result["ram_cap_bytes"] <= 9_500_000_000
        assert 0 < result["reserved_bytes"] < result["ram_cap_bytes"]
        assert result["peak_rss_mib"] * 2**20 < result["ram_cap_bytes"]
        assert result["autotune_probes"] == 0


def test_fallback_and_unsupported_force(portable, checkpoint):
    result = invoke(portable, checkpoint, "--threads", "1")
    assert not result["has_avx512_vpopcntdq"]
    assert result["decode_backend"] == result["prefill_backend"] == "scalar_fallback"
    invoke(portable, checkpoint, "--eval-backend", "avx512", error="unavailable")
    subprocess.run([portable, "--self-test"], check=True)


def test_affinity_and_fixed_override(engine, checkpoint, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    result = invoke(engine, checkpoint, "--threads", "auto")
    assert result["worker_limit"] == result["threads_used"] == result["prefill_threads"] == 1
    assert result["physical_cores"] <= len(os.sched_getaffinity(0))
    invoke(engine, checkpoint, "--threads", "2", error="CPU limit")
    invoke(engine, checkpoint, "--threads", "-1", error="unsigned decimal integer")
    invoke(engine, checkpoint, "--bench-tokens", "513", error="bench-tokens")


@pytest.mark.parametrize("backend", ["scalar", "avx2"])
def test_forced_tuner_confirms_prefill_on_two_workers(engine, checkpoint, monkeypatch, backend):
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    host = invoke(engine, checkpoint, "--threads", "1")
    if host["worker_limit"] < 2 or (backend == "avx2" and not host["has_avx2"]):
        pytest.skip("requires two workers and the requested ISA")
    tuned = invoke(engine, checkpoint, "--eval-backend", backend, "--threads", "auto")
    expected = "scalar_fallback" if backend == "scalar" else backend
    assert tuned["decode_backend"] == tuned["prefill_backend"] == expected
    assert 1 <= tuned["threads_used"] <= 2 and 1 <= tuned["prefill_threads"] <= 2
    # Four warmed prefill visits per count and two decode visits per count.
    if tuned["autotune_seconds"] < 1.5:  # a slow host may hit the deadline
        assert tuned["autotune_probes"] >= 2 * (4 + 2) * 4
    assert not tuned["autotune_cached"] and tuned["autotune_seconds"] <= 2


def test_thread_gate_compares_independent_measurements():
    from device_plan import compare

    def trial(choice, rate):
        return {"decode_choice": choice, "decode_tok_s": rate}

    runs = {"scalar/1": [trial("scalar/1", 40.11)], "scalar/2": [trial("scalar/2", 22.15)]}
    fixed = list(runs)
    runs["auto"] = [trial("scalar/2", 42)]
    assert not compare(runs, "decode", "auto", fixed)["passed"]
    # One bad setting among fast trials must not disappear in the median.
    runs["auto"].extend([trial("scalar/1", 40)] * 4)
    assert not compare(runs, "decode", "auto", fixed)["passed"]
    runs["auto"] = [trial("scalar/1", 37)]
    assert not compare(runs, "decode", "auto", fixed)["passed"]
    runs["auto"] = [trial("scalar/1", 39)]
    assert compare(runs, "decode", "auto", fixed)["passed"]


def test_p3b_gate_rejects_missing_and_nonfinite_shards():
    from p3b_gate import BLOCKS, HASHES, SHARD, summarize

    rows = [dict(held_out_bpb_offset=i, held_out_bpb_blocks=SHARD,
                 packed_sha256=HASHES["p3b_packed_weights.bin"], bitplanes=16,
                 held_out_logits_sha256="0" * 64, held_out_total_nll=1)
            for i in range(0, BLOCKS, SHARD)]
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(rows[1:])
    rows[-1]["held_out_total_nll"] = float("nan")
    with pytest.raises(ValueError, match="inconsistent"):
        summarize(rows)


def test_page_rounded_workspace(engine, checkpoint):
    result = invoke(engine, checkpoint, "--threads", "1")
    assert result["workspace_aligned"] and result["workspace_alignment"] == 512 * 2**20
    assert result["workspace_bytes"] % os.sysconf("SC_PAGESIZE") == 0
    assert 55_050_240 < result["workspace_bytes"] < result["reserved_bytes"] <= 512_116_535


@pytest.mark.parametrize("cores", [1, 2, 4])
def test_all_isa_thread_choices_are_scored(monkeypatch, cores):
    import device_plan

    backends = ("scalar", "avx2", "avx512")
    speed = {"scalar": 10, "avx2": 20, "avx512": 30}

    def trial(common, cpus, flag, backend, thread_flag, threads, *args):
        assert len(cpus) == cores
        if backend == "auto":
            backend = "avx512"
        tuned = threads == "auto"
        n = cores if tuned else threads
        # Even a high auto rate can't excuse the wrong prefill choice.
        prefill = 1 if tuned and backend == "avx2" else n
        name = device_plan.BACKENDS[backend]
        return dict(physical_cores=cores, worker_limit=cores, decode_backend=name,
                    prefill_backend=name, threads_used=n, prefill_threads=prefill,
                    decode_logits_sha256="a" * 64, prefill_logits_sha256="b" * 64,
                    selected_decode_tok_s=n * speed[backend], selected_prefill_tok_s=n * speed[backend],
                    autotune_seconds=0, autotune_probes=int(tuned), peak_rss_mib=42)

    monkeypatch.setattr(device_plan, "launch", trial)
    result = device_plan.sweep([], list(range(cores)), cores, 5, 256, backends)
    scores = result["scores"]
    assert len(scores) == 8
    for mode in ("decode", "prefill"):
        assert scores[mode]["best"] == f"avx512/{cores}"
        for isa in backends:
            assert scores[f"{isa}_{mode}"]["best"] == f"{isa}/{cores}"
    assert scores["avx2_prefill"]["choice_ratios"] == [1 / cores] * 5
    assert result["passed"] == (cores == 1)
