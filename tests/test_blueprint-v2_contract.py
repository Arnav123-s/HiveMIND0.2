"""L1 blueprint-v2, CPU only. Run from the repository root.

    python -m pytest -q tests/test_blueprint-v2_contract.py
    HMB_CORE_MODULE=my_core python -m pytest -q tests/test_blueprint-v2_contract.py

A candidate implements the train.py chassis (see CONTRACT-REPORT.md). W13 is
actually exercised. Contract violations fail normally, including on 1e560f9.
Tests named negative inject faults and must PASS when those faults are caught.
"""
import ctypes
import gc
import hashlib
import importlib
import inspect
import io
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock
from concurrent.futures import ThreadPoolExecutor
from threading import Event

# Keep collection in other CPU test modules independent of this suite.
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
CPU = ROOT / "bench" / "cpu"
_original_path = sys.path[:]
_paths = [str(CPU), str(ROOT / "training" / "experiments"), str(ROOT / "tests")]
sys.path[:0] = _paths

import checkpoint_inputs
import engine_b
import ondevice
import p3_engine
import p3b_gate
import standalone
import train
import update_store as us
import test_update_store as store_cases

sys.path[:] = _original_path


@pytest.fixture(scope="module", autouse=True)
def cpu_only():
    threads, rng = torch.get_num_threads(), torch.get_rng_state()
    torch.set_num_threads(1)
    try:
        assert not torch.cuda.is_initialized()
        with pytest.MonkeyPatch.context() as patch:
            for path in reversed(_paths):
                patch.syspath_prepend(path)
            for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
                patch.setenv(name, "")
            yield
        assert not torch.cuda.is_initialized()
    finally:
        torch.set_num_threads(threads)
        torch.set_rng_state(rng)


@pytest.fixture(scope="module")
def native_build():
    subprocess.run(["make", "-C", str(CPU), "-j4", "standalone"], check=True)


@pytest.fixture(scope="module")
def core():
    return importlib.import_module(os.environ.get("HMB_CORE_MODULE", "train"))


# D03 · §2 and §4. Use full dimensions even for synthetic weights. Substitute
# the test export's *pins*, never the verification or loader implementations.
def _make_export(folder):
    rng = np.random.default_rng(7)
    packed = rng.bytes(10_616_832)
    digest = hashlib.sha256(packed).hexdigest()
    (folder / "p3b_packed_weights.bin").write_bytes(packed)
    meta = dict(n_layers=48, n_bits=84_934_656, packed_bytes=len(packed),
                n_scale_values=165_888, all_scales_finite=True, packed_sha256=digest)
    for i, (n, k) in enumerate(p3_engine.P3.shapes):
        prefix = f"layer_{i}_"
        a = rng.uniform(1.7, 2.0, n) / math.sqrt(k)
        meta[prefix + "shape"] = [n, k]
        meta[prefix + "alpha"] = a.tolist()
        meta[prefix + "beta"] = (-a / 2).tolist()
    (folder / "p3b_scales.json").write_text(json.dumps(meta))
    shared = {name: np.full(shape, float(name.endswith("weight")), np.float32)
              for name, shape in p3_engine.P3.shared_shapes.items()}
    shared["tok.weight"] = rng.normal(0, 768**-.5, (256, 768)).astype(np.float32)
    np.savez(folder / "p3b_fp32_tensors.npz", **shared)
    (folder / "p3b_eval_slice.bin").write_bytes(rng.bytes(2**21))
    (folder / "p3b_summary.json").write_text(json.dumps({"packed_sha256": digest}))
    (folder / "p3b_run.py").write_text("raise AssertionError('data must never run')\n")
    hashes = {p.name: checkpoint_inputs.sha256_file(p) for p in sorted(folder.iterdir())}
    manifest = folder / "p3b_hashes.txt"
    manifest.write_text("".join(f"{sha}  {name}\n" for name, sha in hashes.items()))
    return checkpoint_inputs.sha256_file(manifest), hashes


@pytest.fixture(scope="module")
def export_fixture(tmp_path_factory, native_build):
    folder = tmp_path_factory.mktemp("synthetic")
    pin, hashes = _make_export(folder)
    return folder, pin, hashes


def _check_core(module):
    for name in ("Tiny", "SequentialBatches", "chunked_margin_gated_loss",
                 "margin_loss_from_hidden", "rotary_tables"):
        assert callable(getattr(module, name, None)), f"missing Core entry point {name}"
    assert (module.VOCAB, module.CTX) == (256, 512)
    assert tuple(module.LOCKED["alpha_clamp"]) == (.05, 8.)
    # A meta-device construction checks the real checkpoint layout without
    # allocating a second 340 MB weight slab.
    with torch.device("meta"):
        model = module.Tiny(init_projections=False)
    assert (model.d, model.heads, model.ctx, len(model.blocks), model.rotary) == (768, 12, 512, 12, True)
    assert [tuple(q.weight.shape) for q in model.qlinears()] == [
        (2304, 768), (768, 768), (3072, 768), (768, 3072)] * 12
    assert callable(model.next_piece)
    state = model.state_dict()
    for name, shape in p3_engine.P3.shared_shapes.items():
        assert tuple(state[name].shape) == shape and state[name].dtype == torch.float32


def _check_layout(struct, *, plan):
    assert struct is not None, "missing request/plan structure"
    fields = [ctypes.c_uint32]*8 + [ctypes.c_uint64] + ([ctypes.c_double] if plan else [])
    offsets = list(range(0, 32, 4)) + [32] + ([40] if plan else [])
    assert sys.byteorder == "little"
    assert ctypes.sizeof(struct) == (48 if plan else 40), "ABI size"
    assert [t for _, t in struct._fields_] == fields, "ABI types"
    assert [getattr(struct, n).offset for n, _ in struct._fields_] == offsets, "ABI offsets"
    names = ["struct_size", "version", "prefill_threads", "prefill_backend", "decode_threads",
             "decode_backend", "training_threads", "training_backend", "cap_bytes"]
    assert [n for n, _ in struct._fields_] == names + (["tune_seconds"] if plan else []), "ABI order"


def _check_abi(lib):
    required = ("hmb_open_v1", "hmb_forward_v1", "hmb_close_v1")
    missing = [name for name in required if not hasattr(lib, name)]
    assert not missing, f"missing versioned ABI {missing}"
    assert not any(hasattr(lib, n) for n in ("hmb_step", "hmb_swap", "hmb_step_v1", "hmb_swap_v1"))


def _logits(x, length):
    assert isinstance(x, np.ndarray) and x.shape == (length, 256), "logit shape"
    assert x.dtype == np.float32 and x.flags.c_contiguous, "logit buffer"
    assert np.isfinite(x).all(), "nonfinite logits"


class TestD03Boundary:
    def test_core_drop_in(self, core):
        _check_core(core)

    def test_negative_missing_core(self):
        with pytest.raises(AssertionError, match="Tiny"):
            _check_core(SimpleNamespace())

    def test_empty_directory_native_startup(self, native_build, tmp_path):
        # Even --plan loads Engine B. No Python launcher or external spans here.
        result = subprocess.run([CPU / "binary_engine", "--plan", "--threads", "1"],
                                cwd=tmp_path, capture_output=True, text=True, timeout=10)
        assert result.returncode == 0, result.stderr

    def test_native_abi(self, native_build):
        _check_abi(ctypes.CDLL(str(CPU / "libengine_b.so")))

    @pytest.mark.parametrize("fault", ["missing_open", "public_step"])
    def test_negative_abi(self, fault):
        api = SimpleNamespace(hmb_open_v1=object(), hmb_forward_v1=object(), hmb_close_v1=object())
        _check_abi(api)
        if fault == "missing_open":
            del api.hmb_open_v1
        else:
            api.hmb_step = object()
        with pytest.raises(AssertionError):
            _check_abi(api)

    @pytest.mark.parametrize("binding", ["_Request", "_Plan"])
    def test_request_plan(self, binding):
        _check_layout(getattr(engine_b, binding, None), plan=binding == "_Plan")

    def test_negative_short_plan(self):
        class Truncated(ctypes.Structure):
            _fields_ = [("struct_size", ctypes.c_uint32), ("version", ctypes.c_uint32)]
        with pytest.raises(AssertionError, match="ABI size"):
            _check_layout(Truncated, plan=True)

    def test_backend_ids(self):
        assert p3_engine.BACKENDS == dict(auto=0, scalar=1, avx512=2, avx2=3, neon=4)

    def test_generation_ownership(self):
        assert callable(getattr(standalone.Standalone, "generate", None)), "missing generate(prompt, n)"

    def test_private_step(self):
        assert not hasattr(engine_b.EngineB, "forward_step"), "client-controlled KV position"

    def test_model_serializes_learning_and_inference(self, tmp_path):
        # Suspend the update inside advance and attempt inference from another
        # thread. The engine must see no forward call until save has completed.
        entered, release, attempted, served = Event(), Event(), Event(), Event()
        calls = []

        def advance(data):
            entered.set()
            assert release.wait(5)
            return [1.]*8

        def forward(data):
            calls.append("forward")
            served.set()
            return np.zeros((1, 256), np.float32)

        engine = Mock(plan={"prefill_threads": 1}, forward=forward)
        trainer = Mock(advance=advance, save=lambda: calls.append("save"))
        with standalone.Standalone(tmp_path, tmp_path, engine_factory=lambda *a, **kw: engine,
                                   trainer_factory=lambda *a, **kw: trainer) as machine:
            machine.attach()

            def infer():
                attempted.set()
                machine.infer(b"x")

            with ThreadPoolExecutor(2) as workers:
                learn = workers.submit(machine.learn, bytes(1025))
                try:
                    assert entered.wait(3)
                    read = workers.submit(infer)
                    assert attempted.wait(3)
                    served.wait(.25)
                finally:
                    release.set()
                learn.result()
                read.result()
        assert calls == ["save", "forward"], "inference overlapped uncommitted learning"

    def test_negative_unknown_backend(self, export_fixture):
        with pytest.raises(ValueError, match="backend"):
            engine_b.EngineB(export_fixture[0], backend="unknown")

    def test_negative_bad_payload_digest(self, export_fixture, tmp_path, monkeypatch):
        folder, pin, _ = export_fixture
        monkeypatch.setattr(checkpoint_inputs, "P3B_HASHES", pin)
        checkpoint_inputs.p3b_inputs(folder)
        # Tamper with just the data-only runner. Keep the pinned hashes intact.
        for path in folder.iterdir():
            (tmp_path / path.name).symlink_to(path)
        runner = tmp_path / "p3b_run.py"
        runner.unlink()
        runner.write_bytes(b"changed")
        with pytest.raises(ValueError, match="p3b_run.py SHA-256"):
            checkpoint_inputs.p3b_inputs(tmp_path)

    @pytest.mark.parametrize("fault", ["dtype", "shape", "strides", "nan"])
    def test_negative_logits(self, fault):
        x = np.zeros((4, 256), np.float32)
        _logits(x, 4)
        bad = {"dtype": x.astype(np.float64), "shape": x[:, :-1],
               "strides": x[::-1], "nan": x + np.float32(np.nan)}[fault]
        with pytest.raises(AssertionError):
            _logits(bad, 4)


# Check the actual C++ packers, including tails that can be invisible in
# end-to-end FP32 tolerances. Build a tiny reader with the real translation unit.
@pytest.fixture(scope="module")
def packed_rows(native_build, tmp_path_factory):
    source = r"""
#include "engine.cpp"
#include <iostream>
int main() {
    constexpr size_t m=3, n=7, k=768;
    std::vector<float> x(m*k);
    std::vector<uint8_t> raw(n*k/8);
    if (!std::cin.read((char*)x.data(), x.size()*4) ||
        !std::cin.read((char*)raw.data(), raw.size())) return 2;
    BinaryLinearLayer layer;
    pack_weight_layer_from_p3_bytes(raw.data(), n, k, layer);
    Words a(m*16*2*8);
    std::vector<TokenQuantMeta> meta(m);
    std::vector<uint32_t> c(m*16*n);
    pack_activations_scalar(x.data(), m, k, 16, a.data(), meta.data(), 1);
    gemm_scalar(a.data(), layer.packed_b.data(), c.data(), m*16, n, k, 1);
    auto emit = [](const auto& v) {
        std::cout.write((const char*)v.data(), v.size()*sizeof(v[0]));
    };
    emit(layer.packed_b); emit(a); emit(meta); emit(c);
}
"""
    exe = tmp_path_factory.mktemp("pack") / "probe"
    subprocess.run(["g++", "-std=c++17", "-ffp-contract=off", "-fopenmp", "-I", CPU,
                    "-x", "c++", "-", "-L", CPU, "-lengine_b", f"-Wl,-rpath,{CPU}", "-o", exe],
                   input=source, text=True, check=True)
    rng = np.random.default_rng(17)
    bits = rng.integers(0, 2, (7, 768), dtype=np.uint8)
    x = rng.normal(size=(3, 768)).astype(np.float32)
    x[0] = -3.5
    raw = subprocess.check_output([exe], input=x.tobytes() + np.packbits(bits, bitorder="big").tobytes())
    layout = np.dtype([("b", "<u8", (2, 2, 5, 8)), ("a", "<u8", (12, 2, 4, 8)),
                       ("meta", "<f4", (3, 3)), ("counts", "<u4", (48, 7))])
    assert len(raw) == layout.itemsize
    return bits, x, np.frombuffer(raw, layout)[0]


def _validate_planes(bits, x, output):
    def tiles(values, height):
        padded = np.zeros((math.ceil(len(values)/height)*height, 1024), np.uint8)
        padded[:len(values), :768] = values
        words = np.packbits(padded, axis=1, bitorder="little").view("<u8")
        return words.reshape(-1, height, 2, 8).transpose(0, 2, 1, 3)

    low = x.min(axis=1)
    span = x.max(axis=1) - low
    delta = span / np.float32(65535)
    inv = np.divide(np.float32(65535), span, out=np.zeros_like(span), where=span != 0)
    q = np.clip(np.trunc((x-low[:, None])*inv[:, None]+np.float32(.5)), 0, 65535).astype(np.uint32)
    total = (768*low.astype(float) + delta.astype(float)*q.sum(axis=1)).astype(np.float32)
    planes = ((q[:, None, :] >> np.arange(16, dtype=np.uint32)[None, :, None]) & 1).reshape(48, 768)
    np.testing.assert_array_equal(output["b"], tiles(bits, 5))
    np.testing.assert_array_equal(output["a"], tiles(planes, 4))
    np.testing.assert_array_equal(output["meta"], np.stack((low, delta, total), axis=1))
    np.testing.assert_array_equal(output["counts"], planes @ bits.T)


class TestD03Packing:
    def test_msb_tiles_constant_row_and_popcounts(self, packed_rows):
        _validate_planes(*packed_rows)

    @pytest.mark.parametrize("field", ["a", "b", "counts", "meta"])
    def test_negative_bit_or_count(self, packed_rows, field):
        bits, x, output = packed_rows
        bad = output.copy()
        bad[field].flat[-1] += 1
        with pytest.raises(AssertionError):
            _validate_planes(bits, x, bad)


# D04 · §5. Keep the ordered FP32 differences and FP64 normalizer used by
# scalar Engine B. Do not let a small average hide one broken logit.
def _bpb(logits, raw):
    _logits(logits, len(raw))
    total = 0.
    for row, target in zip(logits[:-1], raw[1:], strict=True):
        peak = row.max()
        z = 0.
        for diff in row - peak:
            z += math.exp(float(diff))
        total += float(peak) + math.log(z) - float(row[target])
    return total / ((len(raw) - 1) * math.log(2))


def _compare_logits(ref, got, raw, bound):
    bpb_gap = abs(_bpb(ref, raw) - _bpb(got, raw))
    max_error = float(np.abs(ref.astype(float) - got).max())
    assert max_error <= bound, f"logit error {max_error} exceeds {bound}"
    assert bpb_gap <= .0005, f"bpb gap {bpb_gap}"
    return max_error, bpb_gap


def _compare_training(ref, got):
    assert len(ref["states"]) == len(got["states"]) == 8, "update count"
    for arm in (ref, got):
        assert np.shape(arm["losses"]) == (8,) and np.isfinite(arm["losses"]).all()
    np.testing.assert_allclose(ref["losses"], got["losses"], rtol=0, atol=1e-5, equal_nan=False)
    for i, (left, right) in enumerate(zip(ref["states"], got["states"], strict=True), 1):
        assert left.keys() == right.keys()
        assert right["step"] == i and right["cursor"] == 128*i
        for k, a in left.items():
            b = right[k]
            assert (a.shape, a.dtype) == (b.shape, b.dtype), k
            if (k.startswith(("alpha_", "beta_")) and not k.endswith("_44")) or "_exp_avg" in k:
                assert np.isfinite(a).all() and np.isfinite(b).all()
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-5, err_msg=f"step {i}, {k}")
            else:
                assert a.tobytes() == b.tobytes(), f"step {i}, {k}"


def _arm(folder, store, module, backend, simd):
    probe = (folder / "p3b_eval_slice.bin").read_bytes()[:64]
    raw = np.random.default_rng(71).bytes(1025)
    results = dict(probe=probe, states=[], logits=[], dense=[], repeated=[], cached=[])
    with pytest.MonkeyPatch.context() as patch, standalone.Standalone(
            folder, store, threads=1, backend=backend, simd=simd, cap_bytes=2_000_000_000) as machine:
        patch.setattr(ondevice, "train", module)
        s = machine.attach()
        results["dispatch"] = machine.engine.plan["prefill_backend"]
        results["base"] = s.state()

        @torch.no_grad()
        def sample():
            scores = machine.infer(probe)
            results["logits"].append(scores)
            results["cached"].append(machine.engine.forward_step(probe[-1], len(probe)-1))
            results["repeated"].append(machine.infer(probe))
            tokens = torch.tensor([list(probe)], dtype=torch.long)
            y = s.model.next_piece(tokens)
            assert y.device.type == "cpu" and y.dtype == torch.float32 and y.shape == (1, 64, 256)
            assert torch.equal(y, s.model(tokens))
            results["dense"].append(y[0].contiguous().numpy().copy())

        sample()
        results["losses"] = s.advance(raw, observe=lambda current: results["states"].append(current.state()))

        def evaluate(candidate):
            results["engine_scored"] = candidate is machine.engine
            with torch.no_grad():
                if candidate is machine.engine:
                    scores = candidate.forward(probe)
                else:
                    scores = candidate(torch.tensor([list(probe)]))[0].contiguous().numpy()
                results["evaluated"] = scores.copy()
                return math.isfinite(_bpb(scores, probe))

        key = s.save(evaluate=evaluate)
        assert len(key) == 64 and s.head == key
        with pytest.raises(ValueError, match="missing KV"):
            machine.engine.forward_step(0, 1)
        sample()
        s.reload()
        results["reloaded"] = machine.infer(probe)
        results["reload_state"] = s.state()
        s.rollback()
        results["rolled_back"] = machine.infer(probe)
        if simd:
            results["update_backend"] = s.update.kernels.backend
            results["prefix"] = s.update.kernels.fast_prefix
            results["full_context"] = machine.infer(bytes(range(256))*2)
            for bad in (b"", bytes(513), bytearray(b"x")):
                with pytest.raises(ValueError):
                    machine.infer(bad)
    with pytest.raises(RuntimeError, match="closed"):
        machine.engine.forward(probe)
    return results


@pytest.fixture(scope="module")
def traces(export_fixture, tmp_path_factory, core):
    root = tmp_path_factory.mktemp("arms")
    # Independent stores and sequential lifetimes. Always keep train.py as
    # the dense control, even when exercising a different Core module.
    folder, pin, hashes = export_fixture
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(checkpoint_inputs, "P3B_HASHES", pin)
        patch.setattr(p3b_gate, "HASHES", {name: hashes[name] for name in p3b_gate.HASHES})
        ref = _arm(folder, root / "control", train, "scalar", None)
        gc.collect()
        got = _arm(folder, root / "candidate", core, "auto", "auto")
    gc.collect()
    return ref, got


def _shard_score(shards):
    assert [r["offset"] for r in shards] == list(range(0, 256, 8)), "shard coverage"
    assert all(math.isfinite(r["nll"]) and r["nll"] > 0 for r in shards), "invalid NLL"
    score = math.fsum(r["nll"] for r in shards) / (256*511*math.log(2))
    assert abs(score - 2.170342976457641) <= .0005, "base bpb"
    return score


def _windows(module, raw):
    rows = module.SequentialBatches(np.frombuffer(raw, np.uint8), len(raw), 2, 512).next()
    assert rows.dtype == torch.int64 and rows.shape == (2, 513)
    assert rows[0, -1] == rows[1, 0], "missing shared byte"
    assert bytes(torch.cat((rows[0], rows[1, 1:])).tolist()) == raw, "input order"
    x, y = ondevice.windows(raw)
    for got, expected in ((x, rows[:, :-1]), (y, rows[:, 1:])):
        assert got.shape == (8, 128) and got.dtype == torch.int64
        assert torch.equal(got.reshape(2, 512), expected), "shifted targets"


class TestD04Parity:
    def test_core_bytes_and_targets(self, core):
        _windows(core, b"\x00" + bytes(range(256))*4)

    def test_negative_shifted_targets(self, core, monkeypatch):
        real = ondevice.windows
        monkeypatch.setattr(ondevice, "windows", lambda raw: (real(raw)[0], real(raw)[1].roll(1)))
        with pytest.raises(AssertionError, match="shifted targets"):
            _windows(core, b"\x00" + bytes(range(256))*4)

    def test_detached_margin_and_gradient(self, core):
        # Low, intermediate and saturated margin. Differentiate the independent
        # weighted loss so gradients through an accidentally live gate show up.
        model = SimpleNamespace(d=256, tok=SimpleNamespace(weight=torch.eye(256)))
        raw = torch.zeros(3, 256)
        raw[:, 0] = torch.tensor([1., 3.5, 6.])
        x = raw.clone().requires_grad_()
        y = torch.zeros(3, dtype=torch.long)
        loss, _, _ = core.margin_loss_from_hidden(model, x, y)
        loss.backward()
        z = raw.clone().requires_grad_()
        ce = torch.nn.functional.cross_entropy(z, y, reduction="none")
        expected = (ce * torch.tensor([1., .525, .05])).mean()
        expected.backward()
        torch.testing.assert_close(loss, expected, rtol=0, atol=1e-6)
        torch.testing.assert_close(x.grad, z.grad, rtol=0, atol=1e-6)

    def test_candidate_dense_fallback(self, core):
        # A packed prefix can otherwise bypass the candidate's dense entry point.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            model = train.Tiny(layers=2, dim=32)
            x, y = ondevice.windows(store_cases.DATA)

            def measure(fn):
                model.zero_grad(set_to_none=True)
                loss, mass, scale = fn(model, x[:1], y[:1])
                loss.backward()
                return [loss.item(), mass, scale], model.tok.weight.grad.detach().clone()

            expected, gradient = measure(train.chunked_margin_gated_loss)
            actual, candidate_gradient = measure(core.chunked_margin_gated_loss)
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0, equal_nan=False)
            torch.testing.assert_close(candidate_gradient, gradient, rtol=0, atol=1e-5)

    def test_rates_and_frozen_parameters(self, durable_store):
        u = durable_store().update
        assert set(u.opt.state) == set(u.alpha[1:])
        for j, group in enumerate(u.opt.param_groups):
            a = u.alpha_0[j+1][0].item()
            expected = .015*a*math.sqrt(8/6) * (.5 if j == 1 else 1.)
            assert group["lr"] == pytest.approx(expected, rel=1e-7)
            assert group["betas"] == (.9, .99)
            assert group["eps"] == 1e-8 and group["weight_decay"] == 0

    def test_boundary_512(self, traces):
        _logits(traces[1]["full_context"], 512)

    @pytest.mark.parametrize("phase", [0, 1], ids=["base", "committed"])
    def test_cross_path(self, traces, phase):
        ref, got = traces
        assert ref["dispatch"] == "scalar"
        print("dispatch", got["dispatch"], got["update_backend"], "packed prefix", got["prefix"])
        for left, right, bound in [
            (ref["logits"], got["logits"], .001), (ref["dense"], got["dense"], .001),
            (ref["logits"], ref["dense"], .05), (got["logits"], got["dense"], .05),
        ]:
            print("max logit error, bpb gap", _compare_logits(left[phase], right[phase], ref["probe"], bound))

    def test_exact_repeat_cache_reload_and_rollback(self, traces):
        for arm in traces:
            base, saved = arm["logits"]
            assert base.tobytes() != saved.tobytes()
            for i, logits in enumerate(arm["logits"]):
                assert logits[-1].tobytes() == arm["cached"][i].tobytes()
                assert logits.tobytes() == arm["repeated"][i].tobytes()
            assert saved.tobytes() == arm["reloaded"].tobytes()
            assert base.tobytes() == arm["rolled_back"].tobytes()
            for k, x in arm["states"][-1].items():
                assert x.tobytes() == arm["reload_state"][k].tobytes(), k

    def test_evaluator_uses_staged_engine_b(self, traces):
        for arm in traces:
            assert arm["engine_scored"], "save(evaluate=...) scored FP32 trainer"
            assert arm["evaluated"].tobytes() == arm["logits"][1].tobytes()
            assert arm["evaluated"].tobytes() != arm["logits"][0].tobytes()

    def test_eight_update_parity(self, traces):
        _compare_training(*traces)
        for arm in traces:
            for i, state in enumerate(arm["states"], 1):
                for j in (45, 46, 47):
                    assert state[f"adam_{j}_step"] == i
                    key = f"alpha_{j}"
                    assert np.array_equal(state[key], arm["base"][key]) == (i <= 2)
                    assert np.any(state[f"adam_{j}_exp_avg_sq"] > 0)
                for key in ("alpha_44", "beta_44", *(k for k in state if k.startswith("blocks."))):
                    assert np.array_equal(state[key], arm["base"][key])

    @pytest.mark.parametrize("fault", ["loss", "alpha_46", "adam_45_exp_avg", "adam_47_exp_avg_sq",
                                       "adam_45_step", "rng", "cpu_rng", "count"])
    def test_negative_training(self, traces, fault):
        ref = traces[0]
        bad = dict(ref, states=list(ref["states"]), losses=list(ref["losses"]))
        if fault == "loss":
            bad["losses"][4] += 2e-5
        elif fault == "count":
            bad["states"].pop()
        else:
            row = bad["states"][4] = dict(ref["states"][4])
            value = row[fault] = row[fault].copy()
            if fault in ("rng", "cpu_rng"):
                value.flat[0] ^= 1
            else:
                value.flat[0] += 2e-5 if fault.startswith("alpha") or "avg" in fault else 1
        with pytest.raises(AssertionError):
            _compare_training(ref, bad)

    @pytest.mark.parametrize("bound,delta,expected", [(.001, .0011, "logit"), (.05, .0501, "logit"),
                                                      (.001, .0006, "bpb")])
    def test_negative_logits_and_bpb(self, bound, delta, expected):
        x = np.zeros((2, 256), np.float32)
        y = x.copy()
        y[0, 1] = delta
        with pytest.raises(AssertionError, match=expected):
            _compare_logits(x, y, b"\0\1", bound)

    def test_archived_p3b_all_shards(self):
        # Re-score committed W11 evidence. No claim of fresh trained-P3b inference.
        evidence = json.loads((ROOT / "results/speed/w11/p3b.json").read_text())
        paths = evidence["paths"]
        for name in ("scalar", "avx512", "auto"):
            arm = paths[name]
            assert evidence["hashes"] == p3b_gate.HASHES
            assert arm["targets"] == 130_816 and arm["shards"] == paths["scalar"]["shards"]
            assert abs(_shard_score(arm["shards"]) - arm["bpb"]) < 1e-10

    @pytest.mark.parametrize("fault", ["missing", "duplicated", "nan", "drift"])
    def test_negative_shards(self, fault):
        shards = json.loads((ROOT / "results/speed/w11/p3b.json").read_text())["paths"]["scalar"]["shards"]
        if fault == "missing":
            shards.pop()
        elif fault == "duplicated":
            shards[1] = shards[0]
        else:
            shards[1]["nll"] += math.nan if fault == "nan" else 100.
        with pytest.raises(AssertionError):
            _shard_score(shards)


# §6. Exercise the linked planner with no model, GPU or actual vector instructions.
@pytest.fixture(scope="module")
def planner_observations(tmp_path_factory):
    exe = tmp_path_factory.mktemp("planner") / "probe"
    source = r"""
#include "device_plan.h"
#include <chrono>
#include <iostream>
#include <sched.h>
#include <set>
#include <thread>
using namespace std::chrono_literals;

// Simulate two eligible CPUs. Only the first capability probe supports AVX-512.
extern "C" int __wrap_sched_getaffinity(pid_t, size_t, cpu_set_t* mask) {
    CPU_ZERO(mask); CPU_SET(0, mask); CPU_SET(1, mask); return 0;
}
bool cpu_has_avx512_vpopcntdq() { static int probes = 0; return ++probes == 1; }

int main() {
    const auto host = detect_cpu();
    const CpuLimits cpu{4, 4, "0,1,2,3", true};
    std::set<std::pair<int,bool>> seen[2];
    auto sample = [&](Choice c, bool prefill) {
        seen[prefill].emplace(c.threads, c.avx512);
        std::this_thread::sleep_for(1ms);
    };
    tune(cpu, ExecBackend::Auto, "a", sample);
    auto hit = tune(cpu, ExecBackend::Auto, "a", sample);
    auto slow = tune(cpu, ExecBackend::Auto, "b", [](Choice, bool) {
        std::this_thread::sleep_for(1560ms);
    });
    std::cout << host.avx512 << ' ' << seen[0].size() << ' ' << seen[1].size()
              << ' ' << hit.cached << ' ' << hit.probes << ' ' << slow.cached
              << ' ' << slow.decode.threads << ' ' << slow.decode.avx512
              << ' ' << slow.prefill.threads << ' ' << slow.prefill.avx512;
}
"""
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-fopenmp", "-I", CPU,
                    CPU / "device_plan.cpp", "-Wl,--wrap=sched_getaffinity", "-x", "c++",
                    "-", "-o", exe], input=source, text=True, check=True, timeout=30)
    return list(map(int, subprocess.check_output([exe], timeout=10).split()))


class TestD05Device:
    def test_mixed_mask_falls_back(self, planner_observations):
        assert not planner_observations[0], "one positive ISA probe cannot authorize both CPUs"

    def test_shortlist_per_workload(self, planner_observations):
        counts = planner_observations[1:3]
        assert all(1 <= n <= 2 for n in counts), f"decode and prefill tried {counts} plans"

    def test_same_key_hit_model_change_miss(self, planner_observations):
        assert planner_observations[3:6] == [1, 0, 0]

    def test_timeout_selects_one_thread_scalar(self, planner_observations):
        assert planner_observations[6:] == [1, 0, 1, 0]

    def test_training_independent_of_prefill(self, monkeypatch, tmp_path):
        from standalone import Standalone

        calls = []
        monkeypatch.setattr(torch, "set_num_threads", calls.append)
        engine = SimpleNamespace(plan=dict(prefill_threads=3, training_threads=1), close=lambda: None)
        store = SimpleNamespace(advance=lambda data: [0.] * 8, save=lambda: None)
        with Standalone(tmp_path, tmp_path, engine_factory=lambda *a, **k: engine,
                        trainer_factory=lambda *a, **k: store) as machine:
            machine.learn(bytes(1025))
        assert 3 not in calls, "trainer borrowed the prefill thread count"

    @pytest.mark.parametrize("warm_ms,sample_ms,rates", [
        (99, 40, [10, 10, 10]), (100, 39, [10, 10, 10]),
        (100, 40, [10, 10]), (100, 40, [10, 10, 11.01]),
    ])
    def test_negative_probe_quality(self, warm_ms, sample_ms, rates):
        def qualified(warm, sample, values):
            return (warm >= 100 and sample >= 40 and len(values) == 3
                    and min(values) > 0 and np.isfinite(values).all()
                    and np.ptp(values) <= .10 * np.median(values))

        assert qualified(100, 40, [10, 10, 11])
        assert not qualified(warm_ms, sample_ms, rates)


# §9. These independent checks use synthetic file pairs and cold trials. They
# exercise the thresholds without treating the data as measured release results.
def _paired_gain(before, after, threshold):
    a, b = np.asarray(before), np.asarray(after)
    assert a.shape == b.shape == (20,), "20 paired files"
    delta = a - b
    assert np.isfinite(delta).all(), "nonfinite gain"
    assert delta.mean() >= threshold, "mean gain"
    # Resample differences so each draw retains the original file pairing.
    means = np.random.default_rng(7).choice(delta, size=(10_000, 20)).mean(axis=1)
    assert np.percentile(means, 2.5) > 0, "paired 95% lower bound"


def _speed_gate(sweeps, pinned, vector):
    import device_plan

    assert sorted(s["cores"] for s in sweeps) == [1, 2, 4], "missing core sweep"
    for sweep in sweeps:
        n, runs = sweep["cores"], sweep["runs"]
        fixed = [f"{isa}/{i}" for isa in ("scalar", *vector) for i in range(1, n + 1)]
        for work, floor in (("decode", 40), ("prefill", 80)):
            for key in [*fixed, "auto"]:
                assert len(runs.get(key, [])) == 5, "five cold trials"
                for trial in runs[key]:
                    speed, selected = trial[work + "_tok_s"], trial[work + "_choice"]
                    assert np.isfinite(speed) and speed > 0, "nonfinite or invalid speed"
                    assert selected in fixed and key in ("auto", selected), "dispatch"
            score = device_plan.compare(runs, work, "auto", fixed)
            assert score["passed"], "auto or individual choice below 95%"
            rates = score["fixed_tok_s"]
            if n == 4:
                assert score["auto_tok_s"] >= floor, "auto floor"
            reference = pinned[n, work]
            assert np.isfinite(reference) and reference > 0, "invalid reference"
            scalar = max(reference, *(rates[f"scalar/{i}"] for i in range(1, n + 1)))
            for isa in vector:
                best = max(rates[f"{isa}/{i}"] for i in range(1, n + 1))
                assert n != 4 or best >= floor, "SIMD floor"
                assert best * 10 >= 11 * scalar, "individual SIMD speedup"


def _full_cli_times(samples, native):
    # Rows are independent cold trials, columns are inference and learning.
    times = np.asarray(samples)
    assert times.shape == (5, 2), "five paired CLI settings"
    assert np.isfinite(times).all() and times.min() > 0, "invalid CLI time"
    assert times.max() < (2 if native else 4), "slowest CLI"


def _cold_sweeps():
    def trial(key):
        choice = "avx2/1" if key == "auto" else key
        rate = 20 if choice.startswith("scalar") else 40
        return dict(decode_choice=choice, prefill_choice=choice,
                    decode_tok_s=rate, prefill_tok_s=rate * 2)

    sweeps = []
    for n in (4, 1, 2):  # Exercise explicit core keys with shuffled input.
        keys = [f"{isa}/{i}" for isa in ("scalar", "avx2", "avx512") for i in range(1, n + 1)]
        sweeps.append(dict(cores=n, runs={k: [trial(k) for _ in range(5)] for k in [*keys, "auto"]}))
    pinned = {(n, work): rate for n in (1, 2, 4) for work, rate in (("decode", 25), ("prefill", 50))}
    return sweeps, pinned


@pytest.fixture
def w13_evidence(tmp_path, monkeypatch):
    """Minimal W13 inputs for the real verdict aggregator. Pin a synthetic manifest."""
    import standalone_verdict as verdict

    def write(name, data):
        (tmp_path / (name + ".json")).write_text(json.dumps(data))

    streams = list(range(100))
    write("streams", streams)
    monkeypatch.setattr(verdict, "MANIFEST", verdict.sha256_file(tmp_path / "streams.json"))
    # Isolate the verdict from loop scoring. Use the repository's filed P3b scores.
    write("loop", {"arms": {}})
    monkeypatch.setattr(verdict, "assess", lambda arms: dict(
        peak_rss_bytes=1_000_000, passed=True, gates=dict(isa_exact=True)))
    write("p3b", json.loads((ROOT / "results/speed/w11/p3b.json").read_text()))
    write("startup", dict(hashes=verdict.HASHES, passed=True, bit_exact=True, peak_rss_mib=100,
                          min_auto_ratio=1, min_choice_ratio=1, max_cold_s=1,
                          sweeps=[dict(cores=n) for n in (1, 2, 4)]))
    write("verification", dict(standalone=True, sessions=100, revision="synthetic",
                               peak_rss_bytes=1_000_000, gates={"reload": True},
                               reload_max_bpb_gap=0, rollback_max_bpb_gap=0))
    write("parity", dict(reloads=[True] * 101, rollbacks=[True], base=dict(held_bpb=2)))
    rows = [dict(session=i+1, source=i, wall_s=1, after=dict(held_bpb=2),
                 local_before_bpb=2, local_after_bpb=1.98,
                 disk=dict(bytes=1_000_000, allocated_bytes=1_000_000)) for i in streams]

    def result():
        write("sessions", rows)
        return verdict.summarize(tmp_path)

    return rows, result


class TestD08Release:
    def test_paired_gain_and_forgetting(self):
        scores = np.arange(20) / 10 + 1
        _paired_gain(scores, scores - .012, .010)  # future bpb vs base or preceding
        _paired_gain(scores, scores - .006, .005)  # fresh minus replay forgetting

    @pytest.mark.parametrize("deltas,threshold,reason", [
        ([.0099] * 20, .010, "mean gain"), ([.0049] * 20, .005, "mean gain"),
        ([.3] + [0.] * 19, .010, "lower bound"), ([.01] * 19, .010, "20 paired"),
        ([np.nan] + [.02] * 19, .010, "nonfinite"),
    ])
    def test_negative_paired_evidence(self, deltas, threshold, reason):
        with pytest.raises(AssertionError, match=reason):
            _paired_gain(deltas, np.zeros(len(deltas)), threshold)

    @pytest.mark.parametrize("fault,reason", [
        ("cores", "missing core"), ("trial", "five cold"), ("dispatch", "dispatch"),
        ("nan", "nonfinite"), ("choice", "95%"), ("pinned", "SIMD speedup"),
        ("auto", "auto floor"), ("fixed", "SIMD floor"),
    ])
    def test_negative_speed(self, fault, reason):
        sweeps, pinned = _cold_sweeps()
        vectors = ("avx2", "avx512")
        _speed_gate(sweeps, pinned, vectors)
        runs = sweeps[0]["runs"]
        if fault == "cores":
            sweeps.pop(0)
        elif fault == "trial":
            runs["avx2/2"].pop()
        elif fault == "dispatch":
            runs["avx2/3"][1]["decode_choice"] = "scalar/1"
        elif fault == "nan":
            runs["auto"][1]["decode_tok_s"] = np.nan
        elif fault == "choice":
            runs["auto"][0]["prefill_choice"] = "scalar/1"
        elif fault == "pinned":
            pinned[4, "decode"] = 37
        elif fault == "auto":
            for trial in runs["auto"]:
                trial["decode_tok_s"] = 39
        elif fault == "fixed":
            for key in runs:
                if key.startswith("avx512"):
                    for trial in runs[key]:
                        trial["prefill_tok_s"] = 79
        with pytest.raises(AssertionError, match=reason):
            _speed_gate(sweeps, pinned, vectors)

    @pytest.mark.parametrize("native,column,limit", [
        (False, 0, 4.), (False, 1, 4.), (True, 0, 2.), (True, 1, 2.),
    ])
    def test_negative_cold_cli(self, native, column, limit):
        times = np.full((5, 2), np.nextafter(limit, 0.))
        _full_cli_times(times, native)
        times[2, column] = limit
        with pytest.raises(AssertionError, match="slowest CLI"):
            _full_cli_times(times, native)

    def test_missing_replay_and_full_cli_evidence_kills(self, w13_evidence):
        _, result = w13_evidence
        assert result()["verdict"] == "KILL", "W13 accepts an unpaired, fresh-only report"

    def test_allocated_store_cap(self, w13_evidence):
        rows, result = w13_evidence
        rows[12]["disk"]["allocated_bytes"] = 50_000_001
        assert not result()["gates"]["disk"], "store limit is 50 MB including allocated blocks"

    def test_nonfinite_cycle_fails_closed(self, w13_evidence):
        rows, result = w13_evidence
        rows[42]["wall_s"] = np.nan
        assert result()["verdict"] == "KILL", "max() can hide an interior NaN"

    @pytest.mark.parametrize("fault", ["cycle", "trajectory"])
    def test_negative_single_session_breach(self, w13_evidence, fault):
        rows, result = w13_evidence
        if fault == "cycle":
            rows[9]["wall_s"] = 1.5
        else:
            rows[9]["after"]["held_bpb"] = 2.0151
        assert not result()["gates"][fault]


# D06 · §§7, 9. Reuse W13's deterministic two-layer loader and ten cut points.
# All persistence, training, optimizer updates, hashing and disk I/O are real.
@pytest.fixture
def durable_store(tmp_path, monkeypatch):
    with torch.random.fork_rng(devices=[]):
        yield store_cases._tiny_store(tmp_path, monkeypatch)


def _same_store(store, expected):
    actual = store.state()
    assert actual.keys() == expected.keys()
    for key, a in actual.items():
        b = expected[key]
        assert (a.dtype, a.shape) == (b.dtype, b.shape), key
        assert a.tobytes() == b.tobytes(), key


@torch.no_grad()
def _recovery_probes(s):
    # Include installed weights independently of optimizer/overlay serialization.
    digest = hashlib.sha256()
    for tensor in s.model.state_dict().values():
        digest.update(tensor.contiguous().numpy())
    for length in (64, 512):
        seq = torch.arange(length + 1) % 256
        logits = s.model(seq[None, :-1])[0]
        assert torch.isfinite(logits).all()
        digest.update(logits.contiguous().numpy())
        nll = torch.nn.functional.cross_entropy(logits.double(), seq[1:])
        digest.update(nll.numpy().tobytes())
    return digest.digest(), nll.item()


def _same_receipt(expected, retried, updates):
    assert not updates, f"lost ACK retrained steps {updates}"
    assert retried == expected, "retry changed receipt"


def _write_candidate(s, fields, encode=np.savez):
    buf = io.BytesIO()
    encode(buf, parent=s.head, **fields)
    data = buf.getvalue()
    assert len(data) <= 262_144
    digest = hashlib.sha256(data).hexdigest()
    (s.folder / (digest + ".npz")).write_bytes(data)
    return digest


class TestD06Durability:
    def test_100_process_deaths_at_ten_write_cuts(self, tmp_path):
        # Only fork in a pristine single-threaded process. W13 checks the exit
        # code, every state field and old HEAD at 1–7 vs new HEAD at 8–10.
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
        subprocess.run([sys.executable, "-c",
                        "import sys, pathlib, test_update_store as t; "
                        "t._crash_matrix(pathlib.Path(sys.argv[1]))", str(tmp_path)],
                       env=env, cwd=ROOT / "tests", check=True, timeout=45)

    @pytest.mark.parametrize("target", ["object", "HEAD"])
    @pytest.mark.parametrize("silent", [False, True], ids=["io-error", "silent-truncation"])
    def test_negative_mid_write(self, durable_store, monkeypatch, target, silent):
        s = durable_store()
        s.advance(store_cases.DATA)
        key, state = s.save(), s.state()
        s.advance(store_cases.OTHER)
        temp = us.tempfile
        make_file = temp.NamedTemporaryFile
        cuts = []

        def half_write(**kw):
            f = make_file(**kw)
            write = f.write

            def interrupted(data):
                if ("HEAD" if len(data) == 64 else "object") != target:
                    return write(data)
                cuts.append(target)
                n = write(data[:len(data) // 2])
                f.flush()
                if not silent:
                    raise OSError("injected mid-write failure")
                return n

            f.write = interrupted
            return f

        with monkeypatch.context() as patch:
            patch.setattr(temp, "NamedTemporaryFile", half_write)
            with pytest.raises(OSError, match="readback mismatch" if silent else "injected"):
                s.save()
        assert cuts == [target]
        for current in (s, durable_store()):
            assert current.head == key
            _same_store(current, state)
        assert not list(s.folder.glob(".pending-*"))

    def test_replay_resume_at_step_four(self, durable_store):
        s = durable_store()
        s.advance(store_cases.DATA, replay=True)
        first = s.save()
        data = store_cases.OTHER
        losses = s.advance(data, replay=True)
        state, probes = s.state(), _recovery_probes(s)
        s.rollback(first)
        prefix = s.advance(data, replay=True, stop=4)
        s.save()
        r = durable_store()
        with pytest.raises(ValueError, match="wrong stream"):
            r.advance(store_cases.DATA, replay=True)
        assert prefix + r.advance(data, replay=True) == losses
        _same_store(r, state)
        assert _recovery_probes(r) == probes

    @pytest.mark.parametrize("poison", ["short", "holdout", "invalid-stop"])
    def test_negative_training_input(self, durable_store, poison):
        s = durable_store()
        state, data = s.state(), np.random.default_rng(91).bytes(1025)
        if poison == "holdout":
            # Contamination restricted to the last row of a full-size slice.
            s.held = b"!" * (2**21 - 129) + data[-129:]
        with pytest.raises(ValueError, match="holdout" if poison == "holdout" else "length|stop"):
            s.advance(data[:-1] if poison == "short" else data,
                      stop=9 if poison == "invalid-stop" else 8)
        _same_store(s, state)

    @pytest.mark.parametrize("field,value", [
        ("adam_46_exp_avg_sq", -1), ("adam_47_exp_avg", np.nan),
        ("alpha_44", 0), ("blocks.11.ln1.weight", 2), ("beta_47", 0),
        ("alpha_46", 0), ("cursor", 9), ("adam_45_step", 0),
    ])
    def test_negative_rehashed_poison(self, durable_store, field, value):
        s = durable_store()
        s.advance(store_cases.DATA)
        key = s.save()
        state, poison = s.state(), s.state()
        poison[field][...] = value
        digest = _write_candidate(s, poison)
        with pytest.raises(ValueError):
            s.rollback(digest)
        assert s.head == durable_store().head == key
        _same_store(s, state)

    def test_reject_over_radius_overlay(self, durable_store):
        s = durable_store()
        s.advance(store_cases.DATA)
        s.save()
        state = s.state()
        # Valid elementwise scale bounds and canonical beta, but RMS=s/4 > s/8.
        density, a0, b0 = s.update.anchors[0]
        a = a0 + 0.25 * s.update.alpha_0[1]
        state["alpha_45"] = a.numpy()
        state["beta_45"] = (b0 - density * (a - a0)).clamp(-2 * a, a).numpy()
        digest = _write_candidate(s, state)
        with pytest.raises(ValueError):
            s.rollback(digest)

    def test_bound_expansion_before_allocation(self, durable_store, monkeypatch):
        s = durable_store()
        s.advance(store_cases.DATA)
        state = s.state()
        state["pending"] = np.zeros(262_145, np.uint8)
        digest = _write_candidate(s, state, np.savez_compressed)
        # A late shape check is insufficient. Observe allocations for this
        # small, controlled overrun independently of the decoder's final error.
        npz = np.lib.npyio.NpzFile
        get = npz.__getitem__
        sizes = []

        def traced(z, key):
            value = get(z, key)
            sizes.append(value.nbytes)
            return value

        monkeypatch.setattr(npz, "__getitem__", traced)
        with pytest.raises(ValueError):
            s.rollback(digest)
        assert max(sizes, default=0) <= 262_144, "expanded before bounds check"

    def test_negative_corrupt_object(self, durable_store):
        s = durable_store()
        s.advance(store_cases.DATA)
        obj = s.folder / (s.save() + ".npz")
        obj.write_bytes(obj.read_bytes()[:-1])
        with pytest.raises(ValueError, match="hash"):
            durable_store()

    def test_negative_rejected_evaluation(self, durable_store):
        s = durable_store()
        key, state = s.head, s.state()
        s.advance(store_cases.DATA)
        with pytest.raises(ValueError, match="evaluation"):
            s.save(evaluate=lambda _: False)
        assert s.head == durable_store().head == key
        _same_store(s, state)

    @pytest.mark.parametrize("operation", ["save", "rollback"])
    def test_swap_failure_preserves_head(self, durable_store, operation):
        class Engine:
            reject = False

            def swap_last_block(self, overlay):
                if self.reject:
                    self.reject = False
                    raise ValueError("injected invalid swap")
                self.live = None if overlay is None else {
                    k: t.detach().numpy().tobytes() for k, t in overlay.items()}

        engine = Engine()
        s = durable_store(engine=engine)
        s.advance(store_cases.DATA)
        key, state, live = s.save(), s.state(), engine.live
        if operation == "save":
            s.advance(store_cases.OTHER)
        engine.reject = True
        with pytest.raises(ValueError, match="injected invalid swap"):
            getattr(s, operation)()
        assert durable_store().head == key, "HEAD published before a fallible swap"
        assert s.head == key and engine.live == live
        _same_store(s, state)

    def test_retry_after_lost_ack_is_idempotent(self, durable_store):
        # On the legacy API replay the exact available call. Once request IDs
        # exist, bind both attempts to the original parent and same sequence.
        s = durable_store()
        request = {}
        if "request_id" in inspect.signature(s.advance).parameters:
            request = dict(expected_parent=s.head, request_id=(s.uuid, 1))
        s.advance(store_cases.DATA, **request)
        key, state = s.save(**request), s.state()  # discard the ACK, then reopen
        r = durable_store()
        updates = []
        r.advance(store_cases.DATA, observe=lambda t: updates.append(t.step), **request)
        retried = r.save(**request)
        _same_receipt(key, retried, updates)
        assert retried == durable_store().head
        _same_store(r, state)

    @pytest.mark.parametrize("receipt,steps", [("a", [9]), ("b", [])])
    def test_negative_double_application(self, receipt, steps):
        _same_receipt("a", "a", [])
        with pytest.raises(AssertionError, match="retrained|changed receipt"):
            _same_receipt("a", receipt, steps)

    def test_stale_writer_rejected_before_learning(self, durable_store):
        a, b = durable_store(), durable_store()
        a.advance(store_cases.DATA)
        key = a.save()
        updates = []
        with pytest.raises(ValueError, match="stale parent"):
            b.advance(store_cases.OTHER, observe=lambda t: updates.append(t.step))
            b.save()
        assert durable_store().head == key
        assert not updates, f"trained stale parent for {len(updates)} steps"

    @pytest.mark.parametrize("committed", [False, True], ids=["base", "learned"])
    def test_missing_head_fails_closed(self, durable_store, committed):
        s = durable_store()
        if committed:
            s.advance(store_cases.DATA)
            s.save()
        (s.folder / "HEAD").unlink()
        with pytest.raises(ValueError, match="missing HEAD"):
            durable_store()

    def test_rollback_is_a_new_publication(self, durable_store):
        s = durable_store()
        s.advance(store_cases.DATA)
        first, expected = s.save(), _recovery_probes(s)
        s.advance(store_cases.OTHER)
        second = s.save()
        s.rollback(first)
        r = durable_store()
        assert _recovery_probes(r) == expected
        assert r.head not in (first, second), "rollback rewound the request history"

    def test_partial_replay_cannot_change_mode(self, durable_store):
        s = durable_store()
        s.advance(store_cases.DATA, replay=True)
        s.save()
        s.advance(store_cases.OTHER, replay=True, stop=4)
        s.save()
        r = durable_store()
        before = r.state()
        with pytest.raises(ValueError):
            r.advance(store_cases.OTHER, replay=False)
        _same_store(r, before)

    def test_private_manifest(self, durable_store):
        s = durable_store()
        assert s.folder.stat().st_mode & 0o777 == 0o700
        path = s.folder / "MANIFEST"
        assert path.is_file(), "implicit initialization lacks a durable MANIFEST"
        manifest = path.read_bytes()
        s.advance(store_cases.DATA)
        s.save()
        assert manifest and path.read_bytes() == manifest

    def test_pending_input_survives_reopen(self, durable_store):
        s = durable_store()
        data = store_cases.DATA
        s.advance(data, stop=4)
        s.save()
        r = durable_store()
        assert callable(getattr(r, "pending_session", None)), "no stored input to resume"
        pending = r.pending_session()
        assert pending.digest == hashlib.sha256(data).hexdigest()
        assert pending.phase == 4 and pending.cursor == 512 and pending.tail == data[512:]

    @pytest.mark.parametrize("offset", [0, 256], ids=["boundary", "end-of-tail"])
    def test_replay_requires_contiguous_overlap(self, durable_store, offset):
        raw = np.random.default_rng(7).bytes(2817)
        s = durable_store()
        for start in (0, 1024):
            s.advance(raw[start:start+1025], replay=True)
            s.save()
        r = durable_store()
        assert r.cursor == 1792
        state = r.state()
        data = bytearray(raw[r.cursor:])
        data[offset] ^= 1
        with pytest.raises(ValueError):
            r.advance(bytes(data), replay=True)
        _same_store(r, state)

    def test_101_exact_reloads_and_rollback(self, durable_store):
        s = durable_store()
        versions = {}
        best = float("inf")
        raw = np.random.default_rng(7).bytes(102401)
        for i in range(101):
            if i:
                s.advance(raw[(i-1)*1024:i*1024+1])
                s.save()
            state, probes = s.state(), _recovery_probes(s)
            r = durable_store()
            assert r.head == s.head
            _same_store(r, state)
            assert _recovery_probes(r) == probes
            if i in (0, 1, 12, 50):
                versions[i] = s.head, state, probes
            if 0 < i < 100 and probes[1] < best:
                best = probes[1]
                versions["peak"] = s.head, state, probes
            s = r
        for i in (50, "peak", 12, 1, 0):
            key, state, probes = versions[i]
            s.rollback(key)
            published = s.head
            s = durable_store()
            assert s.head == published
            _same_store(s, state)
            assert _recovery_probes(s) == probes

    def test_retention_above_128(self, durable_store, monkeypatch):
        s = durable_store()
        keys, peaks = [], []
        replace = os.replace

        def measure(source, target):
            # Observe both payloads after flush, while temporaries still exist.
            stats = [f.stat() for f in s.folder.iterdir()]
            peaks.append(max(sum(f.st_size for f in stats), sum(f.st_blocks * 512 for f in stats)))
            if target.suffix == ".npz":
                assert source.stat().st_size <= 262_144
            return replace(source, target)

        monkeypatch.setattr(os, "replace", measure)
        data = np.random.default_rng(7).bytes(129 * 1024 + 1)
        for i in range(129):
            s.advance(data[i*1024:i*1024+1025])
            keys.append(s.save())
        print("Peak store bytes including temporary", max(peaks))
        assert len(peaks) >= 258 and max(peaks) <= 50_000_000
        assert {p.stem for p in s.folder.glob("*.npz")} == set(keys[-128:])
        assert durable_store().head == keys[-1]

    def test_durable_pin_survives_eviction(self, durable_store, monkeypatch):
        monkeypatch.setattr(store_cases.us, "HISTORY", 2)
        s = durable_store()
        s.advance(store_cases.DATA)
        first = s.save()
        original = _recovery_probes(s)
        assert callable(getattr(s, "pin", None)), "no durable pin API on UpdateStore"
        s.pin(first)
        s = durable_store()
        for data in (store_cases.OTHER, store_cases.DATA):
            s.advance(data)
            s.save()
        s.rollback(first)
        assert _recovery_probes(durable_store()) == original

    def test_gc_interruption_reopens_complete_head(self, durable_store, monkeypatch):
        monkeypatch.setattr(store_cases.us, "HISTORY", 1)
        s = durable_store()
        s.advance(store_cases.DATA)
        first = s.save()
        s.advance(store_cases.OTHER)
        expected = s.state()
        unlink = Path.unlink

        def interrupt(path, *args, **kwargs):
            if path.name == first + ".npz":
                raise OSError("interrupted GC")
            return unlink(path, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "unlink", interrupt)
            with pytest.raises(OSError, match="interrupted GC"):
                s.save()
        reopened = durable_store()
        _same_store(reopened, expected)
        assert {p.stem for p in reopened.folder.glob("*.npz")} == {reopened.head}


class TestD06Requests:
    @pytest.mark.parametrize("op", [us.UpdateStore.advance, us.UpdateStore.save, us.UpdateStore.rollback,
                                    standalone.Standalone.learn, standalone.Standalone.rollback],
                             ids=["advance", "save", "rollback", "learn", "wrapper-rollback"])
    def test_request_identity(self, op):
        signature = inspect.signature(op)
        for key in ("expected_parent", "request_id"):
            assert key in signature.parameters, f"{op.__qualname__} lacks {key}"
            assert signature.parameters[key].default is inspect.Parameter.empty

    def test_learn_receipt(self, tmp_path):
        key = "a"*64
        trainer = Mock()
        trainer.advance.return_value = [1.]*8
        trainer.save.return_value = key
        engine = Mock(plan={"prefill_threads": 1})
        with standalone.Standalone(tmp_path, tmp_path, engine_factory=lambda *a, **kw: engine,
                                   trainer_factory=lambda *a, **kw: trainer) as machine:
            request = dict(expected_parent=us.BASE, request_id=("c2fdb8b8-ab51-489c-bffe-27a68427262c", 1))
            result = machine.learn(store_cases.DATA, **request)
        assert result == ([1.]*8, key), "learn must return losses and committed SHA"
        trainer.save.assert_called_once_with(**request)

    def test_cli_compare_and_swap(self):
        help_text = subprocess.check_output([sys.executable, CPU / "standalone.py", "--help"], text=True)
        assert all(k in help_text for k in ("--request-id", "--expected-parent", "--replay"))


# D06 · §1. Seed near the precision cliff instead of training 16M windows.
def _clock_vector(s):
    return [s.update.opt.state[p]["step"] for p in s.update.alpha[1:]]


def _exact_clocks(step, clocks):
    assert 0 <= step < 2**64 and len(clocks) == 3
    assert [c.item() for c in clocks] == [step] * 3, "Adam/global step mismatch"


class TestD06Clock:
    @pytest.mark.parametrize("start", [2**24 - 16, 2**24 - 8], ids=["approach", "cross"])
    def test_precision_and_reload(self, durable_store, start):
        s = durable_store()
        s.step, s.cursor = start, 128 * start
        for c in _clock_vector(s):
            c.fill_(start)
        s.advance(store_cases.DATA)
        assert s.step == start + 8
        _exact_clocks(s.step, _clock_vector(s))
        s.save()
        r = durable_store()
        assert r.step == s.step and r.cursor == s.cursor
        _exact_clocks(r.step, _clock_vector(r))
        r.advance(store_cases.OTHER, stop=1)
        _exact_clocks(start + 9, _clock_vector(r))

    def test_session_save_above_cliff(self, durable_store):
        s = durable_store()
        s.step, s.cursor = 2**24, 128 * 2**24
        for c in _clock_vector(s):
            c.fill_(s.step)
        s.advance(store_cases.DATA)
        assert s.step == 16_777_224
        key = s.save()
        assert durable_store().head == key

    def test_checked_uint64_storage(self, durable_store):
        s = durable_store()
        s.advance(store_cases.DATA)
        path = s.folder / (s.save() + ".npz")
        with np.load(path, allow_pickle=False) as z:
            fields = ["step", "cursor", *(f"adam_{j}_step" for j in range(45, 48))]
            wrong = {k: str(z[k].dtype) for k in fields if z[k].dtype != np.dtype("<u8")}
            assert not wrong, wrong

    def test_legacy_clock_must_compare_as_integer(self, durable_store):
        # sw9-1 binary32 comparison can round a Python int *down* before
        # comparing. The archive has a valid digest but the clocks are stale.
        s = durable_store()
        s.advance(store_cases.DATA, stop=1)
        state = s.state()
        state["step"][...] = 2**24 + 1
        state["cursor"][...] = (2**24 + 1)*128
        for j in (45, 46, 47):
            state[f"adam_{j}_step"] = np.array(2**24, dtype=np.float32)
        bad = _write_candidate(s, state)
        with pytest.raises(ValueError):
            s.rollback(bad)

    def test_refuse_before_cursor_overflow(self, durable_store):
        s = durable_store()
        # Last complete all-fresh session whose cursor fits. Only 1023 bytes remain.
        s.cursor = 2**64 - 1024
        s.step = s.cursor // 128
        for c in _clock_vector(s):
            c.fill_(s.step)
        observed = []
        with pytest.raises((ValueError, OverflowError)):
            s.advance(store_cases.DATA, observe=lambda current: observed.append(current.step))
        assert not observed and s.cursor == 2**64 - 1024

    @pytest.mark.parametrize("bad", [2**24 + 1, 2**64])
    def test_negative_rounded_or_wrapped_clock(self, bad):
        _exact_clocks(2**24, [np.uint64(2**24)]*3)
        clocks = [np.float32(bad) if bad < 2**64 else np.uint64(0)] * 3
        with pytest.raises(AssertionError):
            _exact_clocks(bad, clocks)


# D07 · §8. Compare *before* reads and *after* counters against an independent
# accounting of the rows actually presented to adapt_windows.
def _cursor(n, replay):
    return 1024 + (n-1)*768 if n and replay else n*1024


def _check_cycle(i, replay, raw, start, step, cursor):
    assert len(raw) == 1025, "short input"
    assert start == _cursor(i, replay), "wrong pre-read offset"
    assert (step, cursor) == (8*(i+1), _cursor(i+1, replay)), "bad trajectory"


def _check_budgets(fresh, replay, probe_a, probe_b):
    assert fresh[100] == 102_400 and replay[100] == 77_056
    assert fresh[73] == replay[97] == 74_752, "different fresh targets"
    assert probe_a == probe_b and len(probe_a[1]) == 1025, "different future probes"
    assert probe_a[0] >= max(fresh[100]+1, replay[99]+1025), "future leakage"


class TestD07Replay:
    def test_two_100_session_arms(self, durable_store, monkeypatch):
        # Only replace the expensive backward pass. Verify each delivered
        # window, both pending draws and Algorithm R on the real UpdateStore.
        stream = np.random.default_rng(31).bytes(103_426)
        arms = []
        for replay in (False, True):
            s = durable_store("replay" if replay else "fresh")
            rng = torch.Generator().manual_seed(8)
            pool, cursors = [], [0]
            seen = []

            def observe_rows(model, update, x, y, *, observe):
                assert x.shape == y.shape == (8, 128) and x.dtype == y.dtype == torch.int64
                assert torch.equal(x[:, 1:], y[:, :-1])
                for row in torch.cat((x, y[:, -1:]), 1):
                    seen.append(bytes(row.tolist()))
                    observe(model, update)
                return [1.]*8

            monkeypatch.setattr(ondevice, "adapt_windows", observe_rows)
            for i in range(100):
                seen.clear()
                start = _cursor(i, replay)
                raw = stream[start:start+1025]
                pending = []
                if replay and i:
                    picks = torch.randperm(len(pool), generator=rng)[:2].tolist()
                    assert picks[0] != picks[1]
                    pending = [pool[p] for p in picks]
                fresh = [raw[j*128:j*128+129] for j in range(8-len(pending))]
                s.advance(raw, replay=replay)
                _check_cycle(i, replay, raw, start, s.step, s.cursor)
                assert seen == fresh + pending
                for j, row in enumerate(fresh, start // 128):
                    if j < 64:
                        pool.append(row)
                    else:
                        slot = torch.randint(j+1, (), generator=rng).item()
                        if slot < 64:
                            pool[slot] = row
                assert s.pool[:len(pool)].numpy().tobytes() == b"".join(pool)
                assert torch.equal(s.update.rng.get_state(), rng.get_state())
                cursors.append(s.cursor)
            arms.append(cursors)
        future = (102_401, stream[102_401:])
        _check_budgets(*arms, future, future)

    def test_replay_driver_cli(self):
        help_text = subprocess.check_output([sys.executable, CPU / "bench_persistence.py", "--help"],
                                            text=True, timeout=20)
        assert "--replay" in help_text, "100-session driver cannot select replay"

    @pytest.mark.parametrize("offset,n,step,end,why", [
        (256, 1025, 8, 1024, "offset"), (0, 1024, 8, 1024, "short"),
        (0, 1025, 7, 1024, "trajectory"), (0, 1025, 8, 768, "trajectory"),
    ])
    def test_negative_replay_index(self, offset, n, step, end, why):
        with pytest.raises(AssertionError, match=why):
            _check_cycle(0, True, bytes(n), offset, step, end)

    @pytest.mark.parametrize("fault", ["unequal", "different", "leakage"])
    def test_negative_probe_selection(self, fault):
        a, b = {100: 102400, 73: 74752}, {100: 77056, 99: 76288, 97: 74752}
        probe = (102401, bytes(1025))
        other = probe
        if fault == "unequal":
            b[97] += 768
        elif fault == "different":
            other = (102401, bytes(1024) + b"X")
        else:
            probe = other = (102400, bytes(1025))
        with pytest.raises(AssertionError):
            _check_budgets(a, b, probe, other)


# D01–02 · §3. The byte ledger is a design calculation. The native probe
# below runs W13's actual RamBudget without allocating those bytes.
@pytest.fixture(scope="module")
def ram_probe(tmp_path_factory):
    # Redirect ONLY the Linux probe paths to fixtures. Keep both the C++ policy
    # and its parsers intact. No privileges, cgroup writes or huge allocations.
    binary = tmp_path_factory.mktemp("admission") / "budget"
    source = (CPU / "device_plan.cpp").read_text()
    source = source.replace('"/proc/', '"proc/').replace('"/sys/', '"sys/')
    source += r"""
#include "engine.h"
#include <iostream>
bool cpu_has_avx512_vpopcntdq() { return false; }
int main(int argc, char **argv) {
    EngineConfig c;
    if (argc == 1) {
        std::cout << c.vocab << ' ' << c.dim << ' ' << c.layers << ' '
                  << c.heads << ' ' << c.ctx << ' ' << NR << ' ' << KB
                  << ' ' << sizeof(TokenQuantMeta) << ' ' << c.ram_cap_bytes;
        return 0;
    }
    RamBudget b;
    try {
        b.start(std::stoull(argv[1]));
        b.reserve({std::stoull(argv[2])});  // committed but untouched
        if (std::rename("next", "sys/fs/cgroup/memory.max")) return 2;
        b.check(std::stoull(argv[3]));
        std::cout << "admit";
    } catch (const std::runtime_error& e) {
        if (std::string(e.what()).find("RAM cap") == std::string::npos) throw;
        std::cout << "refuse";
    }
}
"""
    subprocess.run(["g++", "-std=c++17", "-fopenmp", "-I", CPU, "-x", "c++", "-", "-o", binary],
                   input=source, text=True, check=True)
    return binary


@pytest.fixture(scope="module")
def engine_config(ram_probe):
    return tuple(map(int, subprocess.check_output([ram_probe]).split()))


def _native_payload(config):
    """Live bytes through save(evaluate=...), before page and runtime overhead."""
    vocab, d, layers, heads, t, nr, kb, meta, _ = config
    shapes = [(3*d, d), (d, d), (4*d, d), (d, 4*d)]
    switches = sum(n*k for n, k in shapes)
    rows = sum(n for n, _ in shapes)
    tiles = sum(((n+nr-1)//nr) * ((k+kb-1)//kb) * nr * kb//8 for n, k in shapes)
    shared = (vocab + layers*4 + 2) * d * 4
    overlay = 2*rows + 4*d
    logits = t*vocab*4
    planes = 32*24
    inference = dict(
        embedded=layers*(switches//8 + rows*8) + shared + 28,
        engine=layers*(tiles + rows*12) + shared + t*(d//heads)*4,
        activations=(2*layers + 11)*t*d*4,
        scratch=logits + 4*t*4 + planes*(4*d//8 + 4*d*4) + 32*meta,
        boundary=2**21 + t + logits + 2*overlay*4,
        state_archive_readback=3*262_144,
    )
    learning = dict(
        dense_grad_bits=switches*(layers*4 + 5),
        pack_mask_prefix=(2*d*4*d + 8*128*d)*4,
        optimizer_pool=39_168*4 + (rows-3*d)*8 + 3*8 + 66*129,
        windows=1025 + 8*129*8,
        backward=4*128*(2*19*d + 4*heads*128 + 4*vocab + 9),
    )
    return inference, learning


def _check_payload(inference, learning):
    assert tuple(inference.values()) == (12_220_444, 15_060_992, 55_050_240, 10_264_960,
                                        2_757_120, 786_432)
    assert tuple(learning.values()) == (375_128_064, 22_020_096, 202_074, 9_281, 18_616_832)
    assert inference["engine"] + inference["activations"] + inference["scratch"] == 80_376_192
    assert sum(inference.values()) == 96_140_188
    assert sum(learning.values()) == 415_976_347
    assert sum(inference.values()) + sum(learning.values()) == 512_116_535


def _check_peak(peak, ceiling):
    assert 0 < peak < ceiling, f"kernel peak {peak} B, ceiling {ceiling} B"


class TestD01Memory:
    def test_native_four_worker_payload(self, engine_config):
        _check_payload(*_native_payload(engine_config))

    @pytest.mark.parametrize("key,change", [
        ("state_archive_readback", -262_144), ("boundary", -524_288),
        ("dense_grad_bits", -7_077_888*4), ("embedded", 10_616_832),
        ("engine", 3_590_850), ("backward", -18_616_832),
    ])
    def test_negative_simultaneous_buffers(self, engine_config, key, change):
        inference, learning = _native_payload(engine_config)
        ledger = inference if key in inference else learning
        ledger[key] += change
        with pytest.raises(AssertionError):
            _check_payload(inference, learning)

    def test_inference_defers_training(self, tmp_path, monkeypatch):
        engine = Mock(plan={"prefill_threads": 1})
        engine.forward.return_value = np.zeros((1, 256), dtype=np.float32)
        trainer = Mock()
        monkeypatch.setattr(torch, "set_num_threads", Mock())
        with standalone.Standalone(tmp_path, tmp_path / "store", engine_factory=lambda *a, **kw: engine,
                                   trainer_factory=trainer) as model:
            model.infer(b"\0")
        trainer.assert_not_called()

    @pytest.mark.parametrize("ceiling", [10_000_000_000, 2_000_000_000])
    def test_harness_peak_so_far(self, ceiling, ram_probe):
        # Include the probe build even when this test runs by itself.
        # Linux kernel high-water marks of this harness and its largest child.
        for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN):
            _check_peak(resource.getrusage(who).ru_maxrss * 1024, ceiling)

    @pytest.mark.parametrize("ceiling", [10_000_000_000, 2_000_000_000])
    def test_negative_transient_spike(self, ceiling):
        with pytest.raises(AssertionError, match="kernel peak"):
            _check_peak(max([80_000_000, ceiling, 90_000_000]), ceiling)


def _check_admission(admitted, rss, cap, delta, host, remaining):
    # D contains outstanding commitments and possible refaults. RSS is charged once.
    expected = rss + delta < cap and 4*delta <= 3*min(host, remaining)
    assert admitted == expected, f"RSS={rss}, D={delta}, cap={cap}, host={host}, remaining={remaining}"


class TestD02Admission:
    def test_python_default_cap(self):
        assert standalone.DEFAULT_CAP == 2_000_000_000

    def test_native_default_cap(self, engine_config):
        assert engine_config[-1] == 2_000_000_000

    @pytest.fixture
    def limits(self, monkeypatch):
        # Fake VmSize, soft/hard limits and the setter. Never change pytest's limits.
        limits = Mock(RLIMIT_AS=resource.RLIMIT_AS, RLIM_INFINITY=-1)
        limits.getrlimit.return_value = (-1, -1)
        monkeypatch.setattr(standalone, "resource", limits)
        path = Mock()
        path.return_value.read_text.return_value = "VmSize: 10000 kB\nVmRSS: 5000 kB\n"
        monkeypatch.setattr(standalone, "Path", path)
        return limits

    def test_lower_override(self, limits):
        assert standalone.limit_process(500_000_000) == 500_000_000

    def test_override_cannot_raise_cap(self, limits):
        try:
            effective = standalone.limit_process(2_000_000_001)
        except ValueError:
            return
        assert 0 < effective <= 2_000_000_000

    def test_rss_is_not_address_space(self, limits):
        standalone.limit_process(500_000_000)
        limits.setrlimit.assert_not_called()

    @pytest.mark.parametrize("extra,pending,cap,host,job,high", [
        pytest.param(3, 0, 8, 4, 20, 20, id="exact-75pct-host"),
        pytest.param(4, 0, 8, 4, 20, 20, id="host-pressure"),
        pytest.param(4, 0, 8, 20, 4, 20, id="job-pressure-before-phase"),
        pytest.param(4, 0, 8, 20, 20, 4, id="memory-high"),
        pytest.param(4, 0, 4, 20, 20, 20, id="strict-cap"),
        pytest.param(3, 2, 4, 20, 20, 20, id="outstanding-reservation"),
        pytest.param(3, 0, 4, 20, 20, 20, id="incremental-only"),
    ])
    def test_native_admission(self, ram_probe, tmp_path, extra, pending, cap, host, job, high):
        # Input units are pages. Fake a tighter job limit between reserve and check.
        p = os.sysconf("SC_PAGE_SIZE")
        proc = tmp_path / "proc"
        group = tmp_path / "sys/fs/cgroup"
        (proc / "self").mkdir(parents=True)
        group.mkdir(parents=True)
        (proc / "self/statm").write_text("5000 1000\n")
        (proc / "self/cgroup").write_text("0::/\n")
        (proc / "meminfo").write_text(f"MemAvailable: {host*p//1024} kB\n")
        (group / "memory.current").write_text(str(1000*p))
        (group / "memory.max").write_text(str(1020*p))
        (group / "memory.high").write_text(str((1000+high)*p))
        (tmp_path / "next").write_text(str((1000+job)*p))
        limit = (1000+cap)*p
        result = subprocess.check_output([ram_probe, str(limit), str(pending*p), str(extra*p)],
                                         cwd=tmp_path, text=True)
        assert result in ("admit", "refuse")
        _check_admission(result == "admit", 1000*p, limit, (extra+pending)*p, host*p, min(job, high)*p)

    @pytest.mark.parametrize("wrong,delta,host,remaining", [
        (True, 100, 200, 200), (True, 76, 100, 200), (True, 76, 200, 100),
        (False, 75, 100, 100),  # charging RSS twice would deny this valid request
    ])
    def test_negative_bad_decisions(self, wrong, delta, host, remaining):
        with pytest.raises(AssertionError, match="RSS="):
            _check_admission(wrong, 900, 1000, delta, host, remaining)
