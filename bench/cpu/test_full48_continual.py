"""S-W12b checks using a tiny CPU learner and synthetic telemetry."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import bench_full48_continual as run
from verify_full48_continual import verdict


def example():
    return [dict(session=i, local_gain_bpb=.001, held_bpb=2.,
                 reload_error_bpb=0., reopen_error_bpb=0., rollback_error_bpb=0.,
                 training_s=1., voting_s=1., save_s=1., load_s=1., archive_s=1.,
                 reload_verify_s=1., wall_s=6., wall_with_probe_s=7., process_wall_s=9.,
                 disk=dict(bytes=i), peak_disk=dict(bytes=10**9), checkpoint_bytes=100)
            for i in range(1, 26)]


def test_complete_run_and_gates():
    rows = example()
    rows[0].update(held_bpb=.015, reload_error_bpb=.0005)
    rows[1].update(held_bpb=.014, rollback_error_bpb=.0005)
    for r in rows[2:]:
        r.update(held_bpb=-.001)
    assert verdict(rows, 0., 10**10-1)["verdict"] == "KEEP"
    rows[6].update(held_bpb=.0150001, wall_s=300., peak_disk={"bytes": 10**9+1},
                   reopen_error_bpb=.00051, rollback_error_bpb=.00051)
    result = verdict(rows, 0., 10**10)
    assert result["peak_session"] == 7 and result["over_limit_sessions"] == [7]
    assert result["final_drift_bpb"] < 0
    assert {k for k, passed in result["gates"].items() if passed} == {"median_gain", "last_gain"}
    with pytest.raises(ValueError, match="complete"):
        verdict(rows[:-1], 0., 1)


def test_mean_does_not_hide_collapse():
    rows = example()
    for r in rows[:13]:
        r.update(local_gain_bpb=0.)
    rows[13].update(local_gain_bpb=1.)
    rows[-1].update(local_gain_bpb=-.02)
    result = verdict(rows, 2., 1)
    assert result["mean_gain_bpb"] > .001 and result["median_gain_bpb"] == 0
    assert not result["gates"]["median_gain"] and not result["gates"]["last_gain"]
    assert result["improving"] == 11 and result["improving_fraction"] == 11/25


def test_store_does_not_overwrite_or_ignore_files(tmp_path):
    run.publish(tmp_path / "model", b"first")
    with pytest.raises(FileExistsError):
        run.publish(tmp_path / "model", b"second")
    assert (tmp_path / "model").read_bytes() == b"first"
    assert run.usage(tmp_path)["bytes"] >= 5


def test_boundary_keeps_all_weights_and_resets_only_session_state(tmp_path):
    torch = pytest.importorskip("torch")
    root = Path(__file__).resolve().parents[2]
    run.bind(SimpleNamespace(source=root))
    from update_kernels import UpdateKernels
    import subprocess
    subprocess.run(["make", "-C", str(root / "bench/cpu"), "libhm_cpu.so"], check=True)

    def fresh():
        torch.manual_seed(7)
        model = run.device.train.Tiny(layers=2, dim=16)
        u = run.device.FullModel(model, 7, UpdateKernels("scalar"))
        u.restore_base([(run.np.packbits(q.weight.detach().numpy() > 0, axis=1), a, -.5*a)
                        for q, a in zip(u.layers, u.alpha_0, strict=True)])
        return u

    original = fresh()
    data = bytes(range(256))*4 + b"x"
    run.full48.train_steps(original, data)
    with torch.no_grad():
        original.bits[0][0, 0] ^= 1
        original.density[0] = original.bits[0].float().mean(1)
        original.install()
    encoded = run.boundary(original)
    path = tmp_path / "01.bin"
    digest = run.publish(path, encoded)
    meta = dict(session=1, base=run.store.P3B_HASHES, boundary_sha256=digest,
                model_sha256=run.weights(original))
    (tmp_path / "01.json").write_text(json.dumps(meta))
    nxt = fresh()
    initial = run.weights(nxt)
    assert initial != meta["model_sha256"]
    run.reopen(tmp_path, 1, nxt)
    assert run.boundary(nxt) == encoded and run.weights(nxt) == meta["model_sha256"]
    assert all(torch.equal(a, b) for a, b in zip(nxt.density, original.density))
    assert nxt.step_n == 0 and not nxt.records and not nxt.flips
    assert all(not e.any() for e in nxt.evid)
    assert all(s["step"].item() == 0 for s in nxt.opt.state.values())
    run.full48.train_steps(nxt, data)
    with pytest.raises(ValueError, match="new window"):
        run.reopen(tmp_path, 1, nxt)
    path.write_bytes(encoded[:-1] + bytes([encoded[-1] ^ 1]))
    with pytest.raises(ValueError, match="bad boundary"):
        run.reopen(tmp_path, 1, fresh())


def stress_rows():
    rows = example() * 4
    return [dict(r, session=i, held_bpb=.015, wall_s=15., peak_disk={"bytes": 2*10**9},
                 local_gain_bpb=0. if i <= 20 else .001) for i, r in enumerate(rows, 1)]


def test_stress_inclusive_limits_and_final_retention():
    rows = stress_rows()
    rows[1]["held_bpb"] = .016  # report peak separately, retention is final vs initial
    rows[0]["local_gain_bpb"] = -1.
    result = verdict(rows, 0., 3_000_000_000, w12c=True)
    assert result["verdict"] == "PASS" and all(result["gates"].values())
    assert result["improving"] == 80 and result["improving_fraction"] == .8
    assert result["over_limit_sessions"] == [2]
    assert result["final_drift_bpb"] == .015
    with pytest.raises(ValueError, match="complete"):
        verdict(rows[:25], 0., 1, w12c=True)
    rows[-1]["session"] = 99
    with pytest.raises(ValueError, match="complete"):
        verdict(rows, 0., 1, w12c=True)


@pytest.mark.parametrize("field,value,failed", [
    ("held_bpb", .015000001, "retention"),
    ("local_gain_bpb", .00099999, "last_gain"),
    ("reload_error_bpb", 1e-15, "reload"),
    ("reopen_error_bpb", 1e-15, "reload"),
    ("rollback_error_bpb", 1e-15, "rollback"),
    ("wall_s", 15.00001, "wall"),
])
def test_stress_individual_failures(field, value, failed):
    rows = stress_rows()
    rows[-1][field] = value
    result = verdict(rows, 0., 1, w12c=True)
    assert result["verdict"] == "FAIL"
    assert {k for k, passed in result["gates"].items() if not passed} == {failed}


def test_stress_independent_median_improvement_and_memory():
    rows = stress_rows()
    rows[20]["local_gain_bpb"] = 0.
    gates = verdict(rows, 0., 3_000_000_001, w12c=True)["gates"]
    assert gates["median_gain"] and not gates["improving"] and not gates["rss"]
    for row in rows[:51]:
        row["local_gain_bpb"] = .0009
    gates = verdict(rows, 0., 3_000_000_000, w12c=True)["gates"]
    assert not gates["median_gain"] and gates["improving"] and gates["rss"]


def test_stress_stream_identity_and_worker_range(tmp_path, monkeypatch):
    raw = bytes(range(256)) * 8 + b"x"
    last = dict(session=100, sha256=run.sha(raw), train_sha256=run.sha(raw[:1025]),
                probe_sha256=run.sha(raw[1024:]))
    encoded = json.dumps(dict(streams=[None] * 99 + [last])).encode()
    (tmp_path / "manifest.json").write_bytes(encoded)
    path = tmp_path / "100.bin"
    path.write_bytes(raw)
    monkeypatch.setattr(run, "W12C_MANIFEST", run.sha(encoded))
    assert run.stream(tmp_path, 100, True) == (path, raw, last)
    with pytest.raises(ValueError, match="manifest"):
        run.stream(tmp_path, 1)
    for n in (0, 101):
        with pytest.raises(ValueError, match="session"):
            run.stream(tmp_path, n, True)
    path.write_bytes(raw[:-1] + b"y")
    with pytest.raises(ValueError, match="wrong stream"):
        run.stream(tmp_path, 100, True)
