"""Step profiling is observational and reports only the requested training window."""
import hashlib
import json
import runpy
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
EXP = Path(__file__).resolve().parent.parent / "training" / "experiments"
sys.path.insert(0, str(EXP))
import train as CH
from step_profile import RANGES, STEP, _trace_times


def test_trace_overlap_uses_union_and_fails_closed():
    def event(name, start, duration, cat="user_annotation"):
        return dict(name=name, ts=start, dur=duration, ph="X", cat=cat)

    events = [event(STEP, 0, 40)]
    events += [event(name, i * 10, 10) for i, name in enumerate(RANGES)]
    trace = {"traceEvents": events}
    wall, exposed, _ = _trace_times(trace, 1, False)
    assert wall == 40
    assert exposed == dict.fromkeys(RANGES, 10)
    assert _trace_times(trace, 1, True)[1] == dict.fromkeys(RANGES, None)
    events.extend([event("a", 5, 10, "kernel"), event("b", 12, 10, "gpu_memcpy")])
    wall, exposed, _ = _trace_times(trace, 1, True)
    assert wall == 40
    assert exposed == dict(zip(RANGES, (5, 0, 8, 10)))
    assert _trace_times(trace, 2, True)[0] is None


def test_profile_ten_steps_bit_identical(tmp_path, monkeypatch, capsys):
    data = tmp_path / "bytes.u8"
    data.write_bytes(b"the cell divides and learns bits\n" * 80_000)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(CH, "CTX", CH.CTX)
    monkeypatch.setattr(CH, "VOCAB", CH.VOCAB)
    monkeypatch.setattr(CH, "EASE", CH.EASE.copy())
    monkeypatch.setattr(sys, "path", sys.path.copy())
    original = CH.chunked_ce_loss
    losses = []

    def capture_loss(*args, **kwargs):
        loss = original(*args, **kwargs)
        losses.append(loss.detach().numpy().tobytes())
        return loss

    monkeypatch.setattr(CH, "chunked_ce_loss", capture_loss)

    def run(out, options):
        losses.clear()
        monkeypatch.setattr(sys, "argv", [str(EXP / "run_binary_chassis.py"),
            "--arm", "bivote", "--steps", "10", "--seed", "1234",
            "--layers", "2", "--dim", "32", "--ctx", "32", "--batch", "4",
            "--data-file", str(data), "--out", str(out), *options])
        state = runpy.run_path(str(EXP / "run_binary_chassis.py"), run_name="__main__")
        output = capsys.readouterr().out
        result = json.loads(output.split("RESULT ", 1)[1])
        assert result["status"] == "DONE", result
        assert len(losses) == 10
        # Real elapsed wall/train time and throughput cannot be bit-identical.
        for key in ("wall_s", "train_s", "bytes_per_s"):
            result.pop(key)
        curve = [json.loads(line) for line in (out / "curve_bivote.jsonl").read_text().splitlines()]
        for row in curve:
            row.pop("t_train_s")
        assert [row["steps"] for row in curve] == [0, 10]
        tr = state["trainer"]
        digest = hashlib.sha256()
        for t in list(state["model"].parameters()) + tr.bits + tr.evid + tr.alpha + tr.beta + [tr.rng.get_state()]:
            digest.update(t.detach().contiguous().numpy().tobytes())
        return result, curve, losses.copy(), digest.hexdigest(), tr.eta_mult

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            expected = run(tmp_path / "off", [])
            assert run(tmp_path / "zero", ["--profile-steps", "0"]) == expected
            assert run(tmp_path / "on", ["--profile-steps", "7"]) == expected
    finally:
        torch.set_num_threads(threads)
    assert not list((tmp_path / "off").glob("profile_*"))
    assert not list((tmp_path / "zero").glob("profile_*"))
    summary = json.loads((tmp_path / "on/profile_bivote_summary.json").read_text())
    trace = json.loads((tmp_path / "on" / summary["trace"]).read_text())
    assert (summary["warmup_steps"], summary["first_step"], summary["last_step"]) == (3, 4, 10)
    assert summary["profiled_steps"] == 7
    assert summary["total_step_wall_us"] > 0
    for name in RANGES:
        row = summary["ranges"][name]
        assert row["calls_per_step"] == 1
        assert row["self_cpu_us_per_step"] > 0
        assert row["cuda_us_per_step"] == 0
        assert row["exposed_host_us_per_step"] >= row["self_cpu_us_per_step"]
    step_events = [e for e in trace["traceEvents"]
                   if e.get("cat") == "user_annotation" and e.get("name") == STEP]
    assert len(step_events) == 7


@pytest.mark.parametrize("options", [
    ["--profile-steps", "-1"],
    ["--profile-steps", "1"],
    ["--steps", "3", "--profile-steps", "1"],
    ["--steps", "10", "--profile-steps", "8"],
])
def test_profile_rejects_invalid_window(options, monkeypatch):
    monkeypatch.setattr(sys, "argv", [str(EXP / "run_binary_chassis.py"),
                                      "--arm", "bivote", *options])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(EXP / "run_binary_chassis.py"), run_name="__main__")
    assert exc.value.code == 2
