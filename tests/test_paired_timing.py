"""Test S-W15 measurement policy without a checkpoint or an actual timing run."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench/cpu"))
import paired_timing


def row(wall, rss):
    return dict(wall_s=wall, load_s=wall-.9, updates_s=.8, save_s=.1,
                process_wall_s=wall+1, peak_rss_bytes=rss)


def test_regression_gate_includes_io_and_keeps_outliers():
    pairs = [dict(w10=row(1, 900), w15=row(1.1, 400)) for _ in range(5)]
    pairs[0]["w15"] = row(4, 520)
    summary = paired_timing.summarize(pairs)
    assert summary["wall_passed"] and summary["wall_ratio"] == 1.1
    assert summary["peak_rss_bytes"] == {"w10": 900, "w15": 520}
    for p in pairs[1:3]:
        p["w15"] = row(1.101, 400)
    assert not paired_timing.summarize(pairs)["wall_passed"]


def test_paired_order_per_seed_gate_and_overlay_check(tmp_path, monkeypatch):
    calls = []

    def run(cmd, cwd):
        seed = int(cmd[cmd.index("--seed")+1])
        calls.append(cwd.name)
        slow = seed == 8 and cwd.name == "w15"
        Path(cmd[4]).write_bytes(b"overlay" if len(calls) <= 31 else b"different")
        return json.dumps(dict(**row(1.2 if slow else 1., 400), steps=8, losses=[1.] * 8,
                               flips=0, control=False, rescue=True, backend="avx512",
                               threads=4, seed=seed, offset=int(cmd[cmd.index("--offset")+1])))

    monkeypatch.setattr(paired_timing.subprocess, "check_output", run)
    args = (tmp_path / "w10", tmp_path / "w15", tmp_path)
    report = paired_timing.timing(*args, tmp_path / "ok", 4, "avx512", [(7, 1), (8, 2), (9, 3)])
    assert calls == ["w10", "w15", "w15", "w10"] * 7 + ["w10", "w15"]
    assert report["overall"]["wall_passed"] and not report["seeds"]["8"]["wall_passed"]
    assert not report["wall_passed"]
    with pytest.raises(ValueError, match="mismatched update"):
        paired_timing.timing(*args, tmp_path / "bad", 4, "avx512", [(7, 1)])
