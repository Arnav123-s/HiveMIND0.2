"""Exercise laptop wiring without a remote host, model weights, or thermal sensors."""
import json
from pathlib import Path
import runpy
import subprocess

import pytest

from checkpoint_inputs import P3B_HASHES

RUNNER = runpy.run_path(str(Path(__file__).with_name("sr3-laptop.py")))


@pytest.fixture
def local_check(tmp_path, monkeypatch):
    (tmp_path / "README.md").write_bytes(b"x" * 5121)
    active = set()

    def run(fault=None):
        rolled = False

        def cli(cmd, *, cwd, stdout, text):
            nonlocal rolled
            assert cwd == tmp_path and cmd[1] == "bench/cpu/standalone.py"
            assert cmd[2:4] == [tmp_path / "export", tmp_path / "store"]
            deep = "--deep-adapt" in cmd
            mode = deep and fault != "shared"
            result = {}
            if "--learn" in cmd:
                assert cmd[-4:] == ["--learn", "README.md", "--offset", "4096"]
                active.add(mode)
                result["losses"] = [1.0] * 8
            elif "--rollback" in cmd:
                assert cmd[-1] == "P3b"
                active.remove(mode)
                if not deep:
                    rolled = True
            else:
                assert cmd[-2:] == ["--infer", tmp_path / "prompt"]
                result["logits_sha256"] = ("a" if mode in active and fault != "no overlay" else "b") * 64
            saved = mode in active
            result.update(head=(("1" if mode else "2") * 64 if saved else P3B_HASHES),
                          step=8 if saved else 0, cursor=1024 if saved else 0)
            if not deep:
                restart = "--infer" in cmd
                result.update(uuid="e19093e9-f6e2-41bb-8899-b345b3235fdc",
                              sequence=int(saved), parent=P3B_HASHES,
                              state_key=result["head"], restored_from=None)
                if rolled:
                    result.update(head="3" * 64, parent="2" * 64, sequence=2, restored_from=P3B_HASHES)
                    if fault == "rewind" or (fault == "lost receipt" and restart):
                        result["head"] = P3B_HASHES
                    if fault == "wrong sequence":
                        result["sequence"] = 1
            return subprocess.CompletedProcess(cmd, 0, json.dumps(result))

        monkeypatch.setattr(subprocess, "run", cli)
        RUNNER["cli_check"](tmp_path, tmp_path / "export", tmp_path, tmp_path)
        assert not active

    return run


def test_check_exercises_both_cli_modes(local_check, tmp_path):
    local_check()
    report = json.loads((tmp_path / "check.json").read_text())
    assert report["passed"] and report["processes"] == 10
    rows = [json.loads(line) for line in (tmp_path / "cli.jsonl").read_text().splitlines()]
    assert all({"host_noisy", "steal_pct", "total_ticks", "steal_ticks"} <= r.keys() for r in rows)
    for mode in ("default", "deep-adapt"):
        assert [r["phase"] for r in rows if r["mode"] == mode] == [
            "base", "learn", "reload", "rollback", "restored"]


@pytest.mark.parametrize("fault", ["shared", "no overlay"])
def test_check_rejects_miswiring(local_check, fault, tmp_path):
    with pytest.raises(SystemExit, match="inherited|reload"):
        local_check(fault)
    assert not (tmp_path / "check.json").exists()


@pytest.mark.parametrize("fault", ["rewind", "lost receipt", "wrong sequence"])
def test_check_rejects_rollback_history_loss(local_check, fault, tmp_path):
    with pytest.raises(SystemExit, match="rollback"):
        local_check(fault)
    assert not (tmp_path / "check.json").exists()


def test_rejects_nonlocal_ref(tmp_path):
    with pytest.raises(SystemExit, match="invalid commit"):
        RUNNER["tree"]("origin/main", tmp_path / "candidate")
