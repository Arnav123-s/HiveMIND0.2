"""Tests for scripts/fusion_probe.py — build-only probe; no server started."""
import hashlib
import json
import math
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import scripts.fusion_probe as M


# ---------------------------------------------------------------------------
# sha256
# ---------------------------------------------------------------------------

def test_sha256_matches_known(tmp_path):
    p = tmp_path / "file.bin"
    p.write_bytes(b"hello world")
    expected = hashlib.sha256(b"hello world").hexdigest()
    assert M.sha256(p) == expected


def test_sha256_empty_file(tmp_path):
    p = tmp_path / "empty.bin"
    p.write_bytes(b"")
    expected = hashlib.sha256(b"").hexdigest()
    assert M.sha256(p) == expected


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

def test_constants_present():
    assert M.DNA == "t80"
    assert M.TRUNK == "g81trunk"
    assert len(M.CELLS) == 4
    assert "g81sources" in M.CELLS
    assert "g81code"    in M.CELLS
    assert "g81data"    in M.CELLS
    assert "g81words"   in M.CELLS
    assert len(M.CELL_SHAS) == 4
    assert M.TRUNK_SHA  # non-empty
    assert M.STORE_REPO == "asrinna118/hivemind-cells"
    assert len(M.STORE_REV) == 40


def test_all_members_contains_trunk_and_cells():
    assert M.TRUNK in M.ALL_MEMBERS
    for c in M.CELLS:
        assert c in M.ALL_MEMBERS


def test_h_walk_seeds_count():
    assert len(M.H_WALK_SEEDS) == 5
    for seed in M.H_WALK_SEEDS:
        assert "h_walk" in seed


# ---------------------------------------------------------------------------
# Quarantine filter
# ---------------------------------------------------------------------------

def test_filter_quarantine_removes_matching(tmp_path, monkeypatch):
    task_text = "sample task text"
    task_sha = hashlib.sha256(task_text.encode()).hexdigest()
    q_path = tmp_path / "QUARANTINE.jsonl"
    q_path.write_text(json.dumps({"sha256": task_sha, "why": "test"}) + "\n")
    monkeypatch.setattr(M, "ROOT", tmp_path)
    # Create the expected directory structure
    (tmp_path / "training" / "data").mkdir(parents=True)
    (tmp_path / "training" / "data" / "QUARANTINE.jsonl").write_text(
        json.dumps({"sha256": task_sha, "why": "test"}) + "\n"
    )
    task = ("tid1", "field", "kind", task_text, lambda x: True)
    assert M.filter_quarantine([task]) == []


def test_filter_quarantine_keeps_non_matching(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "ROOT", tmp_path)
    (tmp_path / "training" / "data").mkdir(parents=True)
    (tmp_path / "training" / "data" / "QUARANTINE.jsonl").write_text(
        json.dumps({"sha256": "aabbcc", "why": "test"}) + "\n"
    )
    task = ("tid1", "field", "kind", "clean task text", lambda x: True)
    result = M.filter_quarantine([task])
    assert len(result) == 1


def test_filter_quarantine_no_file_keeps_all(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "ROOT", tmp_path)
    # No QUARANTINE.jsonl
    tasks = [("t1", "f", "k", "text", lambda x: True)]
    assert M.filter_quarantine(tasks) == tasks


# ---------------------------------------------------------------------------
# _fuse_distributions
# ---------------------------------------------------------------------------

def test_fuse_distributions_identical_returns_argmax():
    probs = [("hello", 0.9), ("world", 0.1)]
    # Both cells identical
    result = M._fuse_distributions([probs, probs])
    assert result == "hello"


def test_fuse_distributions_prefers_sharp_cell():
    # Cell A: very sharp on "foo" (low entropy)
    cell_a = [("foo", 0.99), ("bar", 0.01)]
    # Cell B: flat (high entropy)
    cell_b = [("foo", 0.5), ("bar", 0.3), ("baz", 0.2)]
    result = M._fuse_distributions([cell_a, cell_b])
    assert result == "foo"  # sharp cell dominates via inverse-entropy


def test_fuse_distributions_none_input_returns_none():
    probs = [("tok", 0.8), ("tok2", 0.2)]
    result = M._fuse_distributions([probs, None])
    assert result is None


def test_fuse_distributions_empty_returns_none():
    assert M._fuse_distributions([]) is None


def test_fuse_distributions_all_zero_entropy_handled():
    # Deterministic distribution (entropy = 0 → weight = 1/eps, clamped)
    cell_a = [("only", 1.0)]
    cell_b = [("other", 1.0)]
    result = M._fuse_distributions([cell_a, cell_b])
    # Should not crash; returns one of the two top tokens
    assert result in ("only", "other")


# ---------------------------------------------------------------------------
# run_task (check_fn application)
# ---------------------------------------------------------------------------

def test_run_task_pass():
    check = lambda ans: ans.strip() == "42"
    assert M.run_task("url", "question", check, "42") is True


def test_run_task_fail():
    check = lambda ans: ans.strip() == "42"
    assert M.run_task("url", "question", check, "43") is False


def test_run_task_check_exception_returns_false():
    def bad_check(ans):
        raise ValueError("bad")
    assert M.run_task("url", "question", bad_check, "anything") is False


# ---------------------------------------------------------------------------
# fetch_cells — SHA mismatch triggers SystemExit
# ---------------------------------------------------------------------------

def test_fetch_cells_sha_mismatch_exits(tmp_path, monkeypatch):
    fake_ternary = types.ModuleType("team.ternary")
    adapters_dir = tmp_path / "adapters"
    adapters_dir.mkdir()
    fake_ternary.ADAPTERS = adapters_dir
    import team as team_pkg
    monkeypatch.setitem(sys.modules, "team.ternary", fake_ternary)
    monkeypatch.setattr(team_pkg, "ternary", fake_ternary, raising=False)

    download_calls = []

    def fake_dl(**kwargs):
        download_calls.append(kwargs.get("filename", ""))
        p = tmp_path / "bad.gguf"
        p.write_bytes(b"wrong")
        return str(p)

    with pytest.raises(SystemExit, match="SHA mismatch"):
        M.fetch_cells(tmp_path, tok=None, download=fake_dl)

    assert len(download_calls) > 0


def test_fetch_cells_uses_cache(tmp_path, monkeypatch):
    """Cache hit on first member skips its download."""
    adapters_dir = tmp_path / "adapters"
    adapters_dir.mkdir()

    fake_ternary = types.ModuleType("team.ternary")
    fake_ternary.ADAPTERS = adapters_dir
    import team as team_pkg
    monkeypatch.setitem(sys.modules, "team.ternary", fake_ternary)
    monkeypatch.setattr(team_pkg, "ternary", fake_ternary, raising=False)

    # Pre-create cached file for TRUNK with correct SHA
    trunk_dest = adapters_dir / f"t80+{M.TRUNK}.gguf"
    trunk_dest.write_bytes(b"fake_trunk")
    real_trunk_sha = M.TRUNK_SHA
    trunk_store_name = f"t80.{M.TRUNK}.gguf"

    download_calls = []

    def fake_dl(**kwargs):
        download_calls.append(kwargs.get("filename", ""))
        p = tmp_path / "bad.gguf"
        p.write_bytes(b"wrong_bytes")
        return str(p)

    # Patch sha256 to return correct hash only for trunk_dest
    monkeypatch.setattr(M, "sha256", lambda p: real_trunk_sha if str(p) == str(trunk_dest) else "wrong")

    with pytest.raises(SystemExit, match="SHA mismatch"):
        M.fetch_cells(tmp_path, tok=None, download=fake_dl)

    # trunk should NOT have been downloaded (cache hit)
    assert all(trunk_store_name not in d for d in download_calls), (
        f"Trunk was re-downloaded despite cache hit; calls={download_calls}"
    )


# ---------------------------------------------------------------------------
# _extract_layer_weights — returns None if gguf-py not usable or parse fails
# ---------------------------------------------------------------------------

def test_extract_layer_weights_missing_file(tmp_path):
    result = M._extract_layer_weights(tmp_path / "nonexistent.gguf")
    assert result is None


def test_extract_layer_weights_bad_file(tmp_path):
    p = tmp_path / "bad.gguf"
    p.write_bytes(b"not a gguf file at all")
    result = M._extract_layer_weights(p)
    assert result is None


# ---------------------------------------------------------------------------
# _pick_best_cell_by_profile
# ---------------------------------------------------------------------------

def test_pick_best_cell_by_profile_no_weights():
    profiles = {c: {0: 0.5, 1: 0.5} for c in M.CELLS}
    result = M._pick_best_cell_by_profile(profiles, None)
    assert result in M.CELLS


def test_pick_best_cell_by_profile_matches_weights():
    # Cell 'g81code' has all weight on layer 3
    profiles = {
        "g81sources": {0: 0.5, 1: 0.5},
        "g81code":    {3: 1.0},
        "g81data":    {1: 0.3, 2: 0.7},
        "g81words":   {0: 1.0},
    }
    unc_weights = {3: 1.0}  # uncertainty is all in layer 3
    result = M._pick_best_cell_by_profile(profiles, unc_weights)
    assert result == "g81code"


# ---------------------------------------------------------------------------
# arm_trunk — mocked HTTP
# ---------------------------------------------------------------------------

def _make_fake_ternary(monkeypatch, url="http://127.0.0.1:8096"):
    fake_ternary = types.ModuleType("team.ternary")
    fake_ternary.ADAPTERS = Path("/tmp/adapters")
    fake_ternary._on = MagicMock()
    import team as team_pkg
    monkeypatch.setitem(sys.modules, "team.ternary", fake_ternary)
    monkeypatch.setattr(team_pkg, "ternary", fake_ternary, raising=False)
    return fake_ternary


def test_arm_trunk_pass(monkeypatch):
    _make_fake_ternary(monkeypatch)
    tasks = [("t1", "field", "kind", "What is 2+2?", lambda ans: ans.strip() == "4")]
    monkeypatch.setattr(M, "decode_one", lambda url, member, prompt: "4")
    result = M.arm_trunk("http://127.0.0.1:8096", tasks)
    assert result["arm"] == "S_trunk"
    assert result["passed"] == 1
    assert result["measured"] == 1
    assert result["score"] == 1.0


def test_arm_trunk_fail(monkeypatch):
    _make_fake_ternary(monkeypatch)
    tasks = [("t1", "field", "kind", "What is 2+2?", lambda ans: ans.strip() == "4")]
    monkeypatch.setattr(M, "decode_one", lambda url, member, prompt: "5")
    result = M.arm_trunk("http://127.0.0.1:8096", tasks)
    assert result["passed"] == 0
    assert result["score"] == 0.0


def test_arm_trunk_server_error_not_measured(monkeypatch):
    _make_fake_ternary(monkeypatch)
    tasks = [("t1", "field", "kind", "task", lambda ans: True)]

    def boom(url, member, prompt):
        raise RuntimeError("server down")

    monkeypatch.setattr(M, "decode_one", boom)
    result = M.arm_trunk("http://127.0.0.1:8096", tasks)
    assert result["measured"] == 0
    assert result["score"] is None


# ---------------------------------------------------------------------------
# arm_hive — agree/disagree behaviour
# ---------------------------------------------------------------------------

def test_arm_hive_agree_delivers_trunk(monkeypatch):
    _make_fake_ternary(monkeypatch)
    tasks = [("t1", "field", "kind", "task", lambda ans: ans.strip() == "trunk_answer")]
    call_order = []

    def fake_decode(url, member, prompt):
        call_order.append(member)
        return "trunk_answer"  # both trunk and cell agree

    monkeypatch.setattr(M, "decode_one", fake_decode)
    result = M.arm_hive("http://127.0.0.1:8096", tasks, "g81code")
    assert result["passed"] == 1
    assert result["details"][0]["agreed"] is True


def test_arm_hive_disagree_uses_cell_answer(monkeypatch):
    _make_fake_ternary(monkeypatch)
    tasks = [("t1", "field", "kind", "task", lambda ans: ans.strip() == "cell_answer")]
    call_seq = iter(["trunk_answer", "cell_answer"])

    def fake_decode(url, member, prompt):
        return next(call_seq)

    monkeypatch.setattr(M, "decode_one", fake_decode)
    result = M.arm_hive("http://127.0.0.1:8096", tasks, "g81code")
    assert result["passed"] == 1
    assert result["details"][0]["agreed"] is False


# ---------------------------------------------------------------------------
# arm_union — oracle behaviour
# ---------------------------------------------------------------------------

def test_arm_union_any_cell_pass_counts(monkeypatch):
    _make_fake_ternary(monkeypatch)
    tasks = [("t1", "field", "kind", "task", lambda ans: ans.strip() == "correct")]
    call_idx = [0]

    def fake_decode(url, member, prompt):
        idx = call_idx[0]
        call_idx[0] += 1
        return "correct" if member == "g81data" else "wrong"

    monkeypatch.setattr(M, "decode_one", fake_decode)
    result = M.arm_union("http://127.0.0.1:8096", tasks)
    assert result["passed"] == 1
    assert result["score"] == 1.0


def test_arm_union_all_fail(monkeypatch):
    _make_fake_ternary(monkeypatch)
    tasks = [("t1", "field", "kind", "task", lambda ans: False)]
    monkeypatch.setattr(M, "decode_one", lambda url, member, prompt: "wrong")
    result = M.arm_union("http://127.0.0.1:8096", tasks)
    assert result["passed"] == 0
    assert result["score"] == 0.0


# ---------------------------------------------------------------------------
# arm_collective_p2 — NOT_MEASURED if profile extraction fails
# ---------------------------------------------------------------------------

def test_arm_collective_p2_no_profiles_not_measured(monkeypatch):
    _make_fake_ternary(monkeypatch)
    tasks = [("t1", "f", "k", "task", lambda ans: True)]
    monkeypatch.setattr(M, "_build_cell_layer_profiles", lambda adapters: None)
    result = M.arm_collective_p2("http://127.0.0.1:8096", tasks)
    assert result["measured"] == 0
    assert result["score"] is None
    assert "NOT_MEASURED" in result.get("blocker", "")


def test_arm_collective_p2_with_profiles(monkeypatch):
    _make_fake_ternary(monkeypatch)
    tasks = [("t1", "f", "k", "task", lambda ans: ans.strip() == "ok")]

    fake_profiles = {c: {0: 0.5, 1: 0.5} for c in M.CELLS}
    monkeypatch.setattr(M, "_build_cell_layer_profiles", lambda adapters: fake_profiles)
    monkeypatch.setattr(M, "_first_token_entropy", lambda url, prompt: 5.0)  # high → cell admission
    monkeypatch.setattr(M, "decode_one", lambda url, member, prompt: "ok")
    result = M.arm_collective_p2("http://127.0.0.1:8096", tasks)
    assert result["measured"] == 1
    assert result["score"] == 1.0


# ---------------------------------------------------------------------------
# score_exam_set — integration (all arms mocked)
# ---------------------------------------------------------------------------

def test_score_exam_set_smoke(monkeypatch):
    _make_fake_ternary(monkeypatch)
    tasks = [("t1", "f", "k", "task", lambda ans: True)]

    fake_profiles = {c: {0: 0.5, 1: 0.5} for c in M.CELLS}
    monkeypatch.setattr(M, "_build_cell_layer_profiles", lambda adapters: fake_profiles)
    monkeypatch.setattr(M, "_first_token_entropy", lambda url, prompt: 1.0)
    monkeypatch.setattr(M, "decode_one", lambda url, member, prompt: "pass")
    monkeypatch.setattr(M, "_logit_probs_at",
                        lambda url, prompt, n_probs=200: [("pass", 0.9), ("fail", 0.1)])

    result = M.score_exam_set("http://127.0.0.1:8096", "test_exam", tasks)
    assert result["exam"] == "test_exam"
    assert "S_trunk" in result
    assert "emergence_p1" in result
    assert "emergence_p2" in result


# ---------------------------------------------------------------------------
# main --dry-run
# ---------------------------------------------------------------------------

def test_main_dry_run(monkeypatch, tmp_path):
    monkeypatch.setattr(M, "integrity", lambda: (True, {"ok": True}))
    monkeypatch.setattr(M, "fetch_cells", lambda work, tok, download=None: None)
    M.main(["--dry-run", "--out", str(tmp_path / "out"), "--work", str(tmp_path / "work")])


def test_main_dry_run_integrity_fail(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(M, "integrity", lambda: (False, {"reason": "store_rev mismatch"}))
    with pytest.raises(SystemExit):
        M.main(["--dry-run", "--out", str(tmp_path / "out"), "--work", str(tmp_path / "work")])
