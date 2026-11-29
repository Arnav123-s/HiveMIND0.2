"""Tests for scripts/jsd_clone_check.py."""
import importlib
import json
import math
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import scripts.jsd_clone_check as M


# --- jsd_bits -------------------------------------------------------------------------------------------------

def test_jsd_bits_identical():
    p = {"a": 0.6, "b": 0.3, "c": 0.1}
    assert M.jsd_bits(p, p) == pytest.approx(0.0, abs=1e-9)


def test_jsd_bits_disjoint():
    # Maximally different distributions (disjoint support) → JSD = 1 bit
    pa = {"a": 1.0}
    pb = {"b": 1.0}
    assert M.jsd_bits(pa, pb) == pytest.approx(1.0, abs=1e-9)


def test_jsd_bits_symmetry():
    pa = {"a": 0.7, "b": 0.3}
    pb = {"a": 0.2, "b": 0.5, "c": 0.3}
    assert M.jsd_bits(pa, pb) == pytest.approx(M.jsd_bits(pb, pa), abs=1e-9)


def test_jsd_bits_non_negative():
    pa = {"x": 0.5, "y": 0.3}
    pb = {"x": 0.4, "y": 0.4, "z": 0.1}
    assert M.jsd_bits(pa, pb) >= 0.0


def test_jsd_bits_bounded_by_one():
    pa = {"a": 0.9, "b": 0.1}
    pb = {"c": 0.8, "d": 0.2}
    assert M.jsd_bits(pa, pb) <= 1.0 + 1e-9


def test_jsd_bits_empty_inputs():
    assert M.jsd_bits({}, {}) == 0.0
    assert M.jsd_bits({"a": 1.0}, {}) == 0.0


def test_jsd_bits_residual_handled():
    # top-K covers only 60% of mass; residual mass should be counted
    pa = {"a": 0.5, "b": 0.1}   # mass=0.6, residual=0.4
    pb = {"a": 0.5, "b": 0.1}   # identical visible mass → JSD from residual only
    # Both residuals are 0.4, so their mixture is 0.4 → KL = 0 → JSD = 0
    assert M.jsd_bits(pa, pb) == pytest.approx(0.0, abs=1e-9)


def test_jsd_bits_residual_asymmetric():
    # pa covers 100% (no residual), pb covers only 50% (big residual)
    pa = {"a": 0.5, "b": 0.5}
    pb = {"a": 0.5}   # residual = 0.5
    # They agree on "a" (0.5 each) and differ on the remaining 0.5 mass distribution
    result = M.jsd_bits(pa, pb)
    assert result > 0.0
    assert result <= 1.0


# --- compute_pair_stats ---------------------------------------------------------------------------------------

def _make_dists(probs_per_prompt):
    """Helper: list of lists of dicts."""
    return [[{tok: p for tok, p in pos} for pos in prompt] for prompt in probs_per_prompt]


def test_compute_pair_stats_identical():
    dists = _make_dists([[[ ("a", 0.9), ("b", 0.1) ], [("x", 0.8), ("y", 0.2)]]])
    stats = M.compute_pair_stats(dists, dists)
    assert stats["median_jsd_bits"] == pytest.approx(0.0, abs=1e-9)
    assert stats["argmax_disagree_rate"] == pytest.approx(0.0, abs=1e-9)
    assert stats["n_positions"] == 2


def test_compute_pair_stats_disjoint():
    da = _make_dists([[[ ("a", 1.0) ], [("b", 1.0)]]])
    db = _make_dists([[[ ("c", 1.0) ], [("d", 1.0)]]])
    stats = M.compute_pair_stats(da, db)
    assert stats["median_jsd_bits"] == pytest.approx(1.0, abs=1e-9)
    assert stats["argmax_disagree_rate"] == pytest.approx(1.0, abs=1e-9)


def test_compute_pair_stats_empty():
    stats = M.compute_pair_stats([], [])
    assert stats["n_positions"] == 0
    assert stats["median_jsd_bits"] == 0.0


def test_compute_pair_stats_multiple_prompts():
    # Two prompts, two positions each; first prompt identical, second disjoint
    dists_a = [
        [{"a": 1.0}, {"b": 1.0}],   # prompt 1
        [{"c": 1.0}, {"d": 1.0}],   # prompt 2
    ]
    dists_b = [
        [{"a": 1.0}, {"b": 1.0}],   # identical to a
        [{"x": 1.0}, {"y": 1.0}],   # disjoint from a
    ]
    stats = M.compute_pair_stats(dists_a, dists_b)
    assert stats["n_positions"] == 4
    # 2 positions with JSD=0, 2 with JSD=1 → sorted [0, 0, 1, 1]; upper-middle (index n//2=2) = 1.0
    assert stats["median_jsd_bits"] == pytest.approx(1.0, abs=1e-9)
    assert stats["argmax_disagree_rate"] == pytest.approx(0.5, abs=1e-9)


# --- _verdict -------------------------------------------------------------------------------------------------

def test_verdict_clones():
    pairs = {k: {"median_jsd_bits": 0.001, "p90_jsd_bits": 0.01, "argmax_disagree_rate": 0.0, "n_positions": 100}
             for k in M.PAIR_ORDER}
    headline, verdict = M._verdict(pairs)
    assert verdict == "CLONES"
    assert headline < M.CLONE_THRESHOLD


def test_verdict_differentiated():
    pairs = {k: {"median_jsd_bits": 0.1, "p90_jsd_bits": 0.3, "argmax_disagree_rate": 0.3, "n_positions": 100}
             for k in M.PAIR_ORDER}
    _, verdict = M._verdict(pairs)
    assert verdict == "DIFFERENTIATED"


def test_verdict_one_pair_above_threshold():
    pairs = {k: {"median_jsd_bits": 0.001, "p90_jsd_bits": 0.01, "argmax_disagree_rate": 0.0, "n_positions": 100}
             for k in M.PAIR_ORDER}
    # One pair just above threshold
    pairs[M.PAIR_ORDER[0]]["median_jsd_bits"] = M.CLONE_THRESHOLD + 0.001
    _, verdict = M._verdict(pairs)
    assert verdict == "DIFFERENTIATED"


# --- integrity -------------------------------------------------------------------------------------------------

def test_integrity_ok(monkeypatch):
    """integrity() returns (True, facts) when all checks pass."""
    held_kinds = {"h_edit", "h_prog_queue", "h_prog_wrap", "h_quotes", "h_sim",
                  "h_tab_dates", "h_tab_topn", "h_two", "h_txt_ini", "h_txt_redact"}

    fake_task = MagicMock()
    fake_task.__getitem__ = lambda self, i: (
        "x_h_edit_0", "h_edit", "desc", "order text", MagicMock(maker="h_edit")
    )[i]
    fake_maker = MagicMock()
    fake_maker.maker = "h_edit"
    tasks = [(f"x_{k}_{i}", "d", "desc", "order", MagicMock(maker=k))
             for k in held_kinds for i in range(M.PROMPTS_PER_KIND)]

    fake_body = {
        "generation": "g81",
        "cells": {c: {} for c in M.CELLS},
    }
    fake_g82 = {
        "store": {
            "repo": M.STORE_REPO,
            "verification": {"final": {"revision": M.STORE_REV}},
        }
    }

    with (
        patch.object(Path, "read_text", side_effect=lambda **kw: (
            json.dumps(fake_body) if "body.json" in str(Path.read_text.__self__) else json.dumps(fake_g82)
        )),
    ):
        pass  # patching via monkeypatch instead

    # monkeypatch the file reads and exam imports
    fake_exam = types.ModuleType("training.exam")
    fake_exam.held_exam = lambda per=1: tasks
    fake_kinds = types.ModuleType("training.kinds")
    fake_kinds.HELD_OUT = held_kinds

    monkeypatch.setitem(sys.modules, "training.exam", fake_exam)
    monkeypatch.setitem(sys.modules, "training.kinds", fake_kinds)
    monkeypatch.setitem(sys.modules, "cells", types.ModuleType("cells"))

    body_path = ROOT / "cells" / "body.json"
    g82_path = ROOT / "manifests" / "g82.json"

    orig_read_text = Path.read_text

    def fake_read_text(self, **kw):
        if str(self) == str(body_path):
            return json.dumps(fake_body)
        if str(self) == str(g82_path):
            return json.dumps(fake_g82)
        return orig_read_text(self, **kw)

    monkeypatch.setattr(Path, "read_text", fake_read_text)

    ok, facts = M.integrity()
    assert ok
    assert facts["prompts"] == len(held_kinds) * M.PROMPTS_PER_KIND
    assert not facts["makers_not_held_out"]
    assert facts["store_rev_matches"]


# --- sha256 ---------------------------------------------------------------------------------------------------

def test_sha256(tmp_path):
    f = tmp_path / "test.bin"
    f.write_bytes(b"hello world")
    h = M.sha256(f)
    import hashlib
    expected = hashlib.sha256(b"hello world").hexdigest()
    assert h == expected


# --- fetch_cells fail-closed -----------------------------------------------------------------------------------

def test_fetch_cells_sha_mismatch_raises(tmp_path, monkeypatch):
    """fetch_cells raises SystemExit when downloaded file has wrong SHA."""
    fake_download = MagicMock(return_value=str(tmp_path / "bad.gguf"))
    (tmp_path / "bad.gguf").write_bytes(b"wrong content")

    # Fake adapter directory
    adapters_dir = tmp_path / "adapters"
    adapters_dir.mkdir()

    fake_ternary = types.ModuleType("team.ternary")
    fake_ternary.ADAPTERS = adapters_dir
    fake_hf_store = types.ModuleType("training.hf_store")
    fake_hf_store.path_in_store = lambda name: f"g81/{name}"

    monkeypatch.setitem(sys.modules, "team.ternary", fake_ternary)
    monkeypatch.setitem(sys.modules, "training.hf_store", fake_hf_store)

    with pytest.raises(SystemExit, match="SHA mismatch"):
        M.fetch_cells(tmp_path, tok=None, download=fake_download)


def test_fetch_cells_uses_cache_when_sha_matches(tmp_path, monkeypatch):
    """fetch_cells skips download for a cell whose adapter file is already present with correct SHA."""
    adapters_dir = tmp_path / "adapters"
    adapters_dir.mkdir()

    cell_a = M.CELLS[0]  # first cell: will be "cached"
    cell_b = M.CELLS[1]  # second cell: file absent → download → SHA mismatch → SystemExit
    sha_a = M.CELL_SHAS[cell_a]

    dest_a = adapters_dir / f"t80+{cell_a}.gguf"
    dest_a.write_bytes(b"fake_content")  # file exists; sha256 will be patched to match

    # Patch team.ternary at both sys.modules and parent-module attribute level
    import team as team_pkg
    fake_ternary = types.ModuleType("team.ternary")
    fake_ternary.ADAPTERS = adapters_dir
    monkeypatch.setitem(sys.modules, "team.ternary", fake_ternary)
    monkeypatch.setattr(team_pkg, "ternary", fake_ternary, raising=False)

    # Patch training.hf_store at both levels
    import training as training_pkg
    fake_hf_store = types.ModuleType("training.hf_store")
    fake_hf_store.path_in_store = lambda name: f"g81/{name}"
    monkeypatch.setitem(sys.modules, "training.hf_store", fake_hf_store)
    monkeypatch.setattr(training_pkg, "hf_store", fake_hf_store, raising=False)

    download_calls = []

    def fake_download(**kwargs):
        download_calls.append(kwargs["filename"])
        out = tmp_path / "downloaded.gguf"
        out.write_bytes(b"wrong_bytes")
        return str(out)

    # sha256 returns the correct digest only for dest_a (the cached cell)
    monkeypatch.setattr(M, "sha256", lambda p: sha_a if str(p) == str(dest_a) else "wrong")

    # second cell's download produces a SHA mismatch → SystemExit
    with pytest.raises(SystemExit, match="SHA mismatch"):
        M.fetch_cells(tmp_path, tok=None, download=fake_download)

    # cell_a should NOT appear in download_calls (it was served from cache)
    cell_a_store_name = f"t80.{cell_a}.gguf"
    assert all(cell_a_store_name not in d for d in download_calls), (
        f"cell_a was re-downloaded despite cache hit; download_calls={download_calls}"
    )


# --- _completion_probs ----------------------------------------------------------------------------------------

def test_completion_probs_parsing(monkeypatch):
    """_completion_probs parses completion_probabilities correctly."""
    mock_response = {
        "completion_probabilities": [
            # position 0 (BOS) - will be skipped
            {"content": "<s>", "probs": [{"tok_str": "<s>", "prob": 1.0}]},
            # position 1 - meaningful
            {"content": "Hello", "probs": [
                {"tok_str": "Hello", "prob": 0.7},
                {"tok_str": "Hi", "prob": 0.2},
                {"tok_str": "Hey", "prob": 0.1},
            ]},
            # position 2 - meaningful
            {"content": "world", "probs": [
                {"tok_str": "world", "prob": 0.8},
                {"tok_str": "there", "prob": 0.2},
            ]},
            # last position (generated token) - will be skipped
            {"content": " ", "probs": [{"tok_str": " ", "prob": 0.9}]},
        ]
    }

    def fake_post(url, body, timeout=120):
        return mock_response

    monkeypatch.setattr(M, "_post_json", fake_post)
    result = M._completion_probs("http://localhost:8096", "Hello world", n_probs=3)

    # Should have 2 meaningful positions (positions 1 and 2; BOS and generated token excluded)
    assert len(result) == 2
    assert result[0] == {"Hello": 0.7, "Hi": 0.2, "Hey": 0.1}
    assert result[1] == {"world": 0.8, "there": 0.2}


def test_completion_probs_raises_on_empty(monkeypatch):
    """_completion_probs raises ValueError when server returns empty list."""
    monkeypatch.setattr(M, "_post_json", lambda *a, **kw: {"completion_probabilities": []})
    with pytest.raises(ValueError, match="empty completion_probabilities"):
        M._completion_probs("http://localhost:8096", "test", n_probs=16)


# --- report ---------------------------------------------------------------------------------------------------

def test_report_writes_files(tmp_path):
    """report() writes results.json and report.md."""
    pairs = {k: {"median_jsd_bits": 0.05, "p90_jsd_bits": 0.12,
                 "argmax_disagree_rate": 0.15, "n_positions": 500}
             for k in M.PAIR_ORDER}
    res = {
        "pairs": pairs,
        "per_cell_prompt_counts": {c: 1000 for c in M.CELLS},
        "cells_fetched": {c: {"source": "downloaded", "sha256_ok": True} for c in M.CELLS},
    }
    prompts = [(f"x_h_edit_{i}", f"prompt {i}") for i in range(20)]
    M.report(res, tmp_path, prompts)

    assert (tmp_path / "results.json").exists()
    assert (tmp_path / "report.md").exists()

    data = json.loads((tmp_path / "results.json").read_text())
    assert data["verdict"] == "DIFFERENTIATED"
    assert "pairs" in data
    assert len(data["prompts"]) == 20

    md = (tmp_path / "report.md").read_text()
    assert "# JSD Clone-Check" in md
    assert "DIFFERENTIATED" in md
    for k in M.CELLS:
        assert k.replace("g81", "") in md


def test_report_clones_verdict(tmp_path):
    pairs = {k: {"median_jsd_bits": 0.001, "p90_jsd_bits": 0.005,
                 "argmax_disagree_rate": 0.001, "n_positions": 100}
             for k in M.PAIR_ORDER}
    res = {"pairs": pairs, "per_cell_prompt_counts": {}, "cells_fetched": {}}
    M.report(res, tmp_path, [])
    data = json.loads((tmp_path / "results.json").read_text())
    assert data["verdict"] == "CLONES"
