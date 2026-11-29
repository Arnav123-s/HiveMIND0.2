"""Tests for scripts/triage_timeouts.py — R4 timeout triage."""

import json
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import scripts.triage_timeouts as M


# ---------------------------------------------------------------------------
# _has_text_loop
# ---------------------------------------------------------------------------

class TestHasTextLoop:
    def test_triple_repeat(self):
        gram = " ".join(f"w{i}" for i in range(M.LOOP_NGRAM_LEN))
        assert M._has_text_loop("\n".join([gram] * 3)) is True

    def test_no_loop_short(self):
        assert M._has_text_loop("hello world") is False

    def test_two_repeats_not_loop(self):
        gram = " ".join(f"w{i}" for i in range(M.LOOP_NGRAM_LEN))
        assert M._has_text_loop(gram * 2) is False


# ---------------------------------------------------------------------------
# _has_step_loop
# ---------------------------------------------------------------------------

class TestHasStepLoop:
    def test_repeated_lines(self):
        lines = ["doing step 1", "computing result"] * (M.LOOP_REPEAT_MIN + 1)
        assert M._has_step_loop(lines) is True

    def test_varied_lines_no_loop(self):
        lines = [f"unique line {i}" for i in range(20)]
        assert M._has_step_loop(lines) is False


# ---------------------------------------------------------------------------
# _has_progress_signal
# ---------------------------------------------------------------------------

class TestHasProgressSignal:
    def test_step_pattern(self):
        text = "some work\nstep 3 complete\nstill running"
        assert M._has_progress_signal(text) is True

    def test_running_verb(self):
        assert M._has_progress_signal("Running computation on chunk 5") is True

    def test_no_signal(self):
        assert M._has_progress_signal("Done.") is False

    def test_ellipsis_signal(self):
        assert M._has_progress_signal("Computing something...") is True


# ---------------------------------------------------------------------------
# classify_transcript
# ---------------------------------------------------------------------------

class TestClassifyTranscript:
    def test_empty_file(self, tmp_path):
        p = tmp_path / "empty.md"
        p.write_text("")
        result = M.classify_transcript(p)
        assert result["label"] == M.UNREADABLE

    def test_loopy_file(self, tmp_path):
        p = tmp_path / "loop.md"
        gram = " ".join(f"tok{i}" for i in range(M.LOOP_NGRAM_LEN))
        p.write_text("\n".join([gram] * 3))
        result = M.classify_transcript(p)
        assert result["label"] == M.LOOP_FAIL

    def test_slow_coherent(self, tmp_path):
        p = tmp_path / "progress.md"
        p.write_text("starting\nstep 1 done\nstep 2 done\nRunning analysis...\nstill working")
        result = M.classify_transcript(p)
        assert result["label"] == M.SLOW_COHERENT

    def test_json_transcript(self, tmp_path):
        p = tmp_path / "transcript.json"
        messages = [
            {"role": "user", "content": "do something"},
            {"role": "assistant", "content": "Running computation step 1..."},
        ]
        p.write_text(json.dumps(messages))
        result = M.classify_transcript(p)
        assert result["label"] == M.SLOW_COHERENT

    def test_missing_file(self, tmp_path):
        p = tmp_path / "nonexistent.md"
        result = M.classify_transcript(p)
        assert result["label"] == M.UNREADABLE


# ---------------------------------------------------------------------------
# triage_directory
# ---------------------------------------------------------------------------

class TestTriageDirectory:
    def test_missing_dir_emits_blocker(self, tmp_path):
        absent = tmp_path / "no_such_dir"
        results = M.triage_directory(absent)
        assert len(results) == 1
        assert results[0]["blocker"] == "R4_TRANSCRIPTS_NOT_IN_REPO"

    def test_classifies_multiple_files(self, tmp_path):
        (tmp_path / "a.md").write_text("Running step 1...")
        gram = " ".join(f"tok{i}" for i in range(M.LOOP_NGRAM_LEN))
        (tmp_path / "b.md").write_text("\n".join([gram] * 3))
        (tmp_path / "c.md").write_text("")
        results = M.triage_directory(tmp_path)
        labels = {Path(r["path"]).name: r["label"] for r in results}
        assert labels["a.md"] == M.SLOW_COHERENT
        assert labels["b.md"] == M.LOOP_FAIL
        assert labels["c.md"] == M.UNREADABLE

    def test_blocker_for_missing_task_ids(self, tmp_path):
        (tmp_path / "task_a.md").write_text("Running...")
        results = M.triage_directory(tmp_path, task_ids=["task_a", "task_b"])
        blockers = [r for r in results if r.get("blocker")]
        ids = [Path(r["path"]).name for r in blockers]
        assert any("task_b" in i for i in ids)

    def test_no_blocker_when_all_found(self, tmp_path):
        (tmp_path / "task_a.md").write_text("Running step 1...")
        results = M.triage_directory(tmp_path, task_ids=["task_a"])
        assert not any(r.get("blocker") for r in results)


# ---------------------------------------------------------------------------
# CLI --dry-run
# ---------------------------------------------------------------------------

class TestMainDryRun:
    def test_dry_run_returns_three_results(self):
        results = M.main(["--dry-run"])
        assert isinstance(results, list)
        assert len(results) == 3

    def test_dry_run_has_expected_labels(self):
        results = M.main(["--dry-run"])
        labels = {Path(r["path"]).name: r["label"] for r in results}
        assert labels["loopy.md"] == M.LOOP_FAIL
        assert labels["progressing.md"] == M.SLOW_COHERENT
        assert labels["empty.md"] == M.UNREADABLE


# ---------------------------------------------------------------------------
# Label constants
# ---------------------------------------------------------------------------

class TestLabelConstants:
    def test_three_labels_defined(self):
        assert set(M.LABELS) == {"SLOW_COHERENT", "LOOP_FAIL", "UNREADABLE"}
