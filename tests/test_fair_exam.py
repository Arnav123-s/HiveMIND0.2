"""Tests for scripts/fair_exam.py — fair-exam contract."""

import importlib
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import scripts.fair_exam as M


# ---------------------------------------------------------------------------
# detect_loop
# ---------------------------------------------------------------------------

class TestDetectLoop:
    def test_no_loop_short_text(self):
        assert M.detect_loop("hello world foo bar") is False

    def test_exact_triple_repeat(self):
        gram = "a b c d e f g h i j k l m n o p q r s t u v w x y z aa bb cc dd ee ff"
        toks = gram.split()[:32]
        text = " ".join(toks * 3)
        assert M.detect_loop(text) is True

    def test_two_repeats_not_enough(self):
        toks = ["tok"] * 32
        text = " ".join(toks * 2)
        assert M.detect_loop(text) is False

    def test_broken_repeat_not_loop(self):
        toks = list(range(32))
        # two repeats then different tokens
        text = " ".join(str(t) for t in toks * 2 + [999, 998, 997])
        assert M.detect_loop(text) is False

    def test_empty_text(self):
        assert M.detect_loop("") is False

    def test_single_word_triple(self):
        # single-word n-gram of length 1 — only relevant when ngram_len=1
        assert M.detect_loop("x x x", ngram_len=1, min_repeats=3) is True

    def test_triple_repeat_across_whitespace_variations(self):
        unit = "foo bar " * 32
        text = unit * 3
        assert M.detect_loop(text) is True


# ---------------------------------------------------------------------------
# classify_outcome
# ---------------------------------------------------------------------------

class TestClassifyOutcome:
    def _check_yes(self, text, answer=None):
        return "yes" in text.lower()

    def test_pass(self):
        oc, score = M.classify_outcome("Yes of course", capped=False, check_fn=self._check_yes, task_answer=None)
        assert oc == M.PASS and score == 1

    def test_wrong_clean(self):
        oc, score = M.classify_outcome("No", capped=False, check_fn=self._check_yes, task_answer=None)
        assert oc == M.WRONG_CLEAN and score == 0

    def test_token_cap(self):
        oc, score = M.classify_outcome("No", capped=True, check_fn=self._check_yes, task_answer=None)
        assert oc == M.TOKEN_CAP_TRUNC and score == 0

    def test_empty_capped(self):
        oc, score = M.classify_outcome("", capped=True, check_fn=self._check_yes, task_answer=None)
        assert oc == M.TOKEN_CAP_TRUNC and score == 0

    def test_loop_halt_beats_capped(self):
        # loop in text, also capped → LOOP_HALT takes priority over TOKEN_CAP_TRUNC
        unit = " ".join(f"w{i}" for i in range(32))
        text = " ".join([unit] * 3)
        oc, score = M.classify_outcome(text, capped=True, check_fn=self._check_yes, task_answer=None)
        assert oc == M.LOOP_HALT and score == 0

    def test_check_exception_gives_wrong_clean(self):
        def bad_check(text, answer=None):
            raise ValueError("boom")
        oc, score = M.classify_outcome("some output", capped=False, check_fn=bad_check, task_answer=None)
        assert oc == M.WRONG_CLEAN and score == 0

    def test_pass_with_answer_arg(self):
        def check(text, answer):
            return answer in text
        oc, score = M.classify_outcome("the answer is 42", capped=False, check_fn=check, task_answer="42")
        assert oc == M.PASS and score == 1


# ---------------------------------------------------------------------------
# _watchdog_seconds
# ---------------------------------------------------------------------------

class TestWatchdogSeconds:
    def test_minimum_enforced(self):
        ws = M._watchdog_seconds(1, 3.0, 100.0)
        assert ws >= M.MIN_WATCHDOG_S

    def test_scales_with_tokens(self):
        ws_small = M._watchdog_seconds(100, 3.0, 10.0)
        ws_large = M._watchdog_seconds(1000, 3.0, 10.0)
        assert ws_large > ws_small

    def test_factor_applied(self):
        expected = 1024 / 10.0
        ws = M._watchdog_seconds(1024, 3.0, 10.0)
        assert abs(ws - expected * 3.0) < 1.0


# ---------------------------------------------------------------------------
# eval_row — INFRA_ERROR retry semantics
# ---------------------------------------------------------------------------

class TestEvalRowInfraError:
    def _make_tasks(self):
        return [{"id": "t0", "prompt": "say yes", "check_fn": lambda t, _=None: "yes" in t.lower(), "answer": None}]

    def test_infra_error_on_all_failures(self):
        with patch("scripts.fair_exam._decode", side_effect=OSError("connection refused")):
            row = M.eval_row("http://x", "t0", "arm", [{"role": "user", "content": "hi"}],
                             lambda t, _=None: True, max_retries=1)
        assert row["outcome_class"] == M.INFRA_ERROR
        assert row["score"] == 0

    def test_success_after_one_retry(self):
        call_count = {"n": 0}

        def flaky_decode(url, messages, **kw):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise OSError("transient")
            return {"text": "yes", "tokens_generated": 5, "tok_per_s": 10.0, "capped": False, "error": None}

        with patch("scripts.fair_exam._decode", side_effect=flaky_decode):
            row = M.eval_row("http://x", "t0", "arm", [{"role": "user", "content": "hi"}],
                             lambda t, _=None: "yes" in t.lower(), max_retries=2)
        assert row["outcome_class"] == M.PASS
        assert call_count["n"] == 2


# ---------------------------------------------------------------------------
# arm_trunk_k — oracle semantics
# ---------------------------------------------------------------------------

class TestArmTrunkK:
    def _make_tasks(self, n=2):
        return [
            {"id": f"t{i}", "prompt": "say yes", "check_fn": lambda t, _=None: "yes" in t.lower(), "answer": None}
            for i in range(n)
        ]

    def test_oracle_stops_at_first_pass(self):
        call_count = {"n": 0}
        outcomes = [FAIL := {"text": "no", "tokens_generated": 3, "tok_per_s": 5.0, "capped": False},
                    SUCC := {"text": "yes", "tokens_generated": 3, "tok_per_s": 5.0, "capped": False}]

        def mock_decode(url, msgs, **kw):
            result = outcomes[min(call_count["n"], 1)]
            call_count["n"] += 1
            return result

        with patch("scripts.fair_exam._decode", side_effect=mock_decode):
            rows = M.arm_trunk_k("http://x", self._make_tasks(1), k=5)

        assert rows[0]["outcome_class"] == M.PASS
        assert call_count["n"] == 2  # first call fails, second passes, oracle stops

    def test_arm_name_includes_k(self):
        def mock_decode(url, msgs, **kw):
            return {"text": "no", "tokens_generated": 3, "tok_per_s": 5.0, "capped": False}

        with patch("scripts.fair_exam._decode", side_effect=mock_decode):
            rows = M.arm_trunk_k("http://x", self._make_tasks(1), k=3)

        assert rows[0]["arm"] == "S_trunk@3"

    def test_total_tokens_summed_across_samples(self):
        def mock_decode(url, msgs, **kw):
            return {"text": "no", "tokens_generated": 10, "tok_per_s": 5.0, "capped": False}

        with patch("scripts.fair_exam._decode", side_effect=mock_decode):
            rows = M.arm_trunk_k("http://x", self._make_tasks(1), k=3)

        # all 3 samples tried (none pass), total tokens = 3 × 10
        assert rows[0]["tokens_generated"] == 30


# ---------------------------------------------------------------------------
# summarise
# ---------------------------------------------------------------------------

class TestSummarise:
    def _rows(self):
        return [
            {"task_id": "t0", "arm": "A", "outcome_class": M.PASS, "tokens_generated": 5, "tok_per_s": 10.0, "score": 1},
            {"task_id": "t1", "arm": "A", "outcome_class": M.WRONG_CLEAN, "tokens_generated": 5, "tok_per_s": 10.0, "score": 0},
            {"task_id": "t2", "arm": "A", "outcome_class": M.INFRA_ERROR, "tokens_generated": 0, "tok_per_s": 0.0, "score": 0},
            {"task_id": "t3", "arm": "A", "outcome_class": M.LOOP_HALT, "tokens_generated": 50, "tok_per_s": 8.0, "score": 0},
            {"task_id": "t0", "arm": "B", "outcome_class": M.TOKEN_CAP_TRUNC, "tokens_generated": 1024, "tok_per_s": 11.0, "score": 0},
        ]

    def test_infra_error_excluded_from_denominator(self):
        s = M.summarise(self._rows())
        assert s["A"]["total"] == 3   # 4 rows, 1 INFRA_ERROR excluded
        assert s["A"]["infra_errors"] == 1

    def test_pass_rate_calculation(self):
        s = M.summarise(self._rows())
        assert abs(s["A"]["pass_rate"] - 1 / 3) < 1e-4

    def test_loop_halt_counted(self):
        s = M.summarise(self._rows())
        assert s["A"]["loop_halts"] == 1

    def test_token_cap_counted(self):
        s = M.summarise(self._rows())
        assert s["B"]["token_caps"] == 1


# ---------------------------------------------------------------------------
# emergence
# ---------------------------------------------------------------------------

class TestEmergence:
    def test_positive_emergence(self):
        rows = [
            {"arm": "S_collective", "outcome_class": M.PASS, "score": 1, "tokens_generated": 5, "tok_per_s": 10},
            {"arm": "S_collective", "outcome_class": M.PASS, "score": 1, "tokens_generated": 5, "tok_per_s": 10},
            {"arm": "S_union",      "outcome_class": M.PASS, "score": 1, "tokens_generated": 5, "tok_per_s": 10},
            {"arm": "S_union",      "outcome_class": M.WRONG_CLEAN, "score": 0, "tokens_generated": 5, "tok_per_s": 10},
        ]
        e = M.emergence(rows)
        assert e == pytest.approx(0.5, abs=1e-3)

    def test_missing_arm_returns_none(self):
        rows = [{"arm": "S_collective", "outcome_class": M.PASS, "score": 1, "tokens_generated": 5, "tok_per_s": 10}]
        assert M.emergence(rows) is None


# ---------------------------------------------------------------------------
# CLI --dry-run
# ---------------------------------------------------------------------------

class TestMainDryRun:
    def test_dry_run_returns_output(self):
        result = M.main(["--dry-run", "--n", "4"])
        assert "rows" in result
        assert "summary" in result
        assert len(result["rows"]) == 4

    def test_dry_run_all_pass(self):
        result = M.main(["--dry-run"])
        for row in result["rows"]:
            assert row["outcome_class"] == M.PASS


# ---------------------------------------------------------------------------
# Outcome class completeness
# ---------------------------------------------------------------------------

class TestOutcomeConstants:
    def test_all_five_classes_defined(self):
        assert set(M.OUTCOME_CLASSES) == {"PASS", "WRONG_CLEAN", "LOOP_HALT", "TOKEN_CAP_TRUNC", "INFRA_ERROR"}

    def test_constants_are_strings(self):
        for c in M.OUTCOME_CLASSES:
            assert isinstance(c, str)
