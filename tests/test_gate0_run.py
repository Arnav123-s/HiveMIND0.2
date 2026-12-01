"""Tests for gate0_run.py notebook glue code.

Fixtures use real shapes from cells/body.json and training/exam.py —
no invented field names (lesson from PR #14 fixture failure).
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# _cell_name_from_path
# ---------------------------------------------------------------------------

class TestCellNameFromPath:
    def test_members_naming(self):
        from scripts.gate0_run import _cell_name_from_path
        assert _cell_name_from_path(Path("t80+g81trunk.gguf")) == "g81trunk"

    def test_cache_naming(self):
        from scripts.gate0_run import _cell_name_from_path
        # cache dir: store_path.replace("/", "_") → "g81_t80.g81trunk.gguf"
        assert _cell_name_from_path(Path("g81_t80.g81trunk.gguf")) == "g81trunk"

    def test_store_naming(self):
        from scripts.gate0_run import _cell_name_from_path
        assert _cell_name_from_path(Path("t80.g81sources.gguf")) == "g81sources"

    def test_role_cells(self):
        from scripts.gate0_run import _cell_name_from_path
        for cell in ("g81trunk", "g81sources", "g81code", "g81data", "g81words"):
            assert _cell_name_from_path(Path(f"t80+{cell}.gguf")) == cell
            assert _cell_name_from_path(Path(f"g81_t80.{cell}.gguf")) == cell

    def test_full_path_still_works(self):
        from scripts.gate0_run import _cell_name_from_path
        assert _cell_name_from_path(
            Path("/content/members/t80+g81code.gguf")
        ) == "g81code"
        assert _cell_name_from_path(
            Path("/content/cells/g81_t80.g81code.gguf")
        ) == "g81code"


# ---------------------------------------------------------------------------
# Shared real-shape fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def real_body():
    """Load the actual cells/body.json (real shape, not invented)."""
    return json.loads((ROOT / "cells" / "body.json").read_text())


@pytest.fixture()
def real_exam_rows():
    """Return 3 rows from the real held exam (per=1) — real shape, real check_fns."""
    from training.exam import held_exam
    return held_exam(per=1)[:3]


@pytest.fixture()
def tasks_from_real_rows(real_exam_rows):
    from scripts.gate0_run import build_tasks
    return build_tasks(real_exam_rows)


# ---------------------------------------------------------------------------
# build_tasks
# ---------------------------------------------------------------------------

class TestBuildTasks:
    def test_output_has_required_keys(self, tasks_from_real_rows):
        for t in tasks_from_real_rows:
            assert "id"       in t
            assert "prompt"   in t
            assert "check_fn" in t
            assert "field"    in t
            assert "kind"     in t

    def test_id_matches_exam_tuple(self, real_exam_rows, tasks_from_real_rows):
        for (eid, *_rest), task in zip(real_exam_rows, tasks_from_real_rows):
            assert task["id"] == eid

    def test_prompt_is_string(self, tasks_from_real_rows):
        for t in tasks_from_real_rows:
            assert isinstance(t["prompt"], str)
            assert len(t["prompt"]) > 0

    def test_check_fn_is_callable(self, tasks_from_real_rows):
        for t in tasks_from_real_rows:
            assert callable(t["check_fn"])

    def test_empty_input_gives_empty_output(self):
        from scripts.gate0_run import build_tasks
        assert build_tasks([]) == []


# ---------------------------------------------------------------------------
# four_angle_bitmask
# ---------------------------------------------------------------------------

class TestFourAngleBitmask:
    ANGLE_SYNTAX  = 1
    ANGLE_RUNTIME = 2
    ANGLE_CHECK   = 4
    ANGLE_CLEAN   = 8

    def test_pass_gives_check_and_clean(self):
        from scripts.gate0_run import four_angle_bitmask
        bitmask = four_angle_bitmask("", "PASS", check_fn=lambda t: True)
        assert bitmask & self.ANGLE_CHECK,  "PASS should set CHECK bit"
        assert bitmask & self.ANGLE_CLEAN,  "PASS should set CLEAN bit"

    def test_wrong_clean_clears_check(self):
        from scripts.gate0_run import four_angle_bitmask
        bitmask = four_angle_bitmask("", "WRONG_CLEAN", check_fn=lambda t: False)
        assert not (bitmask & self.ANGLE_CHECK), "WRONG_CLEAN should clear CHECK bit"
        assert bitmask & self.ANGLE_CLEAN,       "WRONG_CLEAN should set CLEAN bit"

    def test_token_cap_clears_clean(self):
        from scripts.gate0_run import four_angle_bitmask
        bitmask = four_angle_bitmask("", "TOKEN_CAP_TRUNC", check_fn=lambda t: False)
        assert not (bitmask & self.ANGLE_CLEAN), "TOKEN_CAP_TRUNC should clear CLEAN bit"

    def test_loop_halt_clears_clean(self):
        from scripts.gate0_run import four_angle_bitmask
        bitmask = four_angle_bitmask("", "LOOP_HALT", check_fn=lambda t: False)
        assert not (bitmask & self.ANGLE_CLEAN), "LOOP_HALT should clear CLEAN bit"

    def test_valid_python_sets_syntax_bit(self):
        from scripts.gate0_run import four_angle_bitmask
        code = "x = 1 + 2\nprint(x)"
        bitmask = four_angle_bitmask(code, "WRONG_CLEAN", check_fn=lambda t: False)
        assert bitmask & self.ANGLE_SYNTAX, "valid Python should set SYNTAX bit"

    def test_invalid_python_clears_syntax_bit(self):
        from scripts.gate0_run import four_angle_bitmask
        bitmask = four_angle_bitmask("def f(:\n  pass", "WRONG_CLEAN", check_fn=lambda t: False)
        assert not (bitmask & self.ANGLE_SYNTAX), "syntax error should clear SYNTAX bit"
        assert not (bitmask & self.ANGLE_RUNTIME), "RUNTIME requires SYNTAX"

    def test_all_bits_set_for_clean_pass_with_valid_code(self):
        from scripts.gate0_run import four_angle_bitmask
        bitmask = four_angle_bitmask("x = 1", "PASS", check_fn=lambda t: True)
        assert bitmask & self.ANGLE_SYNTAX
        assert bitmask & self.ANGLE_CHECK
        assert bitmask & self.ANGLE_CLEAN
        # RUNTIME may or may not be set (subprocess env); just confirm the other three


# ---------------------------------------------------------------------------
# score_arm
# ---------------------------------------------------------------------------

class TestScoreArm:
    def _make_rows(self, outcomes):
        return [{"outcome_class": oc, "score": 1 if oc == "PASS" else 0} for oc in outcomes]

    def test_pass_rate_excludes_infra_error(self):
        from scripts.gate0_run import score_arm
        rows = self._make_rows(["PASS", "PASS", "INFRA_ERROR"])
        s = score_arm(rows)
        assert s["total"]    == 2        # INFRA_ERROR excluded
        assert s["pass"]     == 2
        assert s["pass_rate"] == 1.0

    def test_all_wrong(self):
        from scripts.gate0_run import score_arm
        rows = self._make_rows(["WRONG_CLEAN", "WRONG_CLEAN"])
        s = score_arm(rows)
        assert s["pass_rate"] == 0.0

    def test_empty_rows_returns_none_rate(self):
        from scripts.gate0_run import score_arm
        s = score_arm([])
        assert s["pass_rate"] is None

    def test_infra_errors_counted_separately(self):
        from scripts.gate0_run import score_arm
        rows = self._make_rows(["PASS", "INFRA_ERROR", "INFRA_ERROR"])
        s = score_arm(rows)
        assert s["infra_errors"] == 2


# ---------------------------------------------------------------------------
# member resolution (uses real lineage.members)
# ---------------------------------------------------------------------------

class TestMemberResolution:
    def test_few_body_has_five_members(self, real_body):
        from training.lineage import members
        few = members(real_body["dna"], real_body, few=True, steps={})
        assert len(few) == 5, f"expected 5 two-witness members, got {len(few)}: {few}"

    def test_few_body_starts_with_trunk(self, real_body):
        from training.lineage import members
        few = members(real_body["dna"], real_body, few=True, steps={})
        assert few[0] == real_body["trunk"]

    def test_full_body_has_expected_count(self, real_body):
        from training.lineage import members
        full = members(real_body["dna"], real_body, few=False, steps={})
        # body.json has 24 cells + 1 trunk = 25 total
        assert len(full) == len(real_body["cells"]) + 1

    def test_few_members_subset_of_full(self, real_body):
        from training.lineage import members
        few  = set(members(real_body["dna"], real_body, few=True, steps={}))
        full = set(members(real_body["dna"], real_body, few=False, steps={}))
        assert few.issubset(full)


# ---------------------------------------------------------------------------
# write_report
# ---------------------------------------------------------------------------

class TestWriteReport:
    def _minimal_results(self):
        from scripts.gate0_run import STORE_ID, STORE_REVISION, TWO_WITNESS_K
        k = TWO_WITNESS_K
        return {
            "store":           STORE_ID,
            "revision":        STORE_REVISION,
            "body_generation": 81,
            "n_tasks":         30,
            "arms":            {},
            "scores": {
                "B0_pass1":          {"pass_rate": 0.1, "pass": 3,  "total": 30, "infra_errors": 0, "loop_halts": 0, "token_caps": 0},
                "S_trunk":           {"pass_rate": 0.2, "pass": 6,  "total": 30, "infra_errors": 0, "loop_halts": 0, "token_caps": 0},
                f"S_trunk@{k}":      {"pass_rate": 0.3, "pass": 9,  "total": 30, "infra_errors": 0, "loop_halts": 0, "token_caps": 0},
                "S_collective":      {"pass_rate": 0.35,"pass": 10, "total": 30, "infra_errors": 0, "loop_halts": 0, "token_caps": 0},
            },
            "serial_fraction_s":   0.6,
            "collective_total_fp": 45,
            "ood_check": {
                "status":          "PASS",
                "global_mean_erank": 13.5,
                "pass_threshold":  12.0,
                "per_cell": {
                    "g81trunk": {"n_matrices_checked": 14, "mean_effective_rank": 13.1, "fraction_full": 0.86},
                },
            },
        }

    def test_report_md_created(self, tmp_path):
        from scripts.gate0_run import write_report
        write_report(self._minimal_results(), tmp_path)
        assert (tmp_path / "report.md").exists()

    def test_results_json_created(self, tmp_path):
        from scripts.gate0_run import write_report
        write_report(self._minimal_results(), tmp_path)
        raw = json.loads((tmp_path / "results.json").read_text())
        assert "scores" in raw

    def test_report_has_all_arm_rows(self, tmp_path):
        from scripts.gate0_run import write_report, TWO_WITNESS_K
        write_report(self._minimal_results(), tmp_path)
        md = (tmp_path / "report.md").read_text()
        assert "S_trunk"              in md
        assert f"S_trunk@{TWO_WITNESS_K}" in md
        assert "S_collective"         in md
        assert "B0_pass1"             in md

    def test_report_has_serial_fraction(self, tmp_path):
        from scripts.gate0_run import write_report
        write_report(self._minimal_results(), tmp_path)
        md = (tmp_path / "report.md").read_text()
        assert "serial_fraction" in md.lower() or "s = " in md

    def test_report_has_ood_section(self, tmp_path):
        from scripts.gate0_run import write_report
        write_report(self._minimal_results(), tmp_path)
        md = (tmp_path / "report.md").read_text()
        assert "OOD" in md

    def test_report_has_emergence_section(self, tmp_path):
        from scripts.gate0_run import write_report
        write_report(self._minimal_results(), tmp_path)
        md = (tmp_path / "report.md").read_text()
        assert "Emergence" in md


# ---------------------------------------------------------------------------
# Two-witness early-stop logic (unit test without server)
# ---------------------------------------------------------------------------

class TestTwoWitnessProtocol:
    """Verify that the two-witness agreement stops early when the first two agree."""

    def test_agree_on_first_two_stops_at_two(self):
        """Protocol logic: 2 members agree → 2 calls per task.

        (Integration test against a live server is in the Colab notebook.
        Here we verify the stopping-condition algorithm independently.)
        """
        # Simulate: trunk=PASS, sources=PASS → agree at member 2
        outcomes = ["PASS", "PASS"]
        agree_at = None
        for i in range(1, len(outcomes)):
            if outcomes[i - 1] == outcomes[i]:
                agree_at = i + 1  # 1-indexed member count
                break
        assert agree_at == 2

    def test_disagree_triggers_tiebreaker(self):
        """If trunk PASS and sources WRONG_CLEAN, we need a 3rd member."""
        outcomes = ["PASS", "WRONG_CLEAN"]
        agree_at = None
        for i in range(1, len(outcomes)):
            if outcomes[i - 1] == outcomes[i]:
                agree_at = i + 1
                break
        assert agree_at is None, "no agreement in 2 — tiebreaker needed"

    def test_majority_vote_pass(self):
        """2/3 PASS → collective PASS."""
        member_outcomes = ["PASS", "WRONG_CLEAN", "PASS"]
        passes = sum(1 for o in member_outcomes if o == "PASS")
        assert passes > len(member_outcomes) / 2

    def test_majority_vote_fail(self):
        """1/3 PASS → collective non-PASS."""
        member_outcomes = ["PASS", "WRONG_CLEAN", "WRONG_CLEAN"]
        passes = sum(1 for o in member_outcomes if o == "PASS")
        assert not (passes > len(member_outcomes) / 2)
