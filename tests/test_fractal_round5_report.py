"""The audit must publish a miss without turning it into a pass."""
import json

from training.fractal import round5


def test_digest_canonicalizes_mapping_order():
    assert round5.digest({"a": 1, "b": {"c": 3, "d": 4}}) == round5.digest(
        {"b": {"d": 4, "c": 3}, "a": 1}
    )


def test_audit_writes_both_reports_on_reference_miss(monkeypatch, tmp_path):
    measured = round5.measure()
    # The two fresh-process executions are exercised by the report driver.
    # Inject the same result here to exercise its output/exit contract fast.
    monkeypatch.setattr(round5, "fresh_measurement", lambda: (measured, 0.0))
    assert round5.main(["--output-dir", str(tmp_path)]) == 1
    data = json.loads((tmp_path / "fractal_round5.json").read_text())
    assert data["part_a_passed"] is False
    assert data["a1"]["passed"] is False
    assert data["a2"]["passed"] is True
    assert data["reproducibility"]["non_runtime_equal"] is True
    assert data["reproducibility"]["second_run"] == {
        key: data[key] for key in ("a1", "a2", "b")
    }
    # Part B is a finding, not a performance pass line.
    delta = data["b"]["delta_vs_greedy"]["exact_pattern_scales"]
    expected_verdict = ("planner scores below greedy" if delta < 0 else
                        "planner scores above greedy" if delta > 0 else
                        "planner ties greedy")
    assert data["b"]["verdict"] == expected_verdict
    md = (tmp_path / "FRACTAL_ROUND5.md").read_text()
    assert "**Part A: MISS." in md
    assert "1,500 | 1,140 | MISS" in md
    assert "115,122 | 115,122 | PASS" in md
    assert "User-stated greedy | Replayed greedy" in md
    assert md.rsplit("\n## ", 1)[1].startswith("Disclaimer\n")
