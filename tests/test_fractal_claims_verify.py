"""Runner semantics: deterministic measurements and reproducibility failures."""
import json

import pytest

from training.fractal import claims_verify as audit


def test_canonical_hash_and_deep_comparison():
    first = {"outer": {"witnesses": [[0, 1], [1, 0]], "mismatch_count": 2}, "passed": False}
    second = json.loads(audit.canonical_json(first))
    comparison = audit.compare_measurements(first, second)
    assert comparison["measurement_runs"] == 2
    assert comparison["all_measurement_fields_equal"]
    assert comparison["first_sha256"] == comparison["second_sha256"] == audit.digest(first)
    # Even a changed individual counterexample must fail reproducibility.
    second["outer"]["witnesses"][0][0] = 1
    with pytest.raises(RuntimeError, match="measurements differ"):
        audit.compare_measurements(first, second)


def test_requested_base_and_branch_are_pinned():
    assert audit.BASE == "51e865867e298e5abb88cff2ec5a156ebee6df8c"
    assert audit.BASE_BRANCH == "codex/fractal-round9"
    assert audit.BRANCH == "codex/fractal-claims-verify"
    assert audit.FOLLOWUP_BASE == "e6f13b395d060785689d5c625c7cac334c2b8807"


def test_report_renders_real_measurements_and_distinguishes_claim_failures():
    from training.fractal.claims_verify_report import render_report

    measurement = json.loads(audit.canonical_json(audit.measure()))
    reproduction = audit.compare_measurements(measurement, measurement)
    report = render_report({**measurement, "reproducibility": reproduction, "verification": []})
    assert "## 1. Order of P — PASS" in report
    assert "## 2. P squared — PASS" in report
    assert "## 3. Deciding test — FAIL" in report
    assert "14,384 of 19,683" in report
    assert "Fixed-D follow-up — all 16 cosets" in report
    assert "PASS shifted cycles and image β₁; FAIL fiber β₁" in report
    assert "162,464/162,480 fiber-codim mismatches" in report
    assert "10,077,696" in report
    assert "Smallest fiber-codim counterexample" in report
    assert "## 4. Rank bound — PASS" in report
    assert "Addition 1. Convention discriminator" in report
    assert "Addition 2. Substantive defect-rank bound — PASS" in report
    assert "determinant -1" in report
    assert "## 5. Touch count — PASS" in report
    assert "## Reproducibility and test execution" in report
    assert report.rsplit("\n## ", 1)[1].startswith("Disclaimer\n")
    assert audit.digest(measurement) in report
