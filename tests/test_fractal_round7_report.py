"""The measurement harness must not publish a failed or irreproducible run."""
import json

import pytest

from training.fractal import round7


def test_digest_is_canonical():
    assert round7.digest({"z": [1, 2], "a": 3}) == round7.digest({"a": 3, "z": [1, 2]})
    assert round7.digest({"z": [1, 2]}) != round7.digest({"z": [2, 1]})


def test_reproducibility_mismatch_stops_build(monkeypatch, tmp_path):
    runs = iter([({"a": 1}, 0.1), ({"a": 2}, 0.2)])
    monkeypatch.setattr(round7, "fresh_measurement", lambda: next(runs))
    with pytest.raises(RuntimeError, match="Non-runtime measurements differ"):
        round7.main(["--output-dir", str(tmp_path)])
    assert not list(tmp_path.iterdir())


def test_failed_measurement_stops_build(monkeypatch, tmp_path):
    def fail():
        raise RuntimeError("Incorrect plaquette decode")

    monkeypatch.setattr(round7, "fresh_measurement", fail)
    with pytest.raises(RuntimeError, match="Incorrect plaquette decode"):
        round7.main(["--output-dir", str(tmp_path)])
    assert not list(tmp_path.iterdir())


def test_reports_only_after_required_tests(monkeypatch, tmp_path):
    measured = {"part_a": {}, "part_b": {}, "part_c": {}}
    monkeypatch.setattr(round7, "fresh_measurement", lambda: (measured, 0.1))
    monkeypatch.setattr(round7, "verify", lambda: [{"scope": "round7", "exit_code": 1}])
    with pytest.raises(RuntimeError, match="Fractal tests failed"):
        round7.main(["--output-dir", str(tmp_path), "--record-tests"])
    assert not list(tmp_path.iterdir())


def test_report_preserves_two_measurements(monkeypatch, tmp_path):
    measured = {"part_a": {"x": [1, 2]}, "part_b": {}, "part_c": {}}
    runs = iter([(measured, 0.1), (measured, 0.2)])
    monkeypatch.setattr(round7, "fresh_measurement", lambda: next(runs))
    monkeypatch.setattr(round7, "render_report", lambda result: "## Disclaimer\n")
    assert round7.main(["--output-dir", str(tmp_path)]) == 0
    result = json.loads((tmp_path / "fractal_round7.json").read_text())
    repeat = result["reproducibility"]
    assert repeat["second_run"] == measured
    assert repeat["first_non_runtime_sha256"] == repeat["second_non_runtime_sha256"]
    assert repeat["first_non_runtime_sha256"] == round7.digest(measured)
    assert repeat["non_runtime_equal"]
    assert (tmp_path / "FRACTAL_ROUND7.md").read_text().endswith("## Disclaimer\n")


def test_render_complete_measurement():
    measured = round7.measure()
    first_hash = round7.digest(measured)
    report = round7.render_report({
        **measured,
        "round6_base": round7.BASE,
        "base_branch": round7.BASE_BRANCH,
        "branch": round7.BRANCH,
        "python": "test",
        "platform": "test",
        "runtime_seconds": 0.0,
        "reproducibility": {
            "non_runtime_equal": True,
            "first_non_runtime_sha256": first_hash,
            "second_non_runtime_sha256": first_hash,
            "second_runtime_seconds": 0.0,
        },
        "verification": [],
    })
    assert "192/192" in report and "224/224" in report
    assert "1.171875%" in report and "0.78125%" in report
    assert "176.3125 bits" in report and "253 of 253 defects" in report
    headings = [line for line in report.splitlines() if line.startswith("## ")]
    assert headings[-1] == "## Disclaimer"
    assert all(f"**{item}.**" in report for item in (
        "Assumptions", "Alternatives rejected and why", "What could be wrong",
        "What evidence would change it",
    ))
