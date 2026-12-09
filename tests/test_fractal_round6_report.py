"""Integration checks for the deterministic runner and audit report."""
import json

from training.fractal.round6 import BASE, BRANCH, digest, measure
from training.fractal.round6_report import render_report


def test_digest_canonical_and_order_independent():
    assert digest({"b": [1, 2], "a": 3}) == digest({"a": 3, "b": [1, 2]})
    assert digest({"a": 3}) != digest({"a": 4})


def test_measurement_and_rendering_preserve_decisions():
    measurement = measure()
    assert json.loads(json.dumps(measurement, allow_nan=False)) == measurement
    assert measurement["part_a"]["passed"]
    assert measurement["part_b"]["verdict"] == "STRONG PASS"
    assert measurement["part_c"]["passed"]
    sha = digest(measurement)
    rendered = render_report({
        **measurement, "round5_base": BASE, "branch": BRANCH, "python": "test",
        "platform": "test", "runtime_seconds": 0.0,
        "reproducibility": {"non_runtime_equal": True, "second_runtime_seconds": 0.0,
                            "first_non_runtime_sha256": sha, "second_non_runtime_sha256": sha},
        "verification": [],
    })
    for required in ("136/160", "131/160", "95/160", "STRONG PASS", "160/160", "5.3125",
                     "1,140/1,140", "32/65,536", "0 / 99", sha):
        assert required in rendered
    assert rendered.split("\n## ")[-1].startswith("Disclaimer\n")
    assert rendered.count("#### Standard") == 1
    assert rendered.count("#### Overlay") == 1
