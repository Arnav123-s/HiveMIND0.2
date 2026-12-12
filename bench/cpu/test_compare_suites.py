from compare_suites import compare


def test_regression_ids_cannot_cancel():
    report = compare({"old": "failure", "ok": "pass", "gone": "pass"},
                     {"old": "pass", "ok": "error", "new": "skipped"})
    assert report["resolved"] == ["old"] and report["new_failures"] == ["ok"]
    assert report["missing"] == ["gone"] and report["new_not_passed"] == ["new"]


def test_base_failure_does_not_count_as_new():
    report = compare({"archive": "error"}, {"archive": "error", "clock": "pass"})
    assert report["new_tests"] == ["clock"]
    assert not report["new_not_passed"] and not report["new_failures"]
