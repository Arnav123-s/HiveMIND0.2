"""The guarded runner and standalone checks discover the very same live suite."""

import sys
import unittest
from collections import Counter

from ..k13.data import require
from ..k13.resources import require_supervised_worker

EXPECTED = {
    "test_k13_preflight": 17,
    "test_k14_preflight": 11,
    "test_k14_stats_preflight": 6,
    "test_k14_runner_preflight": 7,
}


def modules(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from modules(test)
        else:
            yield test.__class__.__module__


def main():
    require_supervised_worker()
    suite = unittest.defaultTestLoader.discover(
        "tests", pattern="test_k1[34]*preflight.py"
    )
    counts = Counter(modules(suite))
    require(counts == EXPECTED, f"unexpected suite: {counts}")
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    require(
        result.wasSuccessful()
        and not result.skipped
        and not result.expectedFailures
        and result.testsRun == sum(EXPECTED.values()),
        "failed, missing or skipped pre-flight",
    )
    print("PASS ALL", result.testsRun, flush=True)


if __name__ == "__main__":
    main()
