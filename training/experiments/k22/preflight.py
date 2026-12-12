"""Require all inherited and K22 checks in one supervised interpreter."""

import sys
import unittest
from collections import Counter

from ..k13.data import require
from ..k13.resources import require_supervised_worker
from ..k14.preflight import modules
from ..k16 import preflight

EXPECTED = {
    **preflight.EXPECTED,
    "test_k22_preflight": 17,
    "test_k22_stats_preflight": 12,
    "test_k22_runner_preflight": 9,
}


def main():
    require_supervised_worker()
    suite = unittest.TestSuite(
        unittest.TestLoader().discover("tests", pattern=pattern)
        for pattern in ("test_k1[346]*preflight.py", "test_k22*preflight.py")
    )
    counts = Counter(modules(suite))
    require(counts == EXPECTED, f"unexpected tests {counts}")
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    require(
        result.wasSuccessful() and not result.skipped and not result.expectedFailures
        and result.testsRun == sum(EXPECTED.values()), "failed, absent or skipped checks"
    )
    print("PASS ALL", result.testsRun, flush=True)


if __name__ == "__main__":
    main()
