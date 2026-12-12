"""Mandatory inherited and K19b checks. A skipped or missing test stops the run."""

import sys
import unittest
from collections import Counter

from ..k13.data import require
from ..k13.resources import require_supervised_worker
from ..k14.preflight import EXPECTED as BASE
from ..k14.preflight import modules

EXPECTED = {
    **BASE,
    "test_k19b_distill": 12,
    "test_k19b_integration": 6,
    "test_k19b_stats": 17,
    "test_k19b_timing": 9,
    "test_k19b_runner": 8,
}


def main():
    require_supervised_worker()
    suite = unittest.TestSuite(unittest.defaultTestLoader.discover("tests", pattern=pattern)
                               for pattern in ("test_k1[34]*preflight.py", "test_k19b*.py"))
    counts = Counter(modules(suite))
    require(counts == EXPECTED, f"unexpected test discovery {counts}")
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    require(result.wasSuccessful() and not result.skipped and not result.expectedFailures
            and result.testsRun == sum(EXPECTED.values()), "missing or failed preflight")
    print("PASS ALL", result.testsRun, flush=True)


if __name__ == "__main__":
    main()
