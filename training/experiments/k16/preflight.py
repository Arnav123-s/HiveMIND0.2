"""Fail closed on any missing, skipped or unsuccessful check."""

import sys
import unittest
from collections import Counter

from ..k13.data import require
from ..k13.resources import require_supervised_worker
from ..k14 import preflight

EXPECTED = {**preflight.EXPECTED, "test_k16_preflight": 21}


def main():
    require_supervised_worker()
    suite = unittest.defaultTestLoader.discover(
        "tests", pattern="test_k1[346]*preflight.py"
    )
    counts = Counter(preflight.modules(suite))
    require(counts == EXPECTED, f"unexpected suite: {counts}")
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    require(
        result.wasSuccessful()
        and not result.skipped
        and not result.expectedFailures
        and result.testsRun == sum(EXPECTED.values()),
        "failed or skipped preflight",
    )
    print("PASS ALL", result.testsRun, flush=True)


if __name__ == "__main__":
    main()
