"""Pin discovery and reject missing, skipped or unexpectedly passing checks."""

import sys
import unittest
from collections import Counter

from ..k13.data import require
from ..k13.resources import require_supervised_worker
from ..k14.preflight import EXPECTED as BASE
from ..k14.preflight import modules

EXPECTED = {
    **BASE,
    "test_k19_distill_preflight": 7,
    "test_k19_stats_preflight": 13,
    "test_k19_timing_preflight": 5,
    "test_k19_preflight": 10,
}


def main():
    require_supervised_worker()
    suite = unittest.defaultTestLoader.discover("tests", pattern="test_k1[349]*preflight.py")
    counts = Counter(modules(suite))
    require(counts == EXPECTED, f"unexpected suite {counts}")
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    require(
        result.wasSuccessful()
        and not result.skipped
        and not result.expectedFailures
        and result.testsRun == sum(EXPECTED.values()),
        "preflight failed",
    )
    print("PASS ALL", result.testsRun, flush=True)


if __name__ == "__main__":
    main()
