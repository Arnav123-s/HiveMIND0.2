"""Exercise real Linux process isolation and the budget watchdog."""

import json
import os
import subprocess
import sys

import pytest

from training.experiments.k25 import meter


@pytest.fixture
def job():
    original = os.sched_getaffinity(0)
    try:
        yield meter.Meter()
    finally:
        os.sched_setaffinity(0, original)


def test_fresh_pinned_workers_and_lifetime_accounting(job):
    command = [sys.executable, "-c", """
import json, os
print(json.dumps([os.getpid(), list(os.sched_getaffinity(0)), os.environ['OMP_NUM_THREADS'],
                  os.environ['CUDA_VISIBLE_DEVICES'], os.environ['OVERLAY']]))
"""]
    before = job.totals()
    samples = [job.run(command, env={"OMP_NUM_THREADS": "2", "OVERLAY": "yes"})
               for _ in range(2)]
    assert len({os.getpid(), *(json.loads(s)[0] for s, _ in samples)}) == 3
    for stdout, usage in samples:
        assert json.loads(stdout)[1:] == [[job.core], "1", "", "yes"]
        assert usage["swap_bytes"] == 0
        assert min(usage["cpu_s"], usage["wall_s"], usage["peak_bytes"]) > 0
    total = job.totals()
    assert total["cpu_s"] >= before["cpu_s"] + sum(m["cpu_s"] for _, m in samples)
    assert total["peak_bytes"] >= before["peak_bytes"] + max(m["peak_bytes"] for _, m in samples)


def test_disjoint_peaks_and_large_stdout():
    # A lightweight supervisor avoids inheriting pytest's Torch RSS at fork.
    program = """
import sys
from training.experiments.k25.meter import Meter
job = Meter()
output, large = job.run([sys.executable, "-c",
                         "a = bytearray(64 << 20); print('x' * 200000)"])
_, small = job.run([sys.executable, "-c", "pass"])
assert len(output) == 200001
assert large["peak_bytes"] > small["peak_bytes"] + (32 << 20)
"""
    subprocess.run([sys.executable, "-c", program], check=True)


def test_live_cpu_and_rss_measurement():
    ticks, peak, swap = meter._sample(os.getpid())
    assert ticks > 0 and peak > 0 and swap == 0


def test_nonzero_exit(job):
    with pytest.raises(RuntimeError, match="worker exit 3"):
        job.run([sys.executable, "-c", "raise SystemExit(3)"])


def test_live_budget_stop(job, monkeypatch):
    monkeypatch.setattr(meter, "CPU_LIMIT", job.totals()["cpu_s"] + .35)
    with pytest.raises(RuntimeError, match="CPU"):
        job.run([sys.executable, "-c", "import time; end = time.time()+2\nwhile time.time() < end: pass"])


@pytest.mark.parametrize("bad", [(meter.CPU_LIMIT, 1, 0), (0, 10**10, 0), (0, 1, 1), (0, 0, 0)])
def test_hard_limits(bad):
    meter._check(meter.CPU_LIMIT - 1, 10**10 - 1, 0)
    with pytest.raises(RuntimeError):
        meter._check(*bad)
