"""Check charged projection, integer ratio gates and the isolated Linux monitor."""

import json
import resource
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from training.experiments.k19b import timing


def costs():
    return {
        "N": dict(train_ns=100, total_ns=200, read_ns=100, peak_bytes=400_000_000),
        "T": dict(train_ns=115, total_ns=230, read_ns=120, peak_bytes=450_000_000),
    }


def project(cpu=4020, wall=2820, peak=999_999_999, qualified=True, swap=0, arms=None):
    return timing.project(
        {"cpu_seconds": 100, "wall_seconds": 100},
        {"cpu_seconds": cpu, "wall_seconds": wall},
        peak, qualified, swap, costs() if arms is None else arms,
    )


class Timing(unittest.TestCase):
    def test_all_pairs_charged_with_margin(self):
        result = project(cpu=400, wall=300)
        self.assertEqual(result["seeds"], 12)
        self.assertEqual(result["cpu_seconds"], 1720)
        self.assertEqual(result["wall_seconds"], 1620)
        self.assertAlmostEqual(result["CPU_hours"], 1720 / 3600)
        self.assertEqual(result["gpu_count"], 0)

    def test_inclusive_clock_limits_and_strict_memory(self):
        self.assertTrue(project()["may_launch"])
        for change in (
            {"cpu": 4020.001}, {"wall": 2820.001}, {"peak": 10**9},
            {"qualified": False}, {"qualified": 1}, {"swap": 1},
        ):
            with self.subTest(change):
                self.assertFalse(project(**change)["may_launch"])

    def test_independent_pilot_cost_gates(self):
        self.assertEqual(project()["blockers"], [])
        for metric, reason in (
            ("train_ns", "train_ratio"), ("total_ns", "total_ratio"),
            ("read_ns", "read_ratio"), ("peak_bytes", "incremental_peak"),
        ):
            arms = costs()
            arms["T"][metric] += 1
            result = project(arms=arms)
            self.assertFalse(result["may_launch"])
            self.assertEqual(result["blockers"], [reason])

    def test_ratio_is_exact_even_at_rounding_boundary(self):
        arms = costs()
        for arm in arms.values():
            for metric in ("train_ns", "total_ns"):
                arm[metric] *= 2**50
        self.assertTrue(project(arms=arms)["may_launch"])
        arms["T"]["train_ns"] += 1
        self.assertFalse(project(arms=arms)["may_launch"])

    def test_bad_costs_and_memory(self):
        for arm in "NT":
            for bad in (float("nan"), 0, False, 100.0, -1):
                arms = costs()
                arms[arm]["train_ns"] = bad
                with self.assertRaises(ValueError):
                    project(arms=arms)
        for change in ({"peak": False}, {"peak": 100}, {"swap": -1}, {"arms": {}}):
            with self.assertRaises(ValueError):
                project(**change)

    def test_prior_time_and_invalid_clocks(self):
        for bad in (float("nan"), -1, True, float("inf")):
            with self.assertRaises(ValueError):
                timing.ScreenBudget(prior_cpu_seconds=bad)
            with self.assertRaises(ValueError):
                timing.ScreenBudget(prior_wall_seconds=bad)
            with self.assertRaises(ValueError):
                project(cpu=bad)
        with self.assertRaises(ValueError):
            project(wall=99)
        with (
            patch.object(timing.resources.time, "monotonic", return_value=60),
            patch.object(timing.resources.time, "process_time", return_value=11),
            patch.object(timing.resources, "waited_cpu_seconds", return_value=15),
        ):
            budget = timing.ScreenBudget(24, 100)
            self.assertEqual(budget.remaining(), 4040)
            self.assertEqual(budget.remaining(live_child_seconds=2000), 3290)

    def test_meter_requires_verified_peaks(self):
        for records in ([], [{"peak_bytes": 10}], [{"peak_bytes": 0, "measurement_verified": True}]):
            with self.assertRaises(ValueError):
                timing.peak_bytes(None, records)

    def test_isolated_live_peaks_and_independent_virtual_limit(self):
        # Run with a small supervisor regardless of previous Torch imports.
        code = """
import json, pathlib, sys
from training.experiments.k19b import timing
directory = pathlib.Path(sys.argv[1])
receipts = []
with timing.supervised(timing.ScreenBudget()) as job:
    for name, mb in [('large', 40), ('small', 1)]:
        cmd = [sys.executable, '-c',
               'import os,time,resource; assert not os.environ["CUDA_VISIBLE_DEVICES"]; '
               'assert len(os.sched_getaffinity(0)) == 1; '
               'print(resource.getrlimit(resource.RLIMIT_AS)[0]); '
               f'buf=bytearray({mb} * 1024**2); time.sleep(.04)']
        receipts.append(job.child(name, cmd, directory / name))
    peak = timing.peak_bytes(job, receipts)
print(json.dumps([receipts, peak]))
"""
        with tempfile.TemporaryDirectory() as tmp:
            raw = subprocess.check_output([sys.executable, "-c", code, tmp], timeout=30)
            (large, small), peak = json.loads(raw)
            inherited = resource.getrlimit(resource.RLIMIT_AS)
            limit = min([3_000_000_000, *(v for v in inherited if v != resource.RLIM_INFINITY)])
            for row in (large, small):
                self.assertEqual(row["returncode"], 0)
                self.assertEqual(row["job_ceiling_bytes"], 10**9)
                self.assertEqual(row["sample_interval_seconds"], .2)
                self.assertEqual(row["address_space_limit_bytes"], limit)
                self.assertEqual(int(Path(row["log"]).read_text()), limit)
                self.assertEqual(row["swap_peak_bytes"], 0)
                self.assertGreater(row["cpu_seconds"], 0)
            self.assertGreater(peak, large["peak_bytes"])
            self.assertGreater(large["peak_bytes"], small["peak_bytes"] + 20_000_000)

    def test_sampler_failure_reaps_live_child_and_restores_subreaper(self):
        # Keep unrelated high-water marks from the wider suite out of this job.
        code = """
import os, pathlib, sys
from unittest.mock import patch
from training.experiments.k19b import timing

before = timing.resources._subreaper()
pids = []
try:
    with timing.supervised(timing.ScreenBudget()) as job:
        sample = job._sample

        def fail(worker):
            rows = sample(worker)
            if pids:
                raise ValueError("meter fault")
            pids.append(rows[0].process.pid)
            return rows

        with patch.object(job, "_sample", fail):
            job.child("fault", [sys.executable, "-c", "import time;time.sleep(60)"],
                      pathlib.Path(sys.argv[1]) / "fail")
except ValueError as exc:
    assert str(exc) == "meter fault"
else:
    raise AssertionError("missing meter error")
assert not job.measurement_verified
assert timing.resources._subreaper() == before
try:
    os.waitpid(pids[0], os.WNOHANG)
except ChildProcessError:
    pass
else:
    raise AssertionError("worker unreaped")
"""
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, "-c", code, tmp], timeout=10, check=True)
