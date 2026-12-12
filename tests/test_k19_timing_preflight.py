"""K19 checks for serial metering, launch ceilings and charged projections."""

import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from training.experiments.k19 import timing


def projection(cpu=4460, wall=3260, peak=999_999_999, qualified=True, swap=0):
    return timing.project(
        {"cpu_seconds": 100, "wall_seconds": 100},
        {"cpu_seconds": cpu, "wall_seconds": wall},
        peak,
        qualified,
        swap,
    )


class Timing(unittest.TestCase):
    def test_incurred_once_plus_all_eight_paired_seeds(self):
        row = projection(cpu=400, wall=300)
        self.assertEqual(row["cpu_seconds"], 1280)
        self.assertEqual(row["wall_seconds"], 1180)
        self.assertAlmostEqual(row["CPU_hours"], 1280 / 3600)
        self.assertEqual(row["gpu_count"], 0)

    def test_inclusive_clock_limits_and_strict_peak(self):
        self.assertTrue(projection()["may_launch"])
        for change in (
            {"cpu": 4460.001},
            {"wall": 3260.001},
            {"peak": 10**9},
            {"qualified": False},
            {"qualified": 1},
            {"swap": 1},
        ):
            self.assertFalse(projection(**change)["may_launch"])

    def test_invalid_clock_and_memory_receipts(self):
        for key, bad_values in (
            ("cpu", [float("nan"), 99, float("inf"), -1]),
            ("wall", [None, True, 0]),
            ("peak", [0, -1, True, float("nan")]),
            ("swap", [-1, False]),
        ):
            for value in bad_values:
                with self.assertRaises(ValueError):
                    projection(**{key: value})
        for bad in (float("nan"), -1, True, float("inf")):
            with self.assertRaises(ValueError):
                timing.ScreenBudget(prior_cpu_seconds=bad)
            with self.assertRaises(ValueError):
                timing.ScreenBudget(prior_wall_seconds=bad)

    def test_prior_charges_and_live_descendants(self):
        with (
            patch.object(timing.resources.time, "monotonic", return_value=60),
            patch.object(timing.resources.time, "process_time", return_value=11),
            patch.object(timing.resources, "waited_cpu_seconds", return_value=15),
        ):
            budget = timing.ScreenBudget(prior_cpu_seconds=24, prior_wall_seconds=100)
            self.assertEqual(budget.remaining(), 4040)
            self.assertEqual(budget.remaining(live_child_seconds=2000), 3290)

    def test_live_worker_peaks_are_isolated(self):
        # Keep the coordinator small even when this suite has already loaded Torch.
        code = """
import json, os, pathlib, sys
from training.experiments.k19 import timing
directory = pathlib.Path(sys.argv[1])
before = timing.c.k.JOB_BYTES
workers = []
with timing.supervised(timing.ScreenBudget()) as job:
    for name, size in [('control', 40), ('candidate', 1)]:
        cmd = [sys.executable, '-c',
               'import os,time; assert not os.environ["CUDA_VISIBLE_DEVICES"]; '
               'assert len(os.sched_getaffinity(0)) == 1; '
               f'buf = bytearray({size} * 1024**2); time.sleep(.15)']
        workers.append(job.child(name, cmd, directory / name))
    peak = timing.peak_bytes(job, workers)
print(json.dumps([workers, peak, before, timing.c.k.JOB_BYTES]))
"""
        with tempfile.TemporaryDirectory() as tmp:
            raw = subprocess.check_output([sys.executable, "-c", code, tmp], timeout=30)
        (control, candidate), peak, before, after = json.loads(raw)
        self.assertEqual(before, after)
        self.assertNotEqual(control["root_pid"], candidate["root_pid"])
        self.assertGreater(peak, control["peak_bytes"])
        self.assertGreater(control["peak_bytes"], candidate["peak_bytes"] + 20_000_000)
        for worker in (control, candidate):
            self.assertEqual(worker["returncode"], 0)
            self.assertEqual(worker["job_ceiling_bytes"], 10**9)
            self.assertLess(worker["address_space_limit_bytes"], 10**9)
            self.assertEqual(worker["swap_peak_bytes"], 0)
            self.assertGreater(worker["cpu_seconds"], 0)
            self.assertGreater(worker["wall_seconds"], 0)
