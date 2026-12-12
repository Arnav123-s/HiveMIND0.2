"""K22 launch controls. No real pilot or scored worker runs in this suite."""

import os
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock, patch

from training.experiments.k14.audit import read
from training.experiments.k22 import preflight, runner, timing


def pilot():
    return dict(
        seed=101, acquired=1100, lost=64, f_lost=33, gains=[0.05, 0.05, 0.10],
        t_peak=450_000_000, n_peak=400_000_000, n_ns=100, t_ns=125,
        n_total=200, t_total=250, n_read=100, t_read=200,
    )


def clocks(cpu, wall):
    return dict(cpu_seconds=cpu, wall_seconds=wall)


class Launch(unittest.TestCase):
    def test_qualifications(self):
        self.assertTrue(timing.qualified(pilot()))
        for k, v in (
            ("seed", 202), ("acquired", 127), ("lost", 63), ("f_lost", 32),
            ("gains", [0.1, float("nan"), 0.2]), ("gains", [1, 1, 0.0999]),
            ("n_ns", 0), ("n_total", True), ("t_ns", 126), ("t_total", 251),
            ("t_read", 201), ("t_peak", 450_000_001),
        ):
            self.assertFalse(timing.qualified({**pilot(), k: v}), k)
        self.assertFalse(timing.qualified(dict(pilot(), acquired=2200, f_lost=66)))

    def test_projection_counts_and_reserve(self):
        # Each clock has 100 seconds of fully metered pilot work.
        def project(cpu=4459, wall=3259, peak=999_999_999, row=None):
            return timing.project(
                clocks(cpu - 100, wall - 100), clocks(cpu, wall), peak, row or pilot()
            )
        out = project()
        self.assertEqual([out[k]["projected_s"] for k in ("cpu", "wall")], [5340, 4140])
        self.assertTrue(out["may_launch"])
        for bad in (project(cpu=4460), project(wall=3260), project(peak=10**9),
                    project(row=dict(pilot(), lost=63))):
            self.assertFalse(bad["may_launch"])
        for invalid in (0, 100, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                timing.project(clocks(100, 100), clocks(invalid, 200), 1, pilot())

    def test_job_uses_parent_plus_largest_child(self):
        job = Mock()
        job.budget.remaining.return_value = 100
        memory = dict(job_ceiling_bytes=10**9, measurement_verified=True, memory_stops=0,
                      swap_peak_bytes=0, peak_bytes=200_000_000)
        job.memory_receipt.return_value = memory
        with patch.object(timing.resource, "getrusage", return_value=Namespace(ru_maxrss=100_000)):
            workers = [{"peak_bytes": 350_000_000}, {"peak_bytes": 400_000_000}]
            self.assertEqual(timing.check_job(job, workers), 502_400_000)
            with self.assertRaises(ValueError):
                timing.check_job(job, [{"peak_bytes": 897_600_000}])
            for key, bad in (("measurement_verified", False), ("swap_peak_bytes", 1),
                             ("memory_stops", 1), ("peak_bytes", 10**9)):
                with patch.dict(memory, {key: bad}), self.assertRaises(ValueError):
                    timing.check_job(job, workers)

    def test_watchdog_clock_and_job_limit(self):
        budget = timing.ScreenBudget()
        with timing.supervised(budget) as job:
            self.assertEqual(job.memory_receipt()["job_ceiling_bytes"], 10**9)
            self.assertEqual(budget.reserve_seconds, 60)
            with patch.object(budget, "wall_seconds", return_value=4140):
                self.assertLessEqual(budget.remaining(), 0)
            with patch.object(budget, "cpu_seconds", return_value=5340):
                self.assertLessEqual(budget.remaining(), 0)

    def setUp(self):
        # Keep mocked progress output out of the real preflight log.
        self.enterContext(patch.object(runner, "print", create=True))
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.args = Namespace(out=Path(temp.name), mode="PREFLIGHT")
        self.log = self.args.out / "preflight.log"
        self.log.write_text(f"PASS ALL {sum(preflight.EXPECTED.values())}\n")

    def test_preflight_only(self):
        report = {}
        with (patch.object(runner, "manifest", return_value={}), patch.object(runner, "child"),
              patch.object(runner, "seed_run") as seed):
            self.assertEqual(runner.run(None, self.args, report), "PREFLIGHT_PASS")
            self.assertEqual(report["preflight"]["skipped"], 0)
            seed.assert_not_called()

    def test_receipt_must_match(self):
        self.log.write_text("PASS ALL 1\n")
        with (patch.object(runner, "manifest", return_value={}), patch.object(runner, "child"),
              patch.object(runner, "seed_run") as seed):
            with self.assertRaisesRegex(ValueError, "receipt"):
                runner.run(None, self.args, {})
            seed.assert_not_called()

    def test_failed_gate_cannot_launch(self):
        self.args.mode = "SCREEN"
        report = {"projection": {"may_launch": False}}
        with (patch.object(runner, "manifest", return_value={}), patch.object(runner, "child"),
              patch.object(runner, "seed_run") as seed):
            self.assertEqual(runner.run(None, self.args, report), "ABORT_PROJECTION_OR_SIGNAL")
            seed.assert_called_once_with(None, self.args, 101, True, report)

    def test_pilot_cannot_contribute_a_pair(self):
        self.args.mode = "PILOT"
        report = {"projection": {"may_launch": True}, "pairs": [], "decision": None}
        with (patch.object(runner, "manifest", return_value={}), patch.object(runner, "child"),
              patch.object(runner, "seed_run") as seed):
            self.assertEqual(runner.run(None, self.args, report), "PILOT_PASS")
            seed.assert_called_once_with(None, self.args, 101, True, report)
            self.assertEqual(report["pairs"], [])
            self.assertIsNone(report["decision"])

    def test_late_stop_discards_decision(self):
        def completed(job, args, report):
            report["decision"] = {"overall": "PASS"}
            return "COMPLETE"

        path = self.args.out / "receipt"
        argv = ["k22", "SCREEN", "--out", str(path), "--archive", "unused"]
        with (patch.dict(os.environ), patch.object(sys, "argv", argv),
              patch.object(runner, "run", completed), patch.object(runner.traceback, "print_exc"),
              patch.object(timing, "check_job", side_effect=[1, ValueError("late stop")])):
            self.assertNotEqual(runner.main(), 0)
        report = read(path / "summary.json")
        self.assertEqual(report["status"], "STOPPED")
        self.assertEqual(report["decision"]["overall"], "INCONCLUSIVE")
