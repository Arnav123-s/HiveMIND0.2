"""Live child accounting, gated launch and unscored end-to-end log fixtures."""

import json
import os
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from training.experiments import k14_contract as c
from training.experiments.k14 import audit, meter, runner, stats, timing, worker


class Runner(unittest.TestCase):
    def test_phase_rss_is_not_shared_a_or_lifetime_high_water(self):
        # A > F > N in one real child. Reusing VmHWM or max(A, arm) for
        # the relative comparison would erase the entire F-N difference.
        code = """
import mmap, pathlib, sys, time
marker = pathlib.Path(sys.argv[1]) / "phase"
for arm, mb in (("A", 112), ("N", 4), ("R", 8), ("L", 8), ("F", 68)):
    mem = mmap.mmap(-1, mb * 1024**2)
    for j in range(0, len(mem), 4096):
        mem[j] = 1
    marker.write_text(arm)
    time.sleep(.22)
    marker.unlink()
    mem.close()
"""
        with (
            tempfile.TemporaryDirectory() as d,
            c.supervised_job(job_class=meter.SeedJob) as job,
        ):
            result = job.seed_child("live-phases", [sys.executable, "-c", code, d], d)
            runner.check_worker(result)
            rss = meter.peaks(result)
            self.assertGreater(rss["A"], rss["F"])
            self.assertGreater(rss["F"] - rss["N"], 50_000_000)
            self.assertTrue(stats.cost_breaches(rss["F"], rss["N"], rss["A"]))
            print("LIVE K14 CHILD RSS", rss)
            del result["child_phases"]["F"]
            with self.assertRaisesRegex(ValueError, "incomplete"):
                meter.peaks(result)

    def test_costs_and_launch_ceiling(self):
        self.assertEqual(
            timing.COUNTS,
            {
                "updates_64": 8576,
                "updates_68": 5376,
                "panels": 480,
                "workers": 8,
                "closes": 128,
            },
        )
        for name, pin in {
            "proc_tree.py": "3a57e55cb5e1a16fa37d06b89e6bb4752e353aa1f5dcd81cae097a3f63d6203a",
            "resources.py": "236e1d5420c22f1f2e3464cc4863848e8f33e6d7ce098a778716a7cffe11963c",
        }.items():
            self.assertEqual(c.data.sha((c.k.HERE / "k13" / name).read_bytes()), pin)
        self.assertTrue(timing.may_launch(3540, 3540, 8999999999, passed=True, swap=0))
        for cpu, wall, ram, passed, swap in (
            (3540.1, 1, 1, True, 0),
            (1, 3540.1, 1, True, 0),
            (1, 1, 9 * 10**9, True, 0),
            (1, 1, 1, False, 0),
            (1, 1, 1, True, 1),
            (float("nan"), 1, 1, True, 0),
        ):
            self.assertFalse(
                timing.may_launch(cpu, wall, ram, passed=passed, swap=swap)
            )
        with self.assertRaises(ValueError):
            timing.projected(1, dict.fromkeys(timing.COUNTS, 0))

    def test_weighted_median_and_signal(self):
        def samples(seconds, n=8):
            return [{"wall_ns": seconds * 1e9, "cpu_ns": seconds * 1e9}] * n

        series = {a: samples(0.08 if a in "ANL" else 0.12) for a in "ANLRF"}
        series["F"][-1] = samples(1, 1)[0]
        series.update(panels=samples(0.7, 18), closes=samples(0.02, 4))
        receipt = {"cpu_seconds": 25, "wall_seconds": 25, "monitor_cpu_seconds": 0}
        mem = {
            "measurement_verified": True,
            "memory_stops": 0,
            "peak_bytes": 123,
            "swap_peak_bytes": 0,
        }

        def project(lost, drop):
            return timing.project(
                series, receipt, receipt, mem, {"lost": lost, "d_bpb_drop": drop}
            )

        result = project(64, 0.10)
        self.assertTrue(result["may_launch"])
        self.assertAlmostEqual(result["cpu"]["costs_s"]["updates_64"], 0.08)
        self.assertAlmostEqual(result["wall"]["costs_s"]["updates_68"], 0.12)
        self.assertFalse(project(63, 0.10)["may_launch"])
        self.assertFalse(project(64, 0.099)["may_launch"])

    def test_screen_refuses_failed_pilot(self):
        # Even explicit SCREEN cannot skip a failed projection.
        class Job:
            budget = Namespace(receipt=dict)

            def memory_receipt(self):
                return {}

            def child(self, name, cmd, path):
                path.write_text(
                    "PASS ALL " + str(sum(runner.preflight.EXPECTED.values()))
                )
                return {
                    "returncode": 0,
                    "stop_reason": None,
                    "measurement_verified": True,
                    "swap_peak_bytes": 0,
                    "label": name,
                    "log": str(path),
                    "child_phases": {},
                }

            def seed_child(self, name, cmd, directory):
                self.assert_pilot = (name, cmd[-1])
                if self.assert_pilot != ("pilot", "PILOT"):
                    raise AssertionError("launched scored worker")
                return self.child(name, cmd, directory / "worker.log")

        with (
            tempfile.TemporaryDirectory() as d,
            patch("builtins.print"),
            patch.object(runner, "manifest", return_value={}),
            patch.object(audit, "read", return_value={}),
            patch.object(audit, "check_seed"),
            patch.object(runner, "write_json"),
            patch.object(
                timing,
                "project",
                return_value={
                    "cpu": {"projected_s": 3541},
                    "wall": {"projected_s": 1},
                    "may_launch": False,
                },
            ),
        ):
            report = {"workers": [], "screen_launched": False}
            runner.run(
                Job(), Namespace(mode="SCREEN", out=Path(d), archive="fixture"), report
            )
            self.assertFalse(report["screen_launched"])
            self.assertEqual(report["status"], "ABORT_TIMING")
            self.assertEqual(len(report["workers"]), 2)

    def test_reject_bad_panels(self):
        zeros = "00" * 4096
        score = {
            "n": 32768,
            "correct_bits": zeros,
            "top1": 0.0,
            "bpb": 4.0,
            "prediction_sha256": "01" * 32,
        }
        self.assertEqual(audit.bits(score), 0)
        for change in (
            {"n": 4096},
            {"correct_bits": zeros[2:]},
            {"top1": 1.0},
            {"bpb": float("nan")},
            {"bpb": float("inf")},
        ):
            with self.assertRaises(ValueError):
                audit.bits({**score, **change})

    def test_history_accounting(self):
        counts = audit.realized_shares(101)
        self.assertEqual([sum(row.values()) for row in counts.values()], [4096] * 4)
        self.assertEqual(set(counts["D"]), set("ABCD"))
        self.assertNotEqual(counts["D"], audit.realized_shares(202)["D"])

    def test_full_log_path_and_tamper_rejection(self):
        # All 1,744 update events and 60 panels for one seed, with only
        # optimization and the forward score replaced by deterministic fixtures.
        def update(model, batch, policy=None):
            t = model.bi
            t.t = t.step_n = t.step_n + 1
            return {
                "step": t.t,
                "loss": 1.0,
                "flips_total": 0,
                "proposed": 0,
                "vetoed": 0,
                "committed": 0,
                "eta": c.eta_at(t.t),
                "lrs": list(c.ADAM_LRS),
            }

        def score(model, panel):
            on = model.bi.step_n in (384, 400)
            return {
                "n": 32768,
                "top1": float(on),
                "bpb": 3.0,
                "correct_bits": ("ff" if on else "00") * 4096,
                "prediction_sha256": "01" * 32,
            }

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(c, "update", update),
            patch.object(c, "evaluate", score),
            patch.object(worker.resources, "require_supervised_worker"),
        ):
            directory = Path(tmp)
            worker.run(directory, 202, False)
            self.assertEqual(audit.read(directory / "seed.json")["order"], "RLFN")
            receipt = {
                "root_pid": os.getpid(),
                "measurement_verified": True,
                "child_phases": {a: {"samples": 2, "peak_bytes": 100} for a in "ANRLF"},
            }

            def reduce():
                return audit.check_seed(
                    directory, 202, receipt, os.environ["K13_ARCHIVE"], pilot=False
                )

            result = reduce()
            self.assertEqual(result["lost"], 32768)
            self.assertEqual(result["arms"]["R"]["replay_rows"], 1344)
            self.assertEqual(result["arms"]["F"]["replay_rows"], 1344)
            self.assertEqual(len(result["arms"]["L"]["p"]), 10)
            log = directory / "R.jsonl"
            events = list(map(json.loads, log.read_text().splitlines()))
            for key, value in (
                ("fresh", "bad"),
                ("replay_rows", 12),
                ("step", 0),
                ("committed", 1),
                ("eta", 0.0),
                ("loss", float("nan")),
            ):
                row = next(r for r in events if r["kind"] == "update")
                original = row[key]
                row[key] = value
                log.write_text("\n".join(map(json.dumps, events)))
                with self.assertRaises(ValueError):
                    reduce()
                row[key] = original
