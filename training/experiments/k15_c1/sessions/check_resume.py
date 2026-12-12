"""Test the Colab driver using synthetic measurements, never a treatment run."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import screen
from screen import run

run.cpu_only()
import decision


def fixtures(seeds, calibrating, cores, *, deadline=None):
    rows = []
    for i, seed in enumerate(seeds):
        for side in (0, 1):
            gain = .04 if side else 0.
            scores = dict(A_after_A=3., A_after_B=3., B_after_B=2.5-gain,
                          A_after_task=8., B_after_task=8., copy=50+side*5,
                          reverse=50+side*5, macro=50+side*5)
            rows.append(dict(seed=seed, init=seed, order=(i+side)%2, shifted=bool(side),
                             core=0, initial="same", held="held", batches="batches",
                             panels="panels", steps=1280, peak_bytes=300000000, swap_bytes=0,
                             wall_s=61, seconds=dict(text=30, task=25, forward=.25), scores=scores))
    return rows


class TestResume(unittest.TestCase):
    def test_interruptions_and_single_decision(self):
        for lock in (run.sizing()["lock"], decision.plan(dict(B_gain=.001))):
            with self.subTest(pairs=lock["n"]):
                self.check_resume(lock)

    def check_resume(self, lock):
        ctx = {"test": True}
        with tempfile.TemporaryDirectory() as folder, patch.object(
            run, "validate_locks", return_value=(lock, dict(held="held", panels="panels"))
        ), patch.object(run, "pairs", side_effect=fixtures) as calls:
            out = Path(folder)
            screen.resume(out, ctx, 1)
            self.assertFalse((out/"screen.json").exists())
            screen.resume(out, ctx, 1)
            first = out/"block-00000.json"
            saved = first.read_bytes()
            first.write_bytes(saved.replace(b'"seed": 101', b'"seed": 111'))
            with self.assertRaises(ValueError):
                screen.resume(out, ctx)
            first.write_bytes(saved)
            screen.resume(out, ctx)
            report = json.loads((out/"screen.json").read_text())
            self.assertEqual(report["result"]["verdict"], "PASS")
            expected = [lock["seeds"][i:i+2] for i in range(0, lock["n"], 2)]
            self.assertEqual([c.args[0] for c in calls.call_args_list], expected)
            self.assertTrue(all(c.kwargs["deadline"] is not None for c in calls.call_args_list))
            self.assertEqual(len(report["arms"]), 2*lock["n"])
            with self.assertRaises(ValueError):
                screen.resume(out, ctx)

    def test_budget_after_disconnect(self):
        lock = run.sizing()["lock"]
        ctx = {"test": True}
        with tempfile.TemporaryDirectory() as folder, patch.object(
            run, "validate_locks", return_value=(lock, dict(held="held", panels="panels"))
        ), patch.object(screen.os, "sched_getaffinity", return_value={0, 1}), patch.object(
            run, "pairs", side_effect=TimeoutError
        ) as calls:
            out = Path(folder)
            for _ in range(3):
                with self.assertRaises(TimeoutError):
                    screen.resume(out, ctx)
            with self.assertRaisesRegex(ValueError, "budget"):
                screen.resume(out, ctx)
            self.assertEqual(calls.call_count, 3)
            self.assertFalse((out/"screen.json").exists())


if __name__ == "__main__":
    unittest.main()
