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


def fixtures(seeds, calibrating, cores):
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
        lock = decision.plan(dict(B_gain=.001, macro=.5, copy=.1, reverse=.1))
        ctx = {"test": True}
        with tempfile.TemporaryDirectory() as folder, patch.object(
            run, "validate_locks", return_value=(lock, {"test": "fixture"})
        ), patch.object(run, "pairs", side_effect=fixtures) as calls:
            out = Path(folder)
            run.write(out/"calibration.json", dict(mode="CALIBRATE", status="PASS",
                      arms=[dict(held="held", panels="panels")], context=ctx))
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
            self.assertEqual([c.args[0] for c in calls.call_args_list], [[101,202],[303,404],[505]])
            with self.assertRaises(ValueError):
                screen.resume(out, ctx)


if __name__ == "__main__":
    unittest.main()
