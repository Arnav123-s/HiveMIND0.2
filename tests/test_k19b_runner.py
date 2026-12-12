"""Gate direction, causal scheduling, arm coverage and refusal paths."""

import random
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from training.experiments import k14_contract as c
from training.experiments.k13.data import sha
from training.experiments.k19b import audit, replay, runner, stats


def score(count, bpb):
    n = c.PANEL * c.k.CONTEXT
    bits = ((1 << count) - 1).to_bytes(n//8, "little")
    return dict(n=n, bpb=bpb, top1=count/n, correct_bits=bits.hex(), prediction_sha256=sha(bits))


def pair(delta):
    return {arm: {**dict.fromkeys(stats.SHARED, score(500, 3.0)),
                  "BA": score(1000 + (delta if arm == "T" else 0), 4.0),
                  "BB": score(1000, 2.0)}
            for arm in replay.DIAGNOSTIC_ARMS}


class Gates(unittest.TestCase):
    def test_strict_diagnostic(self):
        for delta, decision in ((0, "DROP"), (-1, "DROP"), (1, "PASS")):
            self.assertEqual(audit.diagnostic(pair(delta))["verdict"], decision)

    def test_no_substitution_of_secondary_effects(self):
        p = pair(-1)
        p["T"]["BB"] = score(4096, 1.0)
        p["T"]["BA"] = score(999, 1.0)
        p["W"]["BA"] = score(1, 8.0)
        self.assertEqual(audit.diagnostic(p)["verdict"], "DROP")
        del p["W2"]
        with self.assertRaises(ValueError):
            audit.diagnostic(p)

    def test_diagnostic_must_share_prefix(self):
        p = pair(5)
        p["T"]["AA"] = score(1001, 3.0)
        with self.assertRaises(ValueError):
            audit.diagnostic(p)

    def test_disjoint_diagnostic_and_complete_order(self):
        self.assertNotIn(replay.DIAGNOSTIC_SEED, stats.SEEDS)
        for seed in stats.SEEDS:
            order = audit.order(seed, "SCREEN")
            self.assertEqual(set(order), {"A", *stats.ARMS})
            self.assertEqual(len(order), 10)
            self.assertEqual(order[0], "A")
            self.assertEqual(order[-2:], ["L", "H"])
            with self.assertRaises(ValueError):
                audit.order(seed, "DIAGNOSTIC")

    def test_all_draws_have_exactly_the_needed_capture(self):
        for seed in stats.SEEDS:
            plan = replay.Plan(seed, 4)
            mix = random.Random(seed + 60000)
            draw = random.Random(seed + 40000)
            origin = ["A"] * 4096
            seen = set()
            for i, task in enumerate("BCD", 2):
                slots = [draw.randrange(4096) for _ in range(448)]
                self.assertEqual(slots, plan.draws[task])
                seen.update((origin[j], j) for j in slots)
                origin = [task if mix.randrange(i) == 0 else old for old in origin]
            self.assertEqual(seen, {(t, j) for t, ids in plan.needed.items() for j in ids})
            donors, _ = plan.donors("D", "H")
            self.assertCountEqual(donors, slots)
            self.assertEqual([i for i, j in enumerate(donors) if slots[i] != j], plan.a_in_d)

    def attempt(self, passed, pilot):
        with tempfile.TemporaryDirectory() as temp:
            args = Namespace(mode="SCREEN", out=Path(temp), archive="fixture", diagnostic_dir="x")
            report = dict(screen_launched=False, workers=[])
            def child(label, command, log):
                log.write_text(f"PASS ALL {sum(runner.preflight.EXPECTED.values())}")
                return dict(returncode=0, stop_reason=None, measurement_verified=True,
                            swap_peak_bytes=0, label=label, log=str(log))
            with (patch.object(runner, "manifest", return_value={}),
                  patch.object(runner, "verified_pass", return_value=passed),
                  patch.object(runner, "pilot_run", return_value=pilot) as pilot_run,
                  patch.object(runner, "seed_run", side_effect=AssertionError("scored run"))):
                status = runner.run(Namespace(child=child), args, report)
                self.assertEqual(pilot_run.called, passed)
                self.assertFalse(report["screen_launched"])
                return status

    def test_drop_blocks_screen(self):
        self.assertEqual(self.attempt(False, True), "ABORT_DIAGNOSTIC_DROP")

    def test_failed_pilot_blocks_screen(self):
        self.assertEqual(self.attempt(True, False), "ABORT_PILOT")

    def test_unverified_diagnostic_rejected(self):
        with self.assertRaises(ValueError):
            runner.verified_pass(None, "fixture", {})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "manifest.json").write_text('{"code_sha256": {"loss":"a"}}')
            with self.assertRaisesRegex(ValueError, "source mismatch"):
                runner.verified_pass(root, "fixture", {"code_sha256": {"loss":"b"}})
