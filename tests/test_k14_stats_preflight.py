"""Frozen K14-F per-cell inference and child-worker accounting."""

import math
import unittest

from training.experiments.k14 import stats as s


def pairs():
    return [
        {
            "seed": seed,
            "effects": s.LINES.copy(),
            "acquired": 128,
            "lost": 32,
            "gains": [0.05] * 3,
            "f_ns": 120,
            "n_ns": 100,
            "f_peak": 350_000_000,
            "n_peak": 300_000_000,
            "a_peak": 900_000_000,
        }
        for seed in s.SEEDS
    ]


def arms():
    return {
        a: (dict.fromkeys(s.CELLS, 0.5), dict.fromkeys("ABCD", 3.0), 0.4)
        for a in "NRLF"
    }


class Inference(unittest.TestCase):
    def test_effects(self):
        row = arms()
        row["F"][0].update(DA=0.56, DC=0.53, CB=0.48, BB=0.47)
        row["F"][1]["C"] = 3.03
        row["L"][0]["DA"] = 0.53
        row["R"][0]["DC"] = 0.47
        row["N"] = (*row["N"][:2], 0.25)
        expected = dict.fromkeys(s.LINES, 0.0)
        expected.update(
            old_vs_N=0.03,
            old_vs_L=0.02,
            old_vs_R=0.04,
            anchor=0.15,
            old_vs_R_CB=-0.02,
            old_vs_R_DA=0.06,
            old_vs_R_DC=0.06,
            plasticity_C=-0.03,
            current_B=-0.03,
        )
        actual = s.effects(row)
        self.assertEqual(actual.keys(), expected.keys())
        self.assertEqual(len(actual), 16)
        for name, effect in expected.items():
            self.assertAlmostEqual(actual[name], effect, msg=name)

    def test_no_within_seed_extrema(self):
        # Every seed has one control and one current-task deficit beyond
        # -0.005. Their identities alternate. The paired cells each pass.
        rows = pairs()
        for i, r in enumerate(rows):
            diff = (-1) ** i * 0.0053
            row = arms()
            for task in "ABC":
                row["R"][0]["D" + task] += diff
                row["L"][0]["D" + task] -= diff
            row["F"][0].update(BB=0.5 + diff, CC=0.5 - diff)
            r["effects"].update(s.effects(row), anchor=0.04, old_vs_N=0.006)
        result = s.decide(rows)
        self.assertEqual(result["verdict"], "PASS")
        for name in ("old_vs_L", "old_vs_R", "current_B", "current_C"):
            bound = result["bounds"][name]
            self.assertAlmostEqual(bound["mean"], 0.0)
            self.assertAlmostEqual(bound["lower"], -0.0053 * s.LOWER_T / math.sqrt(7))
            self.assertGreater(bound["lower"], -0.005)

    def test_lines(self):
        self.assertEqual(s.decide(pairs())["verdict"], "PASS")
        for name in s.LINES:
            with self.subTest(name=name):
                rows = pairs()
                for r in rows:
                    r["effects"][name] -= 0.001
                self.assertEqual(s.decide(rows)["verdict"], "KILL")
                rows[0]["effects"][name] += 0.008
                self.assertEqual(s.decide(rows)["verdict"], "INCONCLUSIVE")

    def test_bonferroni_kill_only(self):
        rows = pairs()
        for i, r in enumerate(rows):
            # mean is 3 SE below the line. Unadjusted t7 would kill.
            r["effects"]["anchor"] += 0.001 * ((-1) ** i * math.sqrt(7) - 3)
        result = s.decide(rows)
        self.assertEqual(result["verdict"], "INCONCLUSIVE")
        bound = result["bounds"]["anchor"]
        self.assertAlmostEqual(bound["lower"], 0.027 - 0.0023646242516)
        self.assertAlmostEqual(bound["upper"], 0.027 + 0.00440836532118)

    def test_fail_closed(self):
        for key, value in (
            ("seed", 202),
            ("acquired", 127),
            ("lost", 31),
            ("lost", 129),
            ("f_peak", 0),
            ("n_ns", None),
            ("gains", [0.05, 0.049, 0.05]),
            ("effects", {}),
            ("gains", [0.1, math.inf, 0.1]),
        ):
            rows = pairs()
            rows[0][key] = value
            self.assertEqual(s.decide(rows)["verdict"], "INCONCLUSIVE", msg=key)
        for value in (None, math.nan, math.inf):
            rows = pairs()
            rows[0]["effects"]["anchor"] = value
            self.assertEqual(s.decide(rows)["verdict"], "INCONCLUSIVE")
        self.assertEqual(s.decide(pairs()[:-1])["verdict"], "INCONCLUSIVE")
        self.assertEqual(s.decide(pairs(), valid=False)["verdict"], "INCONCLUSIVE")
        row = arms()
        row["F"] = (*row["F"][:2], None)
        self.assertIsNone(s.effects(row)["anchor"])
        del row["R"][0]["AA"]
        with self.assertRaises(ValueError):
            s.effects(row)
        row = arms()
        row["L"][1]["B"] = math.nan
        with self.assertRaises(ValueError):
            s.effects(row)

    def test_resource_priority_and_child_delta(self):
        # Shared A is far larger than both children. One byte beyond the
        # inclusive +50 MB margin must still kill, even on a stopped run.
        rows = pairs()
        rows[0]["f_peak"] += 1
        self.assertEqual(s.decide(rows[:1], valid=False)["verdict"], "KILL")
        self.assertEqual(s.decide([], valid=False, over_budget=True)["verdict"], "KILL")
        for key in ("a_peak", "f_peak"):
            rows = pairs()
            rows[0].update(f_peak=999_999_999, n_peak=999_999_999, a_peak=999_999_999)
            self.assertEqual(s.decide(rows)["verdict"], "PASS")
            rows[0][key] += 1
            self.assertEqual(s.decide(rows)["verdict"], "KILL", msg=key)
        rows = pairs()
        rows[0]["f_ns"] += 1
        rows[-1]["f_ns"] -= 1
        self.assertEqual(s.decide(rows)["verdict"], "PASS")
        rows[-1]["f_ns"] += 1
        rows[0]["lost"] = 0
        self.assertEqual(s.decide(rows)["verdict"], "KILL")
