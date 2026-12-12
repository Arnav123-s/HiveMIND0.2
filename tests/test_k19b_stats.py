"""Adversarial checks for K19b's paired evidence and decision boundaries."""

import hashlib
import math
import unittest

from training.experiments.k19b import stats as s


def score(ids, bpb=3.0):
    raw = ids.to_bytes(s.LABELS // 8, "little")
    return {
        "correct_bits": raw.hex(),
        "prediction_sha256": hashlib.sha256(raw).hexdigest(),
        "n": s.LABELS,
        "top1": ids.bit_count() / s.LABELS,
        "bpb": bpb,
    }


def panels():
    one = score((1 << 2048) - 1)
    probes = {k: one for k in s.PANELS}
    probes["entry_A"] = score(0)
    for task in "BCD":
        probes["entry_" + task] = score(0, 3.25)
    return {arm: {k: probes[k] for k in s.required_panels(arm)} for arm in s.ARMS}


def costs():
    out = {
        arm: {"peak_bytes": 300_000_000, "train_ns": 100, "total_ns": 200, "read_ns": 100}
        for arm in s.ARMS
    }
    out["T"].update(peak_bytes=350_000_000, train_ns=125, total_ns=250, read_ns=120)
    return out


def pairs():
    return [
        {
            "seed": seed,
            "acquired": 2000,
            "lost": 60,
            "f_lost": 60,
            "effects": dict(s.LINES),
            "gains": [0.05] * 3,
            "costs": costs(),
        }
        for seed in s.SEEDS
    ]


class Measurements(unittest.TestCase):
    def test_fixed_cohort_and_rescues(self):
        p = panels()
        p["F"]["DA"] = score((1 << 1500) - 1)
        p["N"]["DA"] = score((1 << 1000) - 1)
        # Break 100 retained, restore 548 lost, add one outside the cohort.
        p["T"]["DA"] = score((1 << 2049) - (1 << 100))
        p["W"]["DA"] = score((1 << 1600) - 1)
        p["W2"]["DA"] = score((1 << 1200) - 1)
        row = s.summarize(101, p, costs())
        self.assertEqual((row["acquired"], row["lost"], row["f_lost"]), (2048, 1048, 548))
        self.assertEqual((row["recovered"]["T"], row["broken"]["T"]), (548, 100))
        self.assertEqual(row["gains"], [0.25] * 3)
        delta = row["effects"]
        self.assertEqual(delta["anchor_N"], 948 / 2048)
        self.assertEqual(delta["anchor_F"], 448 / 2048)
        self.assertEqual(delta["anchor_W"], 348 / 2048)
        self.assertEqual(delta["anchor_W2"], 748 / 2048)
        self.assertEqual(delta["old_F"], 449 / (s.LABELS * 3))

    def test_each_control_is_paired_and_books_are_weighted_equally(self):
        p = panels()
        for i, arm in enumerate(("N", "R", "F", "W", "W2", "S"), 1):
            for j, k in enumerate(("DA", "DB", "DC"), 1):
                p[arm][k] = score((1 << (2048 - i * j)) - 1)
        delta = s.effects(p)
        for i, arm in enumerate(("N", "R", "F", "W", "W2", "S"), 1):
            self.assertEqual(delta["old_" + arm], 2 * i / s.LABELS)

    def test_omit_and_sham_are_diagnostics(self):
        p = panels()
        before = s.effects(p)
        p["L"]["DA"] = score(0)
        p["H"]["DA"] = score((1 << 4096) - 1)
        row = s.summarize(101, p, costs())
        self.assertEqual(row["effects"], before)
        old = row["diagnostics"]["old_top1"]
        self.assertEqual(old["L"], {"DA": 2048 / s.LABELS})
        self.assertEqual(old["H"], {"DA": -2048 / s.LABELS})

    def test_worst_exit_and_weight_control_diagnostics(self):
        p = panels()
        p["T"]["BB"] = score((1 << 2000) - 1, 3.125)
        p["T"]["CC"] = score((1 << 1600) - 1, 2.625)
        p["W"]["DD"] = score((1 << 1750) - 1, 2.25)
        row = s.summarize(101, p, costs())
        self.assertEqual(row["effects"]["worst_current"], -448 / s.LABELS)
        self.assertEqual(row["effects"]["worst_bpb"], -0.125)
        current = row["diagnostics"]["plasticity"]
        self.assertEqual(current["W"]["DD"], {"top1": 298 / s.LABELS, "bpb": -0.75})
        for a in ("W", "W2", "S", "N"):
            self.assertEqual(set(current[a]), {"BB", "CC", "DD"})

    def test_pre_acquisition_success_and_late_only_success_excluded(self):
        p = panels()
        for arm in p:
            p[arm]["entry_A"] = score(1)
            p[arm]["early_A"] = score(3)
            p[arm]["AA"] = score(5)
        row = s.summarize(101, p, costs())
        self.assertEqual(row["acquired"], 0)
        self.assertIsNone(row["effects"]["anchor_F"])
        self.assertFalse(s.pilot_signal(row))

    def test_shared_prefix_hash_must_match(self):
        for arm, cell in (("T", "AA"), ("R", "BA"), ("F", "entry_C"), ("H", "entry_B")):
            p = panels()
            p[arm][cell] = dict(p[arm][cell], prediction_sha256="ff" * 32)
            with self.assertRaisesRegex(ValueError, "prefix drift"):
                s.effects(p)

    def test_coverage_and_finiteness(self):
        p = panels()
        for field, value in (("n", True), ("top1", 0.5), ("bpb", math.inf), ("correct_bits", "")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                p["W2"]["DC"] = dict(p["T"]["DC"], **{field: value})
                s.effects(p)
        del p["W2"]["DC"]
        with self.assertRaises(ValueError):
            s.effects(p)
        p["W2"]["DC"] = p["T"]["DC"]
        p["H"]["DB"] = p["T"]["DB"]
        with self.assertRaises(ValueError):
            s.effects(p)


class Decision(unittest.TestCase):
    def test_all_twelve_lines_binding(self):
        self.assertEqual(len(s.LINES), 12)
        self.assertEqual(s.SEEDS, tuple(101 * n for n in range(1, 13)))
        self.assertEqual(s.decide(pairs())["overall"], "PASS")
        for line, floor in s.LINES.items():
            rows = pairs()
            for row in rows:
                row["effects"][line] = floor - 0.001
            result = s.decide(rows)
            self.assertEqual(result["overall"], "KILL", line)
            self.assertEqual(result["retention"], "KILL" if line in s.RETENTION else "PASS")
            self.assertEqual(result["plasticity"], "KILL" if line in s.PLASTICITY else "PASS")

    def test_bonferroni_only_on_kill_tail(self):
        # Three paired SEs clear the IUT pass threshold but cannot kill.
        for shift, verdict in ((3, "PASS"), (-3, "INCONCLUSIVE"), (-4, "KILL")):
            rows = pairs()
            for i, row in enumerate(rows):
                row["effects"]["anchor_N"] += 0.001 * (shift + (-1) ** i * math.sqrt(11))
            result = s.decide(rows)
            self.assertEqual(result["overall"], verdict)
            b = result["bounds"]["anchor_N"]
            self.assertAlmostEqual(b["se"], 0.001)
            self.assertAlmostEqual(b["upper"] - b["mean"], 0.00360044671441335)
            self.assertAlmostEqual(b["mean"] - b["lower"], 0.00220098516009164)

    def test_relative_floor_is_unweighted_mean_per_baseline(self):
        for key in ("lost", "f_lost"):
            rows = pairs()
            rows[0][key] = 40
            self.assertEqual(s.decide(rows)["bounds"], {})
            rows[1].update(acquired=1000)
            rows[1][key] = 40   # exactly 3% mean, pooled rate below 3%
            self.assertEqual(s.decide(rows)["overall"], "PASS")
            rows[1][key] = 39
            self.assertEqual(s.decide(rows)["overall"], "INCONCLUSIVE")

    def test_absolute_floors_are_per_seed(self):
        for key in ("lost", "f_lost"):
            rows = pairs()
            rows[7].update(acquired=128, lost=32, f_lost=32)
            self.assertEqual(s.decide(rows)["overall"], "PASS")
            rows[7][key] = 31
            self.assertEqual(s.decide(rows)["overall"], "INCONCLUSIVE")

    def test_pilot_requires_both_arms_and_all_three_gains(self):
        row = pairs()[0]
        self.assertTrue(s.pilot_signal(row))
        for key in ("lost", "f_lost"):
            self.assertFalse(s.pilot_signal(dict(row, **{key: 59})))
            self.assertFalse(s.pilot_signal({k: v for k, v in row.items() if k != key}))
        for i in range(3):
            gains = list(row["gains"])
            gains[i] = 0.049
            self.assertFalse(s.pilot_signal(dict(row, gains=gains)))

    def test_invalid_evidence_preempts_all_lines(self):
        for bad in (
            {"acquired": 127},
            {"acquired": 32769},
            {"lost": 2001},
            {"f_lost": 0},
            {"seed": 303},
            {"seed": 101.0},
            {"gains": [0.05, 0.049, 0.1]},
            {"gains": [0.1, 0.2, math.nan]},
            {"effects": {}},
            {"effects": dict(s.LINES, anchor_N=math.inf)},
            {"effects": dict(s.LINES, old_F=1.1)},
        ):
            rows = pairs()
            rows[0].update(bad)
            rows[-1]["costs"]["T"]["peak_bytes"] = 1_000_000_000
            for row in rows[1:]:
                row["effects"]["anchor_F"] = -0.5
            result = s.decide(rows)
            self.assertEqual(result["bounds"], {}, bad)
            for key in ("overall", "cost", "retention", "plasticity"):
                self.assertEqual(result[key], "INCONCLUSIVE", bad)

    def test_only_full_ordered_pairs_after_audit(self):
        rows = pairs()
        rows[0]["costs"]["T"]["read_ns"] += 1
        self.assertEqual(s.decide(rows, valid=False)["overall"], "INCONCLUSIVE")
        for bad in (None, rows[::-1], rows[:-1], rows + [rows[0]], [None] * 12):
            self.assertEqual(s.decide(bad)["overall"], "INCONCLUSIVE")

    def test_integer_charge_boundaries_and_control_isolation(self):
        for field in ("train_ns", "total_ns", "read_ns"):
            rows = pairs()
            rows[0]["costs"]["T"][field] += 1
            result = s.decide(rows)
            self.assertEqual(result["cost"], "KILL")
            self.assertEqual(result["retention"], "PASS")
            rows[1]["costs"]["T"][field] -= 1
            rows[0]["costs"]["H"][field] += 50
            self.assertEqual(s.decide(rows)["cost"], "PASS")

    def test_per_worker_peak_caps(self):
        rows = pairs()
        rows[0]["costs"]["T"]["peak_bytes"] += 1
        self.assertEqual(s.decide(rows)["cost"], "KILL")
        for arm in ("T", "N", "H"):
            rows[0]["costs"][arm]["peak_bytes"] = 999_999_999
        self.assertEqual(s.decide(rows)["cost"], "PASS")
        rows[0]["costs"]["H"]["peak_bytes"] += 1
        self.assertEqual(s.decide(rows)["cost"], "KILL")

    def test_missing_control_meters_invalidate_even_a_cost_breach(self):
        for bad in (False, None, 0, math.nan, -5):
            rows = pairs()
            rows[0]["costs"]["L"]["train_ns"] = bad
            rows[1]["costs"]["T"]["read_ns"] += 1
            self.assertEqual(s.decide(rows)["cost"], "INCONCLUSIVE")
