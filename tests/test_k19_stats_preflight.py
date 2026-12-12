"""Adversarial checks for the frozen K19 statistical contract."""

import hashlib
import math
import unittest

from training.experiments.k19 import stats as s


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
            "effects": {k: v + (0.001 if k in s.STRICT else 0.0) for k, v in s.LINES.items()},
            "gains": [0.05] * 3,
            "costs": costs(),
        }
        for seed in s.SEEDS
    ]


class Measurements(unittest.TestCase):
    def test_id_cohort_and_direction(self):
        p = panels()
        p["F"]["DA"] = score((1 << 1500) - 1)
        p["N"]["DA"] = score((1 << 1000) - 1)
        # T breaks IDs 0..99, recovers IDs 1500..2047, and
        # also hits ID 2048, which was never in the acquired cohort.
        p["T"]["DA"] = score((1 << 2049) - (1 << 100))
        p["T"]["BB"] = score((1 << 2000) - 1, 3.125)
        row = s.summarize(101, p, costs())
        self.assertEqual((row["acquired"], row["lost"], row["f_lost"]), (2048, 1048, 548))
        self.assertEqual(set(row["recovered"]), {*"NRFWT", "LA", "HA"})
        self.assertEqual((row["recovered"]["T"], row["broken"]["T"]), (548, 100))
        self.assertEqual(row["gains"], [0.25] * 3)
        delta = row["effects"]
        self.assertEqual(delta["anchor_N"], 948 / 2048)
        self.assertEqual(delta["anchor_F"], 448 / 2048)
        self.assertEqual(delta["old_F"], 449 / (s.LABELS * 3))
        self.assertEqual(delta["current_B"], -48 / s.LABELS)
        self.assertEqual(delta["plasticity_B"], -0.125)

    def test_controls_use_their_own_target(self):
        p = panels()
        for i, cell in enumerate(("DA", "DB", "DC"), 1):
            for j, arm in enumerate(("L" + cell[1], "H" + cell[1], "W"), 1):
                p[arm][cell] = score((1 << (2048 - 10 * i - j)) - 1)
        delta = s.effects(p)
        for i, cell in enumerate(("DA", "DB", "DC"), 1):
            for j, arm in enumerate("LHW", 1):
                self.assertEqual(delta[f"vs_{arm}_{cell}"], (10 * i + j) / s.LABELS)

    def test_shared_prefix_hash_must_match(self):
        for arm, cell in (("T", "AA"), ("R", "BA"), ("HB", "entry_B"), ("LC", "AA")):
            p = panels()
            p[arm][cell] = dict(p[arm][cell], prediction_sha256="ff" * 32)
            with self.assertRaisesRegex(ValueError, "prefix drift"):
                s.effects(p)

    def test_full_coverage_and_finiteness(self):
        p = panels()
        for field, value in (
            ("n", True),
            ("top1", 0.5),
            ("bpb", math.inf),
            ("correct_bits", ""),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                p["HC"]["DC"] = dict(p["T"]["DC"], **{field: value})
                s.effects(p)
        del p["HC"]["DC"]
        with self.assertRaises(ValueError):
            s.effects(p)
        p["HC"]["DC"] = p["T"]["DC"]
        p["HC"]["DB"] = p["T"]["DB"]
        with self.assertRaises(ValueError):
            s.effects(p)


class Decision(unittest.TestCase):
    def test_all_27_lines_binding(self):
        self.assertEqual(len(s.LINES), 27)
        self.assertEqual(s.decide(pairs())["overall"], "PASS")
        for line, floor in s.LINES.items():
            rows = pairs()
            for row in rows:
                row["effects"][line] = floor - 0.001
            result = s.decide(rows)
            self.assertEqual(result["overall"], "KILL", line)
            self.assertEqual(result["retention"], "KILL" if line in s.RETENTION else "PASS")
            self.assertEqual(result["plasticity"], "KILL" if line in s.PLASTICITY else "PASS")

    def test_exact_omission_tie_is_not_a_pass(self):
        for cell in ("DA", "DB", "DC"):
            rows = pairs()
            for row in rows:
                row["effects"]["vs_L_" + cell] = 0.0
            self.assertEqual(s.decide(rows)["retention"], "INCONCLUSIVE")

    def test_symmetric_bonferroni_on_seed_differences(self):
        # A difference of three SE would clear an uncorrected tail in either direction.
        for sign in (-1, 1):
            rows = pairs()
            for i, row in enumerate(rows):
                row["effects"]["anchor_N"] += 0.001 * (3 * sign + (-1) ** i * math.sqrt(7))
            result = s.decide(rows)
            self.assertEqual(result["overall"], "INCONCLUSIVE")
            b = result["bounds"]["anchor_N"]
            self.assertAlmostEqual(b["se"], 0.001)
            self.assertAlmostEqual(b["upper"] - b["mean"], 0.00485210058904)
            self.assertAlmostEqual(b["mean"] - b["lower"], 0.00485210058904)

    def test_relative_floor_is_per_seed_and_per_baseline(self):
        for key in ("lost", "f_lost"):
            rows = pairs()
            rows[7][key] = 59
            self.assertEqual(s.decide(rows)["bounds"], {})
            rows[7].update(acquired=128, lost=32, f_lost=32)
            self.assertEqual(s.decide(rows)["overall"], "PASS")
            rows[7][key] = 31
            self.assertEqual(s.decide(rows)["overall"], "INCONCLUSIVE")

    def test_invalid_evidence_preempts_all_cost_and_scientific_lines(self):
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
        for bad in (None, rows[::-1], rows[:-1], rows + [rows[0]], [None] * 8):
            self.assertEqual(s.decide(bad)["overall"], "INCONCLUSIVE")

    def test_integer_charge_boundaries_and_control_isolation(self):
        for field in ("train_ns", "total_ns", "read_ns"):
            rows = pairs()
            rows[0]["costs"]["T"][field] += 1
            result = s.decide(rows)
            self.assertEqual(result["cost"], "KILL")
            self.assertEqual(result["retention"], "PASS")
            rows[1]["costs"]["T"][field] -= 1
            rows[0]["costs"]["HA"][field] += 50
            self.assertEqual(s.decide(rows)["cost"], "PASS")

    def test_per_worker_peak_caps(self):
        rows = pairs()
        rows[0]["costs"]["T"]["peak_bytes"] += 1
        self.assertEqual(s.decide(rows)["cost"], "KILL")
        for arm in ("T", "N", "HC"):
            rows[0]["costs"][arm]["peak_bytes"] = 999_999_999
        self.assertEqual(s.decide(rows)["cost"], "PASS")
        rows[0]["costs"]["T"]["peak_bytes"] += 1
        self.assertEqual(s.decide(rows)["cost"], "KILL")

    def test_missing_control_meters_invalidate_even_a_cost_breach(self):
        for bad in (False, None, 0, math.nan, -5):
            rows = pairs()
            rows[0]["costs"]["LB"]["train_ns"] = bad
            rows[1]["costs"]["T"]["read_ns"] += 1
            self.assertEqual(s.decide(rows)["cost"], "INCONCLUSIVE")
