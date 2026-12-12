"""K22 inference tests use artificial bitsets and complete paired records."""

import math
import unittest

from training.experiments.k22 import stats as s


def score(mask=0, bpb=3.0):
    return {
        "n": 32768,
        "top1": mask.bit_count() / 32768,
        "bpb": bpb,
        "correct_bits": mask.to_bytes(4096, "little").hex(),
        "prediction_sha256": "ab" * 32,
    }


def panels():
    probes = {}
    for arm in "NFTLH":
        keys = s.PANELS if arm in "NFT" else s.OLD_CELLS
        p = {k: score() for k in keys}
        if arm in "NFT":
            # Exclude IDs already known and those correct only at one checkpoint.
            p["entry_A"] = score(1 << 128)
            p["early_A"] = score((1 << 129) - 1 + (1 << 130))
            p["AA"] = score((1 << 130) - 1)
            for b in "BCD":
                p["entry_" + b] = score(bpb=3.25)
        p["DA"] = score((1 << 96) - 1)
        probes[arm] = p
    return probes


def pairs():
    return [
        {
            "seed": seed, "acquired": 128, "lost": 32, "f_lost": 32,
            "n_peak": 400_000_000, "t_peak": 450_000_000,
            "n_ns": 100, "t_ns": 125, "n_total": 200, "t_total": 250,
            "n_read": 100, "t_read": 200, "gains": [0.05] * 3,
            "effects": {k: (0.001 if k in s.STRICT else v) for k, v in s.LINES.items()},
        }
        for seed in s.SEEDS
    ]


class Evidence(unittest.TestCase):
    def test_cohort_net_rescue_and_all_contrasts(self):
        p = panels()
        p["T"]["DA"] = score((1 << 112) - (1 << 8) + (1 << 130))
        p["L"]["DA"] = score((1 << 99) - 1)
        p["H"]["DA"] = score((1 << 100) - 1)
        p["F"]["DA"] = score((1 << 95) - 1)
        p["T"]["DC"] = score(63)
        p["T"]["BB"] = score(3, 3.125)
        p["T"]["CB"] = score((1 << 2048) - 1)  # intermediate cells cannot enter old
        row = s.pair(p)
        counts = [row[k] for k in ("acquired", "lost", "f_lost")]
        self.assertEqual(counts, [128, 32, 33])
        self.assertEqual(row["gains"], [0.25] * 3)
        self.assertEqual(row["recovered"], dict(N=0, F=0, T=16, L=3, H=4))
        self.assertEqual(row["broken"], dict(N=0, F=1, T=8, L=0, H=0))
        fx = row["effects"]
        self.assertEqual(fx.keys(), s.LINES.keys())
        self.assertEqual(fx["anchor_N"], 8 / 128)
        self.assertEqual(fx["anchor_F"], 9 / 128)
        self.assertEqual(fx["anchor_L"], 5 / 128)
        self.assertEqual(fx["old_N"], 15 / (3 * 32768))
        self.assertEqual(fx["old_F"], 16 / (3 * 32768))
        self.assertEqual(fx["vs_H_DA"], 5 / 32768)
        self.assertEqual(fx["vs_L_DA"], 6 / 32768)
        self.assertEqual(fx["current_B"], 2 / 32768)
        self.assertEqual(fx["plasticity_B"], -0.125)

    def test_bad_scores_and_missing_old_cells(self):
        for key, bad in (
            ("n", 1), ("bpb", math.nan), ("bpb", -1), ("prediction_sha256", "ab"),
            ("correct_bits", ""), ("top1", 0.5), ("top1", False),
        ):
            p = panels()
            p["H"]["BA"][key] = bad
            with self.assertRaises(ValueError):
                s.pair(p)
        for arm in "NFTLH":
            p = panels()
            del p[arm]["CB"]
            with self.assertRaises(ValueError):
                s.pair(p)

    def test_no_treatment_selected_cohort_or_pilot_effects(self):
        p = panels()
        p["T"]["AA"] = score()
        self.assertEqual(s.pair(p)["acquired"], 128)
        p["T"]["entry_A"] = score(7)
        with self.assertRaises(ValueError):
            s.pair(p)
        pilot = s.pair(p, pilot=True)
        self.assertEqual(pilot["effects"], {})
        self.assertNotIn("recovered", pilot)
        self.assertNotIn("broken", pilot)

    def test_shared_scores_and_empty_cohort(self):
        for key in ("entry_A", "early_A", "AA", "entry_B"):
            for field, value in (("bpb", 8), ("prediction_sha256", "ff" * 32)):
                p = panels()
                p["F"][key][field] = value
                with self.assertRaises(ValueError):
                    s.pair(p, pilot=True)
        p = panels()
        p["N"]["early_A"] = p["F"]["early_A"] = score()
        self.assertEqual(s.pair(p)["effects"], {})


class Decision(unittest.TestCase):
    def test_kill_tail_alone_is_corrected(self):
        # Substitute t = sqrt(7) tan(x). The t7 density is proportional to cos(x)^6.
        def tail(t):
            x = math.atan(t / math.sqrt(7))
            area = 10 * x + 7.5 * math.sin(2 * x)
            area += 1.5 * math.sin(4 * x) + math.sin(6 * x) / 6
            return 0.5 - area / (10 * math.pi)

        self.assertEqual(len(s.LINES), 20)
        self.assertAlmostEqual(tail(s.LOWER_T), 0.025, places=11)
        self.assertAlmostEqual(tail(s.UPPER_T), 0.025 / 20, places=13)
        trial = pairs()
        trial[0]["effects"]["old_N"] += 0.008
        report = s.decide(trial)
        self.assertEqual(report["overall"], "INCONCLUSIVE")
        b = report["bounds"]["old_N"]
        self.assertAlmostEqual(b["mean"], 0.006)
        self.assertAlmostEqual(b["lower"], 0.006 - 0.001 * s.LOWER_T)
        self.assertAlmostEqual(b["upper"], 0.006 + 0.001 * s.UPPER_T)

    def test_every_line_can_kill_independently(self):
        self.assertEqual(s.decide(pairs())["overall"], "PASS")
        for name, floor in s.LINES.items():
            trial = pairs()
            for row in trial:
                row["effects"][name] = floor - 0.0001
            report = s.decide(trial)
            self.assertEqual(report["overall"], "KILL", name)
            retention = name in s.RETENTION
            self.assertEqual(report["retention"], "KILL" if retention else "PASS")
            self.assertEqual(report["plasticity"], "PASS" if retention else "KILL")

    def test_omission_ties_cannot_pass_or_kill(self):
        self.assertEqual(s.STRICT, {"vs_L_DA", "vs_L_DB", "vs_L_DC"})
        for name in s.STRICT:
            trial = pairs()
            for row in trial:
                row["effects"][name] = 0.0
            self.assertEqual(s.decide(trial)["overall"], "INCONCLUSIVE")

    def test_relative_and_absolute_floors_per_control(self):
        for k in ("lost", "f_lost"):
            trial = pairs()
            trial[-1].update(acquired=1100, lost=33, f_lost=33)
            self.assertEqual(s.decide(trial)["overall"], "PASS")
            trial[-1][k] = 32
            self.assertEqual(s.decide(trial)["overall"], "INCONCLUSIVE")
            trial[-1].update(acquired=128)
            trial[-1][k] = 31
            self.assertEqual(s.decide(trial)["overall"], "INCONCLUSIVE")

    def test_invalidity_precedes_cost_and_effects(self):
        trial = pairs()
        trial[0].update(n_ns=1, n_peak=1, n_read=1)
        trial[0]["effects"]["anchor_N"] = -0.5
        self.assertEqual(s.decide(trial)["overall"], "KILL")
        for change in (
            {"effects": {}}, {"effects": dict(s.LINES, old_N=math.nan)},
            {"effects": dict(s.LINES, anchor_F=1.1)}, {"acquired": 127},
            {"acquired": 32769}, {"lost": 129}, {"f_lost": 0},
            {"t_total": 125}, {"gains": [0.1] * 2}, {"gains": [0.1, 0.1, math.inf]},
            *({k: 0} for k in s.METERS), *({k: True} for k in s.METERS),
        ):
            bad = [*trial[:-1], dict(trial[-1], **change)]
            report = s.decide(bad)
            self.assertEqual(report["bounds"], {})
            for key in ("overall", "retention", "plasticity", "cost"):
                self.assertEqual(report[key], "INCONCLUSIVE", change)
        for j, row in enumerate(trial):
            row["effects"]["plasticity_B"] = (-1) ** j * 1.7e308
        self.assertEqual(s.decide(trial)["overall"], "INCONCLUSIVE")

    def test_complete_ordered_audited_seeds(self):
        trial = pairs()
        trial[0]["t_peak"] = 10**9
        for rows in (None, trial[:-1], trial * 2, trial[::-1], [*trial[:-1], trial[0]]):
            self.assertEqual(s.decide(rows)["overall"], "INCONCLUSIVE")
        for valid in (False, None, 1):
            self.assertEqual(s.decide(trial, valid=valid)["overall"], "INCONCLUSIVE")

    def test_n_gain_is_a_separate_mean_on_each_book(self):
        for j in range(3):
            trial = pairs()
            trial[0]["gains"][j] = 0.04
            self.assertEqual(s.decide(trial)["overall"], "INCONCLUSIVE")
            trial[1]["gains"][j] = 0.06
            self.assertEqual(s.decide(trial)["overall"], "PASS")

    def test_integer_sums_and_peak_bounds(self):
        for k in ("t_total", "t_ns", "t_read"):
            trial = pairs()
            trial[0][k] += 1
            report = s.decide(trial)
            self.assertEqual(report["overall"], "KILL")
            self.assertEqual(report["retention"], "PASS")
            trial[1][k] -= 1
            self.assertEqual(s.decide(trial)["overall"], "PASS")
        for n, t in ((400_000_000, 450_000_001), (999_999_999, 10**9)):
            trial = pairs()
            trial[0].update(n_peak=n, t_peak=t)
            self.assertEqual(s.decide(trial)["cost"], "KILL")
