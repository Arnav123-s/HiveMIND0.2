"""Preflight the frozen paired design without touching the held panels."""
import math
import unittest

import decision as d


def rows(gain=.05, before=0, after=0):
    out = []
    for seed in d.SEEDS:
        out.append(dict(seed=seed, arm="control", a_after_a=2., a_after_b=2.5, b_after_b=3.))
        out.append(dict(seed=seed, arm="k20", a_after_a=2.+before,
                        a_after_b=2.5+after, b_after_b=3.-gain))
    return out


class DecisionTests(unittest.TestCase):
    def test_power_against_noncentral_t(self):
        p = d.power()
        self.assertEqual(p["df"], 23)
        self.assertEqual(p["paired_sd"], .019)
        # scipy.stats.nct.sf(scipy.stats.t.ppf(.95,23),23,distance*sqrt(24)/.019)
        for key, expected in (("boundary_probability", .05),
                              ("pass_at_045", .9823766342539746),
                              ("kill_at_000", .9823766342539746),
                              ("pass_at_040", .8041481333963817),
                              ("kill_at_005", .8041481333963817),
                              ("each_guard_at_zero", .9996008186389511)):
            self.assertAlmostEqual(p[key], expected, places=12)
        self.assertGreater(p["joint_pass_lower_at_040_zero_a"], .80)
        self.assertAlmostEqual(p["half_width"], .006647008652135505)
        self.assertLess(2 * p["half_width"], .015)

    def test_order_balance_within_lanes_and_waves(self):
        waves = d.schedule()
        self.assertEqual(len(waves), 12)
        self.assertEqual([seed for wave in waves for seed, _ in wave], list(range(2001, 2025)))
        for wave in waves:
            self.assertCountEqual([order for _, order in wave], [("control", "k20"), ("k20", "control")])
        for lane in (0, 1):
            signs = [1 if wave[lane][1][0] == "control" else -1 for wave in waves]
            self.assertEqual(sum(signs), 0)
            self.assertEqual(sum(i * s for i, s in enumerate(signs)), 0)

    def test_exact_inequalities(self):
        for gain, expected in ((.030, "PASS"), (.015, "INCONCLUSIVE"),
                               (math.nextafter(.015, 0), "KILL")):
            sample = rows()
            for r in sample:
                scale = 2 if r["arm"] == "control" else 1
                # Exact 2x - x avoids cancellation near the registered lines.
                r.update(b_after_b=scale*gain, a_after_a=.02, a_after_b=(3-scale)*.02)
            self.assertEqual(d.decide(sample)["verdict"], expected)

    def test_seed_is_the_unit(self):
        sample = rows(.035)
        for i, r in enumerate(sample[::2]):
            r["b_after_b"] += .019 if i % 2 else -.019
        result = d.decide(reversed(sample))
        self.assertEqual(result["verdict"], "INCONCLUSIVE")
        self.assertAlmostEqual(result["gain"]["mean"], .035)
        self.assertAlmostEqual(result["gain"]["lower"], .035 - d.T95*.019/math.sqrt(23))
        self.assertAlmostEqual(result["gain"]["paired"][0], .016)

    def test_final_loss_and_excess_forgetting_are_separate_vetoes(self):
        for before, after in ((.1, .1), (-.1, 0)):
            verdict = d.decide(rows(before=before, after=after))["verdict"]
            self.assertEqual(verdict, "RETENTION_VETO")
        self.assertEqual(d.decide(rows(0, after=1))["verdict"], "KILL")

    def test_uncertain_retention_blocks_pass(self):
        sample = rows()
        for r in sample[1::4]:
            r["a_after_b"] += .04
        self.assertEqual(d.decide(sample)["verdict"], "INCONCLUSIVE")

    def test_reject_incomplete_duplicate_unknown_or_invalid_arms(self):
        for field, value in (("seed", 2003), ("seed", 101), ("arm", "other"),
                             ("a_after_a", math.inf), ("a_after_b", math.nan),
                             ("b_after_b", 0), ("b_after_b", True)):
            sample = rows()
            sample[0][field] = value
            with self.assertRaises(ValueError):
                d.decide(sample)
        with self.assertRaises(ValueError):
            d.decide(rows()[:-1])
