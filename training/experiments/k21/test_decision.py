"""Preflight the frozen paired design without touching the held panels."""
import math
import unittest

import decision as d


def rows(gain=.05, before=0, after=0):
    out = []
    for seed in d.SEEDS:
        out.append(dict(seed=seed, arm="control", a_after_a=2., a_after_b=2.5, b_after_b=3.))
        out.append(dict(seed=seed, arm="k21", a_after_a=2.+before,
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

    def test_seed_and_block_balance(self):
        plan = d.schedule()
        self.assertEqual([seed for seed, _ in plan], list(range(2101, 2125)))
        ct, tc = ("control", "k21"), ("k21", "control")
        self.assertEqual([order for _, order in plan], [ct, tc, tc, ct]*6)
        for _, order in plan:
            for count in (24, 20):  # Training blocks and timed forward blocks
                seq = [d.block_order(order, i) for i in range(count)]
                self.assertEqual(seq[0], order)
                self.assertEqual(seq.count(ct), count//2)
                self.assertEqual(seq.count(tc), count//2)
                self.assertEqual(sum(i if pair == ct else -i for i, pair in enumerate(seq)), 0)

    def test_exact_inequalities(self):
        for gain, expected in ((.030, "PASS"), (math.nextafter(.030, 0), "INCONCLUSIVE"),
                               (.015, "INCONCLUSIVE"),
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

    def test_retention_limit_is_inclusive(self):
        for cost, expected in ((.020, "PASS"), (math.nextafter(.020, 1), "RETENTION_VETO")):
            sample = rows()
            for r in sample:
                r["a_after_b"] = cost if r["arm"] == "control" else 2*cost
            result = d.decide(sample)
            self.assertEqual(result["final_penalty"]["lower"], cost)
            self.assertEqual(result["excess_forgetting"]["upper"], cost)
            self.assertEqual(result["verdict"], expected)

    def test_final_loss_and_excess_forgetting_are_separate_vetoes(self):
        for before, after in ((.1, .1), (-.1, .01)):
            result = d.decide(rows(before=before, after=after))
            self.assertTrue(result["excess_forgetting"]["enforced"])
            self.assertEqual(result["primary"], "PASS")
            self.assertEqual(result["verdict"], "RETENTION_VETO")
        self.assertEqual(d.decide(rows(0, after=1))["verdict"], "KILL")

    def test_dominant_or_tied_on_a(self):
        for after in (-.020, 0):
            result = d.decide(rows(before=-.050, after=after))
            f = result["excess_forgetting"]
            self.assertFalse(f["enforced"])
            self.assertAlmostEqual(f["lower"], after + .050)
            self.assertGreater(f["lower"], .020)
            self.assertEqual(result["verdict"], "PASS")

    def test_uncertain_retention_blocks_pass(self):
        for key in ("a_after_a", "a_after_b"):
            sample = rows(before=.01, after=.01)
            for r in sample[1::4]:
                r[key] += -.04 if key == "a_after_a" else .02
            result = d.decide(sample)
            self.assertTrue(result["excess_forgetting"]["enforced"])
            self.assertEqual(result["primary"], "PASS")
            self.assertEqual(result["verdict"], "INCONCLUSIVE")

    def test_reject_incomplete_duplicate_unknown_or_invalid_arms(self):
        for field, value in (("seed", 2103), ("seed", 101), ("arm", "other"),
                             ("a_after_a", math.inf), ("a_after_b", math.nan),
                             ("b_after_b", 0), ("b_after_b", True)):
            sample = rows()
            sample[0][field] = value
            with self.assertRaises(ValueError):
                d.decide(sample)
        with self.assertRaises(ValueError):
            d.decide(rows()[:-1])
        sample = rows()
        del sample[0]["a_after_a"]
        with self.assertRaises(ValueError):
            d.decide(sample)
