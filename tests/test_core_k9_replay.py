"""Pure-Python checks for the one opt-in K9 arm; no torch or GPU required."""
import copy
import random
import unittest

from training.experiments import core_k1 as k


class PlainReplayTest(unittest.TestCase):
    def make_rows(self, seed):
        p = k.windows()
        rng = random.Random(seed)

        def train(ws):
            return dict(windows=ws, pred=[bytes.fromhex(w)[-1] for w in ws],
                        correct=[1]*len(ws), loss=0.0)

        rows = [dict(seed=seed, phase="A", step=i,
                     train=train([rng.choice(p["A"]) for _ in range(k.M["batch"])]))
                for i in range(1,k.M["a_steps"]+1)]
        slots, replay_rng = k.replay_reservoir(rows, p, seed)
        self.assertEqual(len(slots), 4096)
        for i in range(1,k.M["b_steps"]+1):
            r = dict(seed=seed, phase="B", step=i,
                     train=train([rng.choice(p["B"]) for _ in range(k.M["batch"])]))
            if i % 16 == 0:
                r["replay"] = train(k.replay_batch(slots,replay_rng))
            rows.append(r)
        return rows, p

    def test_valid_and_reproducible(self):
        for seed in k.M["seeds"]:
            rows,p = self.make_rows(seed)
            self.assertEqual(k.validate_plain_replay(rows,p),25)

    def test_reject_wrong_cadence_provenance_and_ordinary_batch(self):
        rows,p = self.make_rows(101)
        bad = copy.deepcopy(rows)
        del bad[k.M["a_steps"]+15]["replay"]
        with self.assertRaisesRegex(RuntimeError,"cadence"):
            k.validate_plain_replay(bad,p)
        bad = copy.deepcopy(rows)
        bad[k.M["a_steps"]+15]["replay"]["windows"][0] = p["B"][0]
        with self.assertRaisesRegex(RuntimeError,"reservoir draw"):
            k.validate_plain_replay(bad,p)
        bad = copy.deepcopy(rows)
        bad[k.M["a_steps"]]["train"]["windows"][0] = p["A"][0]
        with self.assertRaisesRegex(RuntimeError,"ordinary batch"):
            k.validate_plain_replay(bad,p)

    def test_invalid_A_example(self):
        rows,p = self.make_rows(101)
        rows[0]["train"]["windows"][0] = p["B"][0]
        with self.assertRaisesRegex(RuntimeError,"unverified"):
            k.replay_reservoir(rows,p,101)

    def test_preset_comparison_and_censoring(self):
        seeds = [dict(seed=s, half_life_steps=104, right_censored=False,
                      final_retention=.33, horizon=400, extra_replay_updates=25)
                 for s in k.M["seeds"]]
        report = dict(seeds=seeds, half_life_mean=104, censored_count=0, verdict="PASS")
        c = k.compare_plain_replay(report)
        self.assertTrue(c["both_lines_met"])
        self.assertAlmostEqual(c["half_life_line"],103.33333333333333)
        self.assertAlmostEqual(c["baseline_final_retention_mean"],1/24)
        seeds[0].update(half_life_steps=None,right_censored=True)
        report.update(half_life_mean=None,censored_count=1)
        c = k.compare_plain_replay(report)
        self.assertIsNone(c["replay_half_life_mean"])
        self.assertEqual(c["replay_half_life_mean_lower_bound"],(397+104+104)/3)
        self.assertTrue(c["both_lines_met"])
        report["verdict"] = "FAIL"
        self.assertIsNone(k.compare_plain_replay(report)["both_lines_met"])


if __name__ == "__main__":
    unittest.main()
