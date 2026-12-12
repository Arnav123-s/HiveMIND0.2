"""Executable K16 design checks. No experiment seeds are scored."""

import json
import math
import random
import unittest

from training.experiments import k14_contract as c
from training.experiments import k16_contract as k
from training.experiments.k13 import engine as e

torch = e.torch


class Readout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        e.setup_cpu()

    def test_ring_and_eviction(self):
        rng = random.Random(1)
        history, expected = (), []
        for _ in range(64):
            frame = rng.randbytes(73728)
            expected = [frame] + expected[:2]
            history = k.advance(history, frame)
            self.assertEqual(list(k.frames(history)), expected)
            self.assertLessEqual(sum(map(len, history)), 221184)
        for bad in (history * 2, (frame[:-1],), (bytearray(frame),)):
            with self.assertRaises(ValueError):
                list(k.frames(bad))
        self.assertEqual(3 * k.PAGE + 2 * c.BYTES, 294912)

    def test_switch_only_and_null(self):
        m = c.new_engine(101)
        a = k.capture(m)
        self.assertEqual(a[:1], e.packed(m.switch_arrays()[0].ravel()[:8]))
        rng = random.Random(2)
        c.update(m, rng.randbytes(68 * 9))
        fork = m.snapshot()
        m.model.eval()
        before = m.digest()
        views = k.weights(m, (a,))
        x = e.as_windows(rng.randbytes(64 * 9))[:, :-1]
        out = k.read(m, x, views)
        self.assertTrue(torch.equal(out["F"], k.read(m, x, [])["S"]))
        self.assertEqual(before, m.digest())
        # A read must not change the very next synchronous update.
        batch = rng.randbytes(68 * 9)
        m.model.train()
        c.update(m, batch)
        after = m.digest()
        m.restore(fork)
        c.update(m, batch)
        self.assertEqual(m.digest(), after)
        m.restore(fork)
        m.model.eval()
        # Compare a disposable K13 installation to the functional override.
        tr = m.bi
        restored = []
        for i, key in enumerate(m.weight_keys):
            restored.append((views[0][key] > tr.beta[i][:, None]).numpy())
        self.assertEqual(e.installed_sha(restored), e.data.sha(a))
        aux = m.aux_digest()
        e.install_switches(m, restored)
        self.assertEqual(m.aux_digest(), aux)
        for layer, key in zip(tr.layers, m.weight_keys, strict=True):
            self.assertTrue(torch.equal(views[0][key], layer.weight))

    def test_sham_directions_and_rng(self):
        m = c.new_engine(202)
        m.model.eval()
        before, rng = m.digest(), random.Random(3)
        pages = (rng.randbytes(k.PAGE),)
        real = k.weights(m, pages)
        sham = k.weights(m, pages, sham=True)
        repeat = k.weights(m, pages, sham=True)
        for i, (key, live) in enumerate(zip(m.weight_keys, m.switch_arrays(), strict=True)):
            a, h = [(v[0][key] > m.bi.beta[i][:, None]).numpy() for v in (real, sham)]
            self.assertEqual(e.directions(live, a), e.directions(live, h))
            self.assertEqual(a.sum(), h.sum())
            self.assertFalse((a == h).all())
            self.assertTrue(torch.equal(repeat[0][key], sham[0][key]))
        x = e.as_windows(rng.randbytes(4 * 9))[:, :-1]
        scores = k.read(m, x, real, sham)
        self.assertEqual(scores.keys(), set("FSHU"))
        self.assertTrue(torch.equal(scores["S"], k.read(m, x, real)["S"]))
        self.assertEqual(m.digest(), before)

    def test_future_and_other_windows_hidden(self):
        m = c.new_engine(303)
        m.model.eval()
        rng = random.Random(4)
        views = k.weights(m, tuple(rng.randbytes(k.PAGE) for _ in range(3)))
        x = e.as_windows(rng.randbytes(4 * 9))[:, :-1]
        ref = k.read(m, x, views)["S"]
        for pos in range(8):
            changed = x.clone()
            changed[0, pos + 1 :] ^= 255
            changed[1:] ^= 255
            alt = k.read(m, changed, views)["S"]
            self.assertTrue(torch.equal(ref[0, : pos + 1], alt[0, : pos + 1]))

    def test_sequential_identity_and_bound(self):
        g = torch.Generator().manual_seed(5)
        x = torch.randint(0, 256, (4, 9), generator=g)
        lp = [
            torch.randn(4, 8, 256, generator=g, dtype=torch.double).log_softmax(-1)
            for _ in range(4)
        ]
        out = k.mix(lp, x[:, :-1])
        fixed = k.mix(lp, x[:, :-1], fixed=True)
        self.assertTrue(torch.equal(out[:, 0], fixed[:, 0]))
        self.assertFalse(torch.equal(out[:, 1:], fixed[:, 1:]))
        pi = torch.tensor([1 / 2, 1 / 6, 1 / 6, 1 / 6], dtype=torch.double)
        prefix = pi[:, None].expand(-1, len(x))
        score = torch.zeros(len(x), dtype=torch.double)
        for t in range(8):
            prob = torch.stack([p[:, t].exp() for p in lp])
            posterior = prefix / prefix.sum(0)
            torch.testing.assert_close(out[:, t].exp(), (prob * posterior[:, :, None]).sum(0))
            torch.testing.assert_close(fixed[:, t].exp(), (prob * pi[:, None, None]).sum(0))
            label = x[:, t + 1, None]
            prefix = prefix * prob.gather(2, label.expand(4, -1, -1)).squeeze(-1)
            score += out[:, t].gather(1, label).squeeze(1)
        torch.testing.assert_close(score, prefix.sum(0).log())
        self.assertTrue((score >= prefix[0].log() - 1e-12).all())
        lp[2][0, 0, 0] = math.nan
        with self.assertRaises(ValueError):
            k.mix(lp, x[:, :-1])


def rows():
    return [
        {
            "seed": s,
            "acquired": 128,
            "lost": 32,
            "f_lost": 32,
            "gains": [0.05] * 3,
            "s_ns": 120,
            "n_ns": 100,
            "s_read": 500,
            "n_read": 100,
            "s_peak": 400_000_000,
            "n_peak": 350_000_000,
            "a_peak": 900_000_000,
            "effects": k.LINES.copy(),
        }
        for s in c.SEEDS
    ]


def panel(value=0, bpb=3.0):
    return {
        "correct_bits": value.to_bytes(4096, "little").hex(),
        "n": 32768,
        "top1": value.bit_count() / 32768,
        "bpb": bpb,
        "prediction_sha256": "ab" * 32,
    }


class Decision(unittest.TestCase):
    def test_losses_net_rescue_and_six_cells(self):
        probes = {}
        for a in k.ARMS:
            p = {key: panel() for key in k.stats.CELLS}
            for t in "ABCD":
                p["entry_" + t] = panel()
                p["early_" + t] = panel()
            p["early_A"] = p["AA"] = panel(2**128 - 1)
            p["DA"] = panel(2**96 - 1)
            probes[a] = p
        # S regains 16 of F's losses and breaks eight other acquired predictions.
        probes["S"]["DA"] = panel(2**112 - 2**8)
        probes["H"]["DA"] = panel(2**100 - 1)
        probes["S"]["BB"] = panel(1, 3.1)
        probes["S"]["CB"] = panel(2**8192 - 1)
        result = k.pair(probes)
        self.assertEqual((result["acquired"], result["f_lost"]), (128, 32))
        fx = result["effects"]
        self.assertEqual(set(fx), set(k.LINES))
        self.assertEqual(fx["anchor_F"], 8 / 128)
        self.assertEqual(fx["rescue_H"], 12 / 32)
        self.assertAlmostEqual(fx["old_F"], 8 / (3 * 32768))
        self.assertEqual(fx["vs_R_CB"], 0.25)
        self.assertEqual(fx["current_B"], 1 / 32768)
        self.assertAlmostEqual(fx["plasticity_B"], -0.1)
        probes["F"]["DA"] = panel(2**128 - 1)
        self.assertEqual(k.pair(probes)["effects"], {})
        probes["S"]["AA"] = panel()
        with self.assertRaisesRegex(ValueError, "shared fork"):
            k.pair(probes)

    def test_all_lines_and_multiplicity(self):
        self.assertEqual(len(k.LINES), 20)
        self.assertEqual(k.decide(rows())[0], "PASS")
        for name in k.LINES:
            with self.subTest(name=name):
                trial = rows()
                for r in trial:
                    r["effects"][name] -= 0.001
                self.assertEqual(k.decide(trial)[0], "KILL")
                trial[0]["effects"][name] += 0.008
                verdict, bounds = k.decide(trial)
                self.assertEqual(verdict, "INCONCLUSIVE")
                lo, hi = bounds[name][1:]
                self.assertAlmostEqual(lo, k.LINES[name] - 0.0023646242516)
                self.assertAlmostEqual(hi, k.LINES[name] + 0.004594638202685227)

    def test_invalid_incomplete_and_cost_priority(self):
        for key, value in (
            ("seed", 202),
            ("lost", 31),
            ("f_lost", 129),
            ("acquired", 127),
            ("effects", {}),
            ("s_ns", None),
            ("n_read", 0),
            ("gains", [0.05, 0.04, 0.1]),
        ):
            trial = rows()
            trial[0][key] = value
            self.assertEqual(k.decide(trial)[0], "INCONCLUSIVE", key)
        trial = rows()
        trial[-1]["effects"]["anchor_N"] = math.nan
        self.assertEqual(k.decide(trial)[0], "INCONCLUSIVE")
        self.assertEqual(k.decide(rows()[:-1])[0], "INCONCLUSIVE")
        self.assertEqual(k.decide([], verified_breach=True)[0], "KILL")
        for key in ("s_ns", "s_read", "s_peak", "a_peak"):
            trial = rows()
            trial[0][key] += 10**8 if key == "a_peak" else 1
            self.assertEqual(k.decide(trial, valid=False)[0], "KILL", key)

    def test_counts_and_launch(self):
        self.assertEqual(
            k.COUNTS,
            {
                "u64": 8 * (400 + 336),
                "u68": 8 * 2 * 336,
                "plain": 8 * (4 + 2 * 14),
                "h1": 8 * 4,
                "h2": 8 * 5,
                "h3": 8 * 5,
                "boundary": 8 * (1 + 1 + 9 + 3),
                "worker": 8,
            },
        )
        self.assertEqual(k.panel_forwards(), 832)
        ref = json.loads((c.k.HERE / "K14_F_LOCAL_RECEIPT.json").read_text())["projection"]
        self.assertEqual(math.ceil(k.planning_estimate(ref, "cpu")), 4387)
        self.assertEqual(math.ceil(k.planning_estimate(ref, "wall")), 3506)
        self.assertAlmostEqual(k.project(1, dict.fromkeys(k.COUNTS, 1)), 1 + 1.1 * 11752)
        with self.assertRaises(ValueError):
            k.project(1, {})
        for cpu, wall, ram, passed, swap, ok in (
            (5340, 4140, 8999999999, True, 0, True),
            (5340.1, 1, 1, True, 0, False),
            (1, 4140.1, 1, True, 0, False),
            (1, 1, 9 * 10**9, True, 0, False),
            (1, 1, 1, False, 0, False),
            (1, 1, 1, True, 1, False),
        ):
            self.assertEqual(k.may_launch(cpu, wall, ram, passed=passed, swap=swap), ok)
