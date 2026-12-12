"""K22 production-path checks on artificial data. No scored trajectory."""

import inspect
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from training.experiments import k14_contract as c
from training.experiments.k13 import engine
from training.experiments.k22 import audit, panels, worker
from training.experiments.k22.moments import Contrast, DECAY, solve, torch


def batch(seed):
    return random.Random(seed).randbytes(64 * 9)


def learned():
    m = Contrast()
    for seed in range(4):
        m.observe(batch(seed))
    return m


class Moments(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine.setup_cpu()

    def test_fixed_storage_under_repeated_updates(self):
        m = Contrast()
        self.assertFalse(hasattr(m, "__dict__"))
        ptrs = [t.data_ptr() for t in (*m.codes, m.sums, m.mass)]
        for i in range(128):
            m.observe(batch(i))
        self.assertEqual(ptrs, [t.data_ptr() for t in (*m.codes, m.sums, m.mass)])
        self.assertEqual(m.nbytes, 835344)
        # Exercise the limiting mass too, without a clock or an epoch reset.
        m.mass.copy_(torch.tensor([4096, 32]))
        m.observe(batch(11))
        self.assertEqual(m.mass.tolist(), [4096, 32])

    def test_binary_codes_and_feature_origin(self):
        state = random.getstate()
        m = Contrast()
        self.assertEqual(state, random.getstate())
        self.assertTrue(all(t.dtype == torch.int8 and t.abs().eq(1).all() for t in m.codes))
        x = torch.tensor([[2, 5], [9, 5]])
        z = m.features(x)
        a, b, d = m.codes
        self.assertTrue(z[..., 0].eq(1).all())
        self.assertTrue(z[:, 0, 64:].eq(0).all())
        self.assertTrue(torch.equal(z[..., 1:64], a[x]))
        self.assertTrue(torch.equal(z[0, 1, 64:], b[2] * d[5]))
        self.assertFalse(torch.equal(z[0, 1], z[1, 1]))

    def test_exact_joint_moments_and_decay(self):
        m = Contrast()
        row = bytes(range(9))
        m.observe(row * 64)
        x = m.features(torch.arange(8)[None])[0]
        self.assertTrue(torch.equal(m.sums[0, :, :128], x.T @ x / 8))
        self.assertTrue(torch.equal(m.sums[0, :, 129:137], x.T / 8))
        self.assertEqual(m.sums[0, 0, 128:].sum(), 1)
        self.assertTrue(m.fit().eq(0).all())
        m.observe(bytes([8]) * (64 * 9))
        for j, rho in enumerate(DECAY):
            self.assertEqual(m.mass[j], 1 + rho)
            self.assertEqual(m.sums[j, 0, 129], rho / 8)
            self.assertEqual(m.sums[j, 0, 136], 1 + rho / 8)

    def test_solver_equals_derivative_of_ridge_fit(self):
        m = learned()
        s, f = m.sums / m.mass[:, None, None]

        def fit(u):
            g, cxy = (u * s + (1 - u) * f).split((128, 256), dim=1)
            return torch.linalg.solve(g + 0.05 * torch.eye(128, dtype=torch.double), cxy)

        eps = 1e-4
        difference = (fit(0.5 + eps) - fit(0.5 - eps)) / (2 * eps)
        self.assertGreater(difference.abs().max(), 0)
        torch.testing.assert_close(m.fit(), difference, rtol=1e-6, atol=1e-10)

    def test_frequency_shift_explained_by_pooled_fit_cancels(self):
        a = torch.zeros(128, 384, dtype=torch.double)
        b = a.clone()
        a[0, 0], b[0, 0] = 1.5, 0.5
        a[0, 128], b[0, 128] = 1.55, 0.55
        self.assertLess(solve(a, b).abs().max(), 1e-12)
        a[0, 128] += 0.2
        self.assertGreater(solve(a, b)[0, 0], 0)

    def test_real_signal_direction_null_and_bound(self):
        m = Contrast()
        x = torch.ones((2, 8), dtype=torch.long)
        live = torch.zeros((2, 8, 256))
        self.assertTrue(torch.equal(m.predict(x, live, m.fit()), live))
        for byte in (1, 2):
            for _ in range(32):
                m.observe(bytes([1, byte] * 4 + [1]) * 64)
        z = m.predict(x, live, m.fit())
        self.assertTrue(z.abs().max() <= 0.6)
        self.assertGreater(z[0, 0, 1], z[0, 0, 2])

    def test_no_task_argument_or_replay_payload(self):
        m = Contrast()
        self.assertEqual(list(inspect.signature(m.observe).parameters), ["fresh"])
        self.assertEqual(list(inspect.signature(m.predict).parameters), ["x", "live_logits", "drift"])
        with self.assertRaises(ValueError):
            m.observe(batch(9) + bytes(4 * 9))

    def test_omission_matches_reweighted_fit(self):
        m = Contrast()
        a, b = Contrast(), Contrast()
        a.observe(batch(1))
        b.observe(batch(3))
        m.observe(batch(1))
        m.decay()
        m.observe(batch(3))
        for j, rho in enumerate(DECAY):
            self.assertEqual(m.mass[j], 1 + rho**2)
            self.assertTrue(torch.equal(m.sums[j], a.sums[j] * rho**2 + b.sums[j]))


class Attribution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine.setup_cpu()

    def test_future_bytes_and_other_windows_hidden(self):
        m, net = learned(), c.new_engine(101).model.eval()
        x = engine.as_windows(batch(7))[:3, :-1]
        d = m.fit()

        @torch.no_grad()
        def output(inputs):
            return m.predict(inputs, net(inputs), d)

        ref = output(x)
        for i in range(8):
            y = x.clone()
            y[0, i + 1:] ^= 255
            y[1:] ^= 255
            self.assertTrue(torch.equal(ref[0, :i+1], output(y)[0, :i+1]))

    def test_live_training_and_probe_purity(self):
        model, m = c.new_engine(101), learned()
        c.update(model, batch(1))
        fork = model.snapshot()
        before = worker.state(model, m)
        panels.evaluate(model, batch(2), m)
        self.assertEqual(before, worker.state(model, m))
        c.update(model, batch(3))
        m.observe(batch(3))
        after = model.digest()
        model.restore(fork)
        c.update(model, batch(3))
        self.assertEqual(after, model.digest())

    def test_quartet_exposure_and_ties(self):
        delta = torch.arange(256, dtype=torch.double)[None, None]
        live = torch.zeros_like(delta)
        sham = panels.rotate(live, delta)
        self.assertEqual(sham[0, 0, :5].tolist(), [1, 2, 3, 0, 5])
        live = (delta * 97) % 256
        order = live.argsort(descending=True)
        sham = panels.rotate(live, delta)
        self.assertTrue((delta != sham).all())
        def groups(t):
            return t.gather(-1, order).reshape(-1, 4).sort().values
        self.assertTrue(torch.equal(groups(delta), groups(sham)))

    def test_matched_reader_live_and_omission(self):
        model, m, omit = c.new_engine(202), learned(), Contrast()
        payload = batch(113)
        live = panels.evaluate(model, payload)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "z"
            with path.open("wb") as f:
                served = panels.evaluate(model, payload, m, f)
            receipt = panels.controls(payload, path, m, omit)
        scores = receipt["scores"]
        self.assertEqual(live["score"], scores["N"])
        self.assertEqual(scores["N"], scores["L"])
        self.assertEqual(scores["T"], served["score"])
        self.assertEqual(served["live_sha256"], receipt["hashes"]["live"])
        self.assertNotEqual(receipt["hashes"]["sham"], receipt["hashes"]["delta"])

    def test_sham_rejects_no_change_and_bad_spool(self):
        model, m = c.new_engine(202), learned()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "z"
            with path.open("wb") as f:
                panels.evaluate(model, batch(7), m, f)
            with self.assertRaisesRegex(ValueError, "degenerate"):
                panels.controls(batch(7), path, m, m)
            raw = path.read_bytes()
            for bad in (raw[:-1], raw + b"0"):
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    panels.controls(batch(7), path, m, Contrast())

    def test_six_omitted_masses_independent_clock(self):
        for key in audit.OLD:
            for rho in DECAY:
                total = 0.0
                for step, book in zip(c.STEPS, "ABCD"):
                    for _ in range(step):
                        total = rho * total + int(book != key[1])
                    if book == key[0]:
                        break
                self.assertAlmostEqual(total, audit.omitted_mass(key, rho), places=10)

    def test_pilot_cannot_read_real_candidate_panels(self):
        with patch.object(c, "source", side_effect=AssertionError):
            t = audit.payloads(None, 101, "T", True)
            self.assertEqual(t, audit.payloads(None, 101, "controls", True))
            self.assertEqual(len(set(t.values())), 4)
            with self.assertRaises(AssertionError):
                audit.payloads(None, 101, "T", False)

    def test_stream_order_and_seed_rotation(self):
        self.assertEqual(c.TASKS, ("austen-emma", "melville-moby_dick", "bible-kjv", "edgeworth-parents"))
        for i, seed in enumerate(c.SEEDS):
            self.assertEqual(audit.order(seed), [*("NFT" * 2)[i%3:i%3+3], "controls"])
        with self.assertRaises(ValueError):
            audit.check_workers({}, 101, True)

    def test_tiny_unscored_stream_and_reaudit(self):
        # Keep the full event order with tiny synthetic source and probes.
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, K13_ARCHIVE="unused"),
            patch.object(c, "source", return_value=batch(11)),
            patch.object(c, "STEPS", (17,) * 4),
            patch.object(c, "PANEL", 64),
            patch.object(audit.base, "LABELS", 512),
            patch.object(c, "TOTAL", 68),
            patch.object(worker.data, "draw_starts", return_value=list(range(64))),
        ):
            path = Path(tmp)
            worker.train(path, 101, "T", True)
            probes, costs = audit.check_training(path, 101, "T", "unused", True)
            self.assertEqual(set(probes), audit.stats.PANELS)
            self.assertGreater(costs["total"], costs["ns"])
            log = path / "T.jsonl"
            log.write_text(log.read_text().replace('"replay_rows":0', '"replay_rows":4', 1))
            with self.assertRaisesRegex(ValueError, "tape/dose"):
                audit.check_training(path, 101, "T", "unused", True)
