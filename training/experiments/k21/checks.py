"""Live optimizer checks and unscored, training-only protocol preflight."""
import hashlib
import io
import json
import math
import sys
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

import dynamics
import model
import oracle
import protocol as p
from model import (END, STOP, bpb, data, fingerprint, restore, start, state, stock, update,
                   verified_data)
from sources import sha
from test_decision import DecisionTests
from test_protocol import ProtocolTests

RESULTS = {}
# FP32 rounds each operation. The third gain is one ULP below a rounded literal 0.8.
THREE_GAINS = torch.tensor([1.2, 1., 0.7999999523162842])


class Checks(unittest.TestCase):
    def test_boundaries(self):
        streams, panels = data()
        corpus = verified_data()
        self.assertEqual((END, STOP), (408005, 424645))
        self.assertEqual(set(streams), {"A", "B"})
        self.assertFalse(corpus.receipt["D_used"] or corpus.receipt["emma_suffix_used"])
        RESULTS["archive_sha256"] = corpus.receipt["archive_sha256"]
        self.assertEqual(fingerprint(panels), p.PANELS)
        for role in ("A", "B"):
            raw = corpus.streams[role]
            stream = streams[role]
            digest = hashlib.sha256()
            for i in range(384):
                w = stream.next()
                self.assertEqual(bytes(w[:, 1:].byte().numpy()), raw[i*1024+1:(i+1)*1024+1])
                digest.update(w.numpy().tobytes())
            self.assertEqual(digest.hexdigest(), p.BATCHES[role])
            self.assertEqual((stream.pos, stream.passes), (393216, 0))
            self.assertLess(stream.pos, END)
            self.assertEqual(bytes(panels[role].byte().numpy()), raw[END:STOP])
            self.assertEqual(panels[role].shape, (256, 65))
            RESULTS[role + "_reserve_sha256"] = sha(raw[END:STOP])

    def test_corrupt_corpus(self):
        with self.assertRaisesRegex(ValueError, "archive"):
            verified_data(flip_archive_byte=0)

    def test_prices(self):
        a = torch.tensor([.5, 1., 2.])
        g = dynamics.gains(a, torch.ones_like(a))
        self.assertTrue(torch.equal(g, THREE_GAINS))
        self.assertTrue(torch.equal(a, torch.tensor([.5, 1., 2.])))
        a = torch.linspace(.05, 8., 3072)
        g = dynamics.gains(a, torch.ones_like(a))
        self.assertTrue((g > 1/3).all() and (g < 5/3).all())
        self.assertAlmostEqual(g.mean().item(), 1., places=6)
        self.assertTrue((g[1:] < g[:-1]).all())
        self.assertLess((g*a.square()).mean(), a.square().mean())

    def test_no_reclip_or_broadcast_leak(self):
        v = torch.tensor([[3., -3., 0.]]*3)
        expected = v * THREE_GAINS[:, None]
        addr = v.data_ptr()
        dynamics.redistribute(v, torch.tensor([.5, 1., 2.]), torch.ones(3))
        self.assertEqual(addr, v.data_ptr())
        self.assertTrue(torch.equal(v, expected))
        self.assertGreater(v.max(), 3.)

    def test_stock_probe(self):
        m, tr = start(977)
        stream = data()[0]["A"]
        for i in range(128):
            w = stream.next()
            update(m, tr, w[:, :-1], w[:, 1:], i/768)
        with torch.no_grad():
            r = torch.cat([a/a0 for a, a0 in zip(tr.alpha, tr.alpha_0)])
            g = torch.cat([dynamics.gains(a, a0) for a, a0 in zip(tr.alpha, tr.alpha_0)])
        self.assertEqual(g.numel(), 1728)
        self.assertTrue(g.min() < 1 < g.max())
        RESULTS["stock_step128"] = dict(relative_scale=[r.min().item(), r.max().item()],
                                         gain=[g.min().item(), g.max().item()],
                                         rows_over_ten_percent=int(((g-1).abs() > .1).sum()))

    def test_initial_and_first_step_exact(self):
        a, b = start(977), start(977, True)
        self.assertIs(type(a[1]), stock.BiVote)
        self.assertIs(type(b[0]), stock.Tiny)
        self.assertEqual(sum(t.numel() for t in b[1].bits), 147456)
        self.assertEqual(fingerprint(state(*a)), fingerprint(state(*b)))
        w = data()[0]["A"].next()
        for learner in a, b:
            update(*learner, w[:, :-1], w[:, 1:], 0)
        self.assertEqual(fingerprint(state(*a)), fingerprint(state(*b)))
        self.assertTrue(torch.equal(a[0](w[:, :-1]), b[0](w[:, :-1])))

    def test_crossings_and_saturation(self):
        m, tr = start(977, True)
        # Both signs at both rails, forcing flips and non-flips.
        tr.margin_scale = .35
        for layer, e, bits in zip(tr.layers, tr.evid, tr.bits, strict=True):
            layer.weight.grad = torch.randn_like(layer.weight)
            e[:, 0::2] = 127
            e[:, 1::2] = -127
            bits[::2].zero_()
            bits[1::2].fill_(1)
        tr.install()
        bits, evid, mult, flips, rng = oracle.predict(tr, .99)
        tr.finish(done=.99)
        self.assertEqual(fingerprint((bits, evid, mult, flips, rng)), fingerprint(
            (tr.bits, tr.evid, tr.eta_mult, tr.flips, tr.rng.get_state())))
        self.assertGreater(flips, 0)
        self.assertTrue(all(v == .85 for v in tr.eta_mult))
        self.assertTrue(all((v == 32).any() and (v == -32).any() for v in tr.evid))

    def compare_resume(self, treatment):
        plain, ref = start(977)
        m, tr = start(977, treatment)
        streams, _ = data()
        for i in range(30):
            w = streams["AB"[i//15]].next()
            x, y = w[:, :-1], w[:, 1:]
            if i % 2:
                flat = torch.cat((x.flatten(), y[-1, -1:]))
                x, y = flat[:-1].view(2, 512), flat[1:].view(2, 512)
            done = (i if i < 15 else 369+i)/768
            oracle.reference_step(plain, ref, x, y, done, treatment)
            update(m, tr, x, y, done)
            if i == 14:
                buf = io.BytesIO()
                torch.save(state(m, tr), buf)
                buf.seek(0)
                m, tr = start(978, treatment)
                restore(m, tr, torch.load(buf, weights_only=True, map_location="cpu"))
            self.assertEqual(fingerprint(state(plain, ref)), fingerprint(state(m, tr)), i)
            with torch.no_grad():
                self.assertTrue(torch.equal(plain(x).view(torch.int32), m(x).view(torch.int32)))
                for layer, a, bits, b in zip(tr.layers, tr.alpha, tr.bits, tr.beta, strict=True):
                    self.assertTrue(torch.equal(layer.weight, a[:, None]*bits.float() + b[:, None]))
        RESULTS["on" if treatment else "off"] = dict(state=fingerprint(state(m, tr)),
                                                      bits=fingerprint(tr.bits), flips=tr.flips)

    def test_off_and_resume(self):
        self.compare_resume(False)

    def test_on_and_resume(self):
        self.compare_resume(True)

    def test_deterministic_binary_updates(self):
        w = data()[0]["A"].next()
        digests = []
        for _ in range(2):
            m, tr = start(977, True)
            before = fingerprint(state(m, tr))
            for i in range(12):
                update(m, tr, w[:, :-1], w[:, 1:], i/768)
            digests.append(fingerprint(state(m, tr)))
            self.assertNotEqual(before, digests[-1])
            self.assertTrue(all((b <= 1).all() for b in tr.bits))
        self.assertEqual(*digests)

    def test_causality(self):
        m, tr = start(977, True)
        w = data()[0]["A"].next()
        update(m, tr, w[:, :-1], w[:, 1:], 0)
        for length in (64, 512):
            x = torch.randint(256, (2, length))
            captured = []
            hook = m.tok.register_forward_hook(lambda module, args, out: captured.append(out))
            baseline = m(x)
            hook.remove()
            with torch.no_grad():
                for t in range(1, length):
                    future = x.clone()
                    future[:, t:] ^= 255
                    changed = m(future)
                    self.assertTrue(torch.equal(baseline[:, :t], changed[:, :t]))
                    self.assertFalse(torch.equal(baseline[:, t], changed[:, t]))
                other = x.clone()
                other[1] ^= 255
                self.assertTrue(torch.equal(m(other)[0], baseline[0]))
                m(x.flip(1))
                self.assertTrue(torch.equal(m(x), baseline))
            cut = length//2
            derivative, = torch.autograd.grad(baseline[0, cut, 3], captured[0])
            self.assertGreater(derivative[0, :cut+1].abs().sum().item(), 0)
            self.assertFalse(derivative[0, cut+1:].any() or derivative[1:].any())

    def test_plain_bpb_no_update(self):
        # Same panel shape, training bytes only.
        stream = data()[0]["A"]
        panel = torch.cat([stream.next() for _ in range(16)])
        m, tr = start(977, True)
        before = fingerprint(state(m, tr))
        with torch.no_grad():
            expected = math.fsum(F.cross_entropy(m(w[:, :-1]).flatten(0, 1),
                                                 w[:, 1:].reshape(-1)).item()
                                 for w in panel.split(16)) / (16 * math.log(2))
        self.assertEqual(bpb(m, panel), expected)
        self.assertEqual(before, fingerprint(state(m, tr)))

    def test_registered_tape_and_score_calls(self):
        # Instrument the real loop with no updates or model evaluations on panels.
        import worker
        from decision import SEEDS
        calls = []
        def trace(m, tr, x, y, done):
            self.assertEqual(done, tr.step_n/768)
            self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))
            tr.step_n += 1
        def score(m, panel):
            calls.append((len(events), fingerprint(panel)))
            return 3.
        events = []
        with patch.object(model, "update", trace), patch.object(model, "bpb", score), \
                patch.object(stock.Tiny, "forward", return_value=None):
            row = worker.learn(SEEDS[0], "k21", False, events.append, lambda block: None)
        panels = data()[1]
        self.assertEqual(row["steps"], 768)
        self.assertEqual(row["batches"], p.BATCHES)
        self.assertEqual(calls, [(n, fingerprint(panels[k])) for n, k in
                                 ((13, "A"), (26, "A"), (26, "B"))])


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    names = sorted(test._testMethodName for group in suite for test in group)
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    if not outcome.wasSuccessful() or outcome.skipped or outcome.testsRun != len(names):
        sys.exit(1)
    print(json.dumps(dict(tests=names, passed=outcome.testsRun, skipped=0, **RESULTS), allow_nan=False))
