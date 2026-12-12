"""Live preflight via run.py PREFLIGHT. Synthetic rows exercise adjudication only."""
import hashlib
import io
import json
import math
import os
import sys
import time
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

import decision as d
from model import (END, STOP, PairedDown, mix, bpb, data, fingerprint, forward_time, memory,
                   initial_hash, restore, start, state, stock, update, verified_data)
from sources import sha
from test_protocol import Protocol

RESULTS = {}


def reference(_, inputs):
    """Native stock pre-hook, independent of PairedDown and mix."""
    z, = inputs
    a, b = z.unflatten(-1, (2, z.size(-1)//2)).unbind(-2)
    return torch.stack((a+b, a-b), -2).flatten(-2) * (2**-0.5)


class Checks(unittest.TestCase):
    def test_boundaries(self):
        streams, panels = data()
        corpus = verified_data()
        self.assertEqual((END, STOP), (408005, 424645))
        self.assertEqual(set(streams), {"A", "B"})
        self.assertFalse(corpus.receipt["D_used"] or corpus.receipt["emma_suffix_used"])
        RESULTS["archive_sha256"] = corpus.receipt["archive_sha256"]
        self.assertEqual(fingerprint(panels), d.PANELS)
        for role in ("A", "B"):
            raw = corpus.streams[role]
            stream = streams[role]
            digest = hashlib.sha256()
            for i in range(384):
                w = stream.next()
                self.assertEqual(bytes(w[:, 1:].byte().numpy()), raw[i*1024+1:(i+1)*1024+1])
                digest.update(w.numpy().tobytes())
            self.assertEqual(digest.hexdigest(), d.BATCHES[role])
            self.assertEqual((stream.pos, stream.passes), (393216, 0))
            self.assertLess(stream.pos, END)
            self.assertEqual(bytes(panels[role].byte().numpy()), raw[END:STOP])
            self.assertEqual(panels[role].shape, (256, 65))
            RESULTS[role + "_reserve_sha256"] = sha(raw[END:STOP])

    def test_corrupt_corpus(self):
        with self.assertRaisesRegex(ValueError, "archive"):
            verified_data(flip_archive_byte=0)

    def test_only_last_down_projection(self):
        base, ref = start(977)
        h = initial_hash(base, ref)
        m, tr = start(977, True)
        self.assertEqual(initial_hash(m, tr), h)
        self.assertEqual(sum(b.numel() for b in tr.bits), 3*12*64*64)
        self.assertTrue(all(b.dtype == torch.uint8 and (b <= 1).all() for b in tr.bits))
        self.assertEqual((m.heads, m.ctx), (4, 512))
        self.assertEqual(len(tr.layers), 12)
        self.assertIs(tr.layers[-1], m.blocks[-1].fc2)
        self.assertEqual([name for name, mod in m.named_modules() if isinstance(mod, PairedDown)],
                         ["blocks.2.fc2"])
        self.assertEqual(list(base.named_parameters())[0][0], "tok.weight")
        self.assertEqual(list(m.state_dict()), list(base.state_dict()))
        self.assertEqual(sum(p.numel() for p in m.parameters()),
                         sum(p.numel() for p in base.parameters()))
        for length in (1, 64, 512):
            x = torch.randint(256, (2, length))
            self.assertFalse(torch.equal(m(x), base(x)))
            self.assertTrue(torch.equal(m(x), m.hidden(x) @ m.tok.weight.T))
            self.assertTrue(torch.equal(m.next_piece(x), m(x)))
        with self.assertRaises(ValueError):
            m(torch.zeros(1, 513, dtype=torch.long))

    def test_switch_truth_table(self):
        # A real two-column binary projection with all four switch pairs.
        proj = PairedDown(stock.QLinear(2, 4))
        with torch.no_grad():
            proj.weight.copy_(torch.tensor([[-1., -1.], [1., 1.], [1., -1.], [-1., 1.]]))
        expected = torch.tensor([[-1., 1., 0., 0.], [0., 0., 1., -1.]]) * (2.**.5)
        self.assertTrue(torch.equal(proj(torch.eye(2)), expected))
        # Away from centering, the first feature leaks and equal bits still cancel b.
        with torch.no_grad():
            proj.weight.add_(.25)
        out = proj(torch.eye(2))
        self.assertTrue(out[0, 2:].gt(0).all())
        self.assertFalse(out[1, :2].any())

    def test_mixer_exact_and_local(self):
        for d in (64, 768):
            x = torch.randn(2, 7, 4*d)
            x0 = x.clone()
            actual = mix(x)
            self.assertTrue(torch.equal(actual, reference(None, (x,))))
            self.assertTrue(torch.equal(x, x0))
            self.assertTrue(torch.equal(mix(x.flip(1)), actual.flip(1)))
            impulse = torch.zeros_like(x)
            impulse[0, 1, 2*d+2] = 1.
            y = mix(impulse)
            self.assertEqual(y.nonzero().tolist(), [[0, 1, 2], [0, 1, 2*d+2]])
            self.assertEqual(y[0, 1, 2], -y[0, 1, 2*d+2])

    def test_full_mixer_backward_and_storage(self):
        # Full training shape. Noncontiguous incoming gradient and repeated
        # tile boundaries exercise the manual transpose, without mutating it.
        z = torch.randn(2, 512, 3072, requires_grad=True)
        before = z.detach().clone()
        dy = torch.randn(2, 3072, 512).transpose(1, 2)
        saved = dy.clone()
        y = mix(z)
        ref = reference(None, (z,))
        self.assertTrue(torch.equal(y, ref))
        self.assertEqual(y.untyped_storage().nbytes(), 12*d.MIB)
        self.assertEqual(len(y.grad_fn.saved_tensors), 0)
        dx, = torch.autograd.grad(y, z, dy)
        expected, = torch.autograd.grad(ref, z, dy)
        self.assertTrue(torch.equal(dx, expected))
        self.assertTrue(torch.equal(z, before) and torch.equal(dy, saved))

    def test_pair_backward(self):
        m, _ = start(977, True)
        layer = m.blocks[-1].fc2
        z = torch.randn(2, 64, 256, requires_grad=True)
        dy = torch.randn(2, 64, 64)
        actual = layer(z)
        expect = F.linear(reference(None, (z,)), layer.weight)
        self.assertTrue(torch.equal(actual, expect))
        args = (z, layer.weight)
        for a, b in zip(torch.autograd.grad(actual, args, dy),
                        torch.autograd.grad(expect, args, dy), strict=True):
            self.assertTrue(torch.equal(a, b) and a.isfinite().all() and a.any())

    def test_active_after_update(self):
        m, tr = start(977, True)
        w = data()[0]["A"].next()
        update(m, tr, w[:, :-1], w[:, 1:], 0)
        b = tr.bits[-1].float()
        self.assertTrue(torch.equal(tr.layers[-1].weight,
                                    tr.alpha[-1][:, None]*b + tr.beta[-1][:, None]))
        self.assertTrue(tr.layers[-1].weight.grad.abs().sum() > 0)
        stock_only, _ = start(977)
        stock_only.load_state_dict(m.state_dict(), strict=True)
        self.assertFalse(torch.equal(m(w[:, :-1]), stock_only(w[:, :-1])))
        stock_only.blocks[-1].fc2.register_forward_pre_hook(reference)
        self.assertTrue(torch.equal(m(w[:, :-1]), stock_only(w[:, :-1])))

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

    def compare_resume(self, treatment):
        torch.manual_seed(977)
        plain = stock.Tiny(3, 64)
        if treatment:
            plain.blocks[-1].fc2.register_forward_pre_hook(reference)
        ref = stock.BiVote(plain, seed=977, fast_sync=True, fast_ns3=True)
        m, tr = start(977, treatment)
        streams, _ = data()
        for i in range(30):
            w = streams["AB"[i//15]].next()
            x, y = w[:, :-1], w[:, 1:]
            if i % 2:
                # Same target count, exercise both registered context lengths.
                w = torch.cat((x.flatten(), y[-1, -1:]))
                x, y = w[:-1].view(2, 512), w[1:].view(2, 512)
            loss, _, ref.margin_scale = stock.chunked_margin_gated_loss(plain, x, y)
            ref.step(loss, done=i/768)
            expected = plain(x)
            expected_state = fingerprint(state(plain, ref))
            update(m, tr, x, y, i/768)
            if i == 14:
                buf = io.BytesIO()
                torch.save(state(m, tr), buf)
                buf.seek(0)
                m, tr = start(978, treatment)
                restore(m, tr, torch.load(buf, weights_only=True, map_location="cpu"))
            self.assertEqual(expected_state, fingerprint(state(m, tr)))
            self.assertTrue(torch.equal(expected, m(x)))
        RESULTS["on_step30" if treatment else "off_step30"] = fingerprint(state(m, tr))

    def test_off_and_resume(self):
        self.compare_resume(False)

    def test_on_and_resume(self):
        self.compare_resume(True)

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

    def test_schedule(self):
        # Trace the real arm loop and tape without training on a screen seed or
        # touching panel scores. Numeric updates are exercised separately.
        import model
        events = []
        batches = []

        def trace(m, tr, x, y, done):
            self.assertEqual(done, tr.step_n/768)
            self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))
            batches.append(tr.step_n)
            tr.step_n += 1

        def score(m, panel):
            events.append((len(batches), fingerprint(panel), len(m.blocks)))
            return 3.

        with patch.object(model, "update", trace), patch.object(model, "bpb", score), \
                patch.object(model, "forward_time", return_value=.2):
            row = model.arm(977, True, -1)
        self.assertEqual(row["batches"], d.BATCHES)
        self.assertEqual(row["panels"], d.PANELS)
        self.assertEqual(batches, list(range(768)))
        panels = data()[1]
        self.assertEqual(events, [(n, fingerprint(panels[k]), blocks) for n, k, blocks in
                                  ((384, "A", 3), (768, "A", 3), (768, "B", 3))])

    def test_small_costs(self):
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(torch.get_num_threads(), 1)
        self.assertTrue(torch.are_deterministic_algorithms_enabled())
        arms = [start(977), start(977, True)]
        train, _ = data()
        elapsed = {name: [0., 0.] for name in ("text", "forward")}
        for i in range(136):
            w = train["AB"[i//68]].next()
            x, y = w[:, :-1], w[:, 1:]
            for j in (i%2, 1-i%2):
                before = time.perf_counter()
                update(*arms[j], x, y, i/768)
                if i >= 8:
                    elapsed["text"][j] += time.perf_counter() - before
        for i in range(20):
            for j in (i%2, 1-i%2):
                elapsed["forward"][j] += forward_time(arms[j][0], x[:1])
        ratios = {name: b/a for name, (a, b) in elapsed.items()}
        RESULTS["small"] = dict(ratios=ratios, seconds=elapsed, **memory())
        print("small ratios", ratios, file=sys.stderr)
        for ratio in ratios.values():
            self.assertTrue(0 < ratio <= d.RATIO_CAP)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    names = sorted(test._testMethodName for group in suite for test in group)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped or result.testsRun != len(names):
        sys.exit(1)
    print(json.dumps(dict(tests=names, **RESULTS), allow_nan=False))
