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
from model import (END, STOP, blocks_zeroed_bpb, bpb, data, fingerprint, forward_time, memory,
                   initial_hash, restore, start, state, stock, update, verified_data)
from sources import sha
from test_protocol import Protocol

RESULTS = {}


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

    def test_only_embedding_is_untied(self):
        base, ref = start(977)
        h = initial_hash(base, ref)
        m, tr = start(977, True)
        self.assertEqual(initial_hash(m, tr), h)
        self.assertEqual(sum(b.numel() for b in tr.bits), 3*12*64*64)
        self.assertTrue(all(b.dtype == torch.uint8 and (b <= 1).all() for b in tr.bits))
        self.assertEqual((m.heads, m.ctx), (4, 512))
        self.assertEqual(sum(p.numel() for p in m.parameters()) -
                         sum(p.numel() for p in base.parameters()), 256*64)
        for length in (1, 64, 512):
            x = torch.randint(256, (2, length))
            self.assertTrue(torch.equal(base(x), m(x)))
            self.assertTrue(torch.equal(m.next_piece(x), m(x)))
        with self.assertRaises(ValueError):
            m(torch.zeros(1, 513, dtype=torch.long))
        with torch.no_grad():
            m.input_tok.weight[0, 0] += 1
        with self.assertRaises(ValueError):
            initial_hash(m, tr)

    def test_output_is_independent(self):
        m, tr = start(977, True)
        w = data()[0]["A"].next()
        update(m, tr, w[:, :-1], w[:, 1:], 0)
        inp, out = m.input_tok.weight, m.tok.weight
        self.assertFalse(torch.equal(inp, out))
        self.assertNotEqual(tr.opt.state[inp]["exp_avg"].data_ptr(),
                            tr.opt.state[out]["exp_avg"].data_ptr())
        with torch.no_grad():
            x = w[:, :-1]
            before, hidden = m(x), m.hidden(x)
            self.assertTrue(torch.equal(before, hidden @ out.T))
            out[10].zero_()
            after = m(x)
            self.assertTrue(torch.equal(m.hidden(x), hidden))
            self.assertTrue(before[..., 10].any())
            self.assertFalse(after[..., 10].any())
            self.assertTrue(torch.equal(before[..., :10], after[..., :10]))
            self.assertTrue(torch.equal(before[..., 11:], after[..., 11:]))

    def test_gradient_identity(self):
        # Probe a stock checkpoint on one fresh *training* batch. A diagnostic
        # of the constraint, with no threshold on conflict and no holdout read.
        m, tr = start(977)
        stream = data()[0]["A"]
        for i in range(128):
            w = stream.next()
            update(m, tr, w[:, :-1], w[:, 1:], i/768)
        w = stream.next()
        self.assertEqual(stream.pos, 132096)
        x, y = w[:, :-1], w[:, 1:]
        tied = stock.chunked_margin_gated_loss(m, x, y)[0]
        g, = torch.autograd.grad(tied, m.tok.weight)
        split, _ = start(977, True)
        split.load_state_dict(dict(m.state_dict(), **{"input_tok.weight": m.tok.weight}))
        loss = stock.chunked_margin_gated_loss(split, x, y)[0]
        a, b = torch.autograd.grad(loss, (split.input_tok.weight, split.tok.weight))
        self.assertTrue(torch.equal(loss, tied) and torch.equal(a+b, g))
        a, b = a.double(), b.double()
        RESULTS["gradient"] = dict(
            batch_sha256=sha(w.numpy().tobytes()), negative_rows=int(((a*b).sum(-1)<0).sum()),
            active_rows=int(a.any(-1).sum()), cosine=float((a*b).sum()/(a.norm()*b.norm())),
            reversed_mass=float(b[g*b<0].abs().sum()/b.abs().sum()))

    def test_causality(self):
        m, tr = start(977, True)
        w = data()[0]["A"].next()
        update(m, tr, w[:, :-1], w[:, 1:], 0)
        for length in (64, 512):
            x = torch.randint(256, (2, length))
            captured = []
            hook = m.input_tok.register_forward_hook(lambda module, args, out: captured.append(out))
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
            # Independent implementation. Use stock hidden(), redirect only
            # the lookup by a hook. All references to tok.weight stay intact.
            plain.input_tok = torch.nn.Embedding.from_pretrained(
                plain.tok.weight.detach().clone(), freeze=False)
            plain.tok.register_forward_hook(lambda _, args, out: plain.input_tok(*args))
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

    def test_blocks_zeroed_bpb(self):
        stream = data()[0]["A"]
        panel = torch.cat([stream.next() for _ in range(16)])
        for side in (False, True):
            m, tr = start(977, side)
            update(m, tr, panel[:16, :-1], panel[:16, 1:], 0.)
            before = fingerprint(state(m, tr))
            lookup = m.input_tok if side else m.tok
            with torch.no_grad():
                expected = math.fsum(F.cross_entropy(
                    (m.lnf(lookup(w[:, :-1])) @ m.tok.weight.T).flatten(0, 1),
                    w[:, 1:].reshape(-1)).item() for w in panel.split(16)) / (16 * math.log(2))
            blocks = m.blocks
            self.assertEqual(blocks_zeroed_bpb(m, panel), expected)
            self.assertIs(m.blocks, blocks)
            self.assertEqual(before, fingerprint(state(m, tr)))
            self.assertNotEqual(bpb(m, panel), expected)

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
                                  ((384, "A", 3), (768, "A", 3), (768, "B", 3), (768, "B", 0))])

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
