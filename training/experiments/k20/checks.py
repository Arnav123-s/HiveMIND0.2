"""Live unscored tests. Accessed through run.py PREFLIGHT."""
import copy
import hashlib
import io
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import run
import time
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

import decision as d
import protocol as p
from model import (END, STOP, bpb, data, fingerprint, memory, restore, start,
                   state, stock, update, verified_data)
from suffix import apply, reference

RESULTS = {}


def fixture():
    return [dict(meta, pilot=False, steps=768, initial=str(meta["seed"]).zfill(64),
                 panels=p.PANELS, batches=p.BATCHES, peak_bytes=10**8, swap_bytes=0, wall_s=61,
                 a_after_a=3., a_after_b=3., b_after_b=2.5-.05*(meta["arm"] == "k20"),
                 affinity=[meta["core"]], started_s=idx*65, ended_s=idx*65+61,
                 loop_s=31., seconds=dict(text=30., forward=.25))
            for idx, slot in enumerate(p.slots(d.schedule(), [4, 6])) for meta in slot]


class Checks(unittest.TestCase):
    def test_tapes_and_holdout(self):
        streams, panels = data()
        corpus = verified_data()
        self.assertEqual((END, STOP), (408005, 457253))
        self.assertFalse(corpus.receipt["D_used"] or corpus.receipt["emma_suffix_used"])
        RESULTS["archive_sha256"] = corpus.receipt["archive_sha256"]
        self.assertEqual(fingerprint(panels), p.PANELS)
        for role in ("A", "B"):
            raw, stream = corpus.streams[role], streams[role]
            digest = hashlib.sha256()
            for i in range(384):
                w = stream.next()
                self.assertEqual(w.shape, (2, 513))
                self.assertEqual(bytes(w[:, 1:].byte().numpy()), raw[i*1024+1:(i+1)*1024+1])
                digest.update(w.numpy().tobytes())
                if i == 95:
                    self.assertEqual(digest.hexdigest(), p.PILOT_BATCHES[role])
            self.assertEqual(digest.hexdigest(), p.BATCHES[role])
            self.assertEqual((stream.pos, stream.passes), (393216, 0))
            self.assertEqual(END-stream.pos-1, 14788)
            self.assertEqual(bytes(panels[role].byte().numpy()), raw[END:STOP])
            self.assertEqual(panels[role].shape, (96, 513))

    def test_corrupt_corpus(self):
        with self.assertRaisesRegex(ValueError, "archive"):
            verified_data(flip_archive_byte=0)

    def test_distance_and_real_long_span(self):
        # Unique trigrams with candidate at precisely the cutoff, either side,
        # and at the greatest possible source distance for a trigram.
        for distance in (127, 128, 129, 509):
            x = torch.full((1, 512), 19)
            x[0, :4] = torch.tensor([1, 2, 3, 255])
            x[0, distance:distance+3] = x[0, :3]
            y = apply(x, torch.zeros(1, 512, 256))
            self.assertEqual(y[0, distance+2, 255].item(), .5 if distance >= 128 else 0)
            x[0, 3] = 17
            z = apply(x, torch.zeros_like(y))
            self.assertEqual(z[0, distance+2, 17].item(), .5 if distance >= 128 else 0)

    def test_nearest_tie_longer_first_and_cap(self):
        x = torch.full((1, 512), 11)
        x[0, :9] = torch.arange(9)
        x[0, 50:59] = torch.arange(9)
        x[0, 58] = 39
        x[0, -8:] = torch.arange(8)
        y = apply(x, torch.zeros(1, 512, 256))
        self.assertEqual(y[0, -1, 39].item(), 3.)
        x[0, 50] = 9
        z = apply(x, torch.zeros_like(y))
        self.assertEqual(z[0, -1, 8].item(), 3.)

    def test_native_oracle_and_all_incremental_offsets(self):
        x = torch.cat((data()[0]["B"].next()[:, :-1], torch.full((1, 512), 255)))
        y = torch.randn(3, 512, 256)
        expected = reference(x, y.clone())
        self.assertTrue(torch.equal(expected, apply(x, y.clone())))
        for i in range(512):
            step = apply(x[:, :i+1], y[:, i:i+1].clone(), i)
            self.assertTrue(torch.equal(step, expected[:, i:i+1]))
        self.assertTrue(torch.equal(expected[:, :130], y[:, :130]))
        self.assertFalse(torch.equal(expected[:, 130:], y[:, 130:]))

    def test_shape_and_overflow(self):
        m, _ = start(101, True)
        with self.assertRaises(ValueError):
            m(torch.zeros(1, 513, dtype=torch.long))
        for begin in (-1, 1, 512):
            with self.assertRaises(ValueError):
                apply(torch.ones(1, 512), torch.zeros(1, 512, 256), begin)

    def test_only_head(self):
        c, base = start(101)
        initial = fingerprint(state(c, base))
        m, tr = start(101, True)
        self.assertEqual(initial, fingerprint(state(m, tr)))
        self.assertEqual(sum(b.numel() for b in tr.bits), 3*12*64*64)
        self.assertTrue(all(b.dtype == torch.uint8 and (b <= 1).all() for b in tr.bits))
        x = data()[0]["A"].next()[:, :-1]
        self.assertTrue(torch.equal(c.hidden(x), m.hidden(x)))
        self.assertTrue(torch.equal(reference(x, c(x)), m.next_piece(x)))
        self.assertFalse(torch.equal(c(x), m(x)))

    def test_future_cuts_and_row_isolation(self):
        m, _ = start(101, True)
        x = data()[0]["A"].next()[:, :-1]
        captured = []
        hook = m.tok.register_forward_hook(lambda module, args, out: captured.append(out))
        baseline = m(x)
        hook.remove()
        with torch.no_grad():
            for t in range(1, 512):
                future = x.clone()
                future[:, t:] ^= 255
                self.assertTrue(torch.equal(baseline[:, :t], m(future)[:, :t]))
            other = x.clone()
            other[1:] ^= 255
            self.assertTrue(torch.equal(m(other)[0], baseline[0]))
            m(x.flip(1))
            self.assertTrue(torch.equal(m(x), baseline))
        derivative, = torch.autograd.grad(baseline[0, 402, 3], captured[0])
        self.assertGreater(derivative[0, :403].abs().sum().item(), 0)
        self.assertFalse(derivative[0, 403:].any() or derivative[1:].any())

    def compare_resume(self, treatment):
        torch.manual_seed(101)
        plain = stock.Tiny(3, 64)
        ref = stock.BiVote(plain, seed=101, fast_sync=True, fast_ns3=True)
        m, tr = start(101, treatment)
        stream = data()[0]["A"]
        linear = F.linear

        def oracle(h, weight, bias=None):
            result = linear(h, weight, bias)
            if treatment and weight is plain.tok.weight:
                reference(x, result.view(2, 512, 256))
            return result

        for i in range(30):
            w = stream.next()
            x, y = w[:, :-1], w[:, 1:]
            with patch.object(F, "linear", oracle):
                loss, _, ref.margin_scale = stock.chunked_margin_gated_loss(plain, x, y)
                ref.step(loss, done=i/768)
                expected = plain(x)
            expected_state = fingerprint(state(plain, ref))
            update(m, tr, x, y, i/768)
            if i == 14:
                buf = io.BytesIO()
                torch.save(state(m, tr), buf)
                buf.seek(0)
                m, tr = start(404, treatment)
                restore(m, tr, torch.load(buf, weights_only=True, map_location="cpu"))
            self.assertEqual(expected_state, fingerprint(state(m, tr)))
            self.assertTrue(torch.equal(expected, m(x)))
        RESULTS["on_step30" if treatment else "off_step30"] = fingerprint(state(m, tr))

    def test_off_and_resume(self):
        self.compare_resume(False)

    def test_on_and_resume(self):
        self.compare_resume(True)

    @torch.no_grad()
    def test_plain_scoring_and_no_writes(self):
        m, tr = start(101, True)
        before = fingerprint(state(m, tr))
        # Unscored training-only rows. Independent gather of 24,576 log probabilities.
        stream = data()[0]["A"]
        panel = torch.cat([stream.next() for _ in range(48)])
        score = bpb(m, panel)
        w = panel
        logp = torch.cat([m(b[:, :512]).log_softmax(-1) for b in w.split(2)])
        expected = -logp[:, 256:].gather(2, w[:, 257:, None]).double().mean().item()/math.log(2)
        self.assertAlmostEqual(expected, score, places=5)
        self.assertEqual(before, fingerprint(state(m, tr)))

    def test_armed_costs_and_provenance(self):
        rows = fixture()
        self.assertEqual(p.screen(rows, [4, 6])["verdict"], "PASS")
        for key, value in (("initial", "0"*64), ("panels", "bad"), ("steps", 767),
                           ("batches", {}), ("swap_bytes", 1), ("lane", 1), ("core", 6),
                           ("order", 1), ("wall_s", 500), ("pilot", True)):
            bad = copy.deepcopy(rows)
            bad[0][key] = value
            with self.assertRaises(ValueError):
                p.screen(bad, [4, 6])
        for key in ("text", "forward"):
            bad = copy.deepcopy(rows)
            for r in bad:
                if r["arm"] == "k20":
                    r["seconds"][key] *= 1.081
                    r["loop_s"] = 34.
            with self.assertRaisesRegex(ValueError, "cost"):
                p.screen(bad, [4, 6])
        rows[2]["peak_bytes"] += p.EXTRA + 1
        with self.assertRaisesRegex(ValueError, "RSS"):
            p.screen(rows, [4, 6])

    def test_slot_barrier_and_affinity(self):
        rows = fixture()
        rows[2].update(started_s=60., ended_s=121.)
        with self.assertRaisesRegex(ValueError, "barrier"):
            p.screen(rows, [4, 6])
        rows = fixture()
        rows[0]["affinity"] = [4, 6]
        with self.assertRaisesRegex(ValueError, "affinity"):
            p.screen(rows, [4, 6])

    def test_stale_or_tampered_receipt(self):
        with TemporaryDirectory() as tmp, patch("builtins.print"):
            path = Path(tmp) / "sizing.json"
            plan = p.plan()
            run.write(path, dict(context="one", result=plan, status="PASS", mode="PLAN"))
            self.assertEqual(run.read(path, "PLAN", "one")[0], plan)
            with self.assertRaises(ValueError):
                run.read(path, "PLAN", "two")
            path.write_text(path.read_text().replace("5400", "5500"))
            with self.assertRaises(ValueError):
                run.read(path, "PLAN", "one")

    def test_training_coverage(self):
        # Count top suffix suggestions against known next bytes on training only.
        results = {}
        for role, stream in data()[0].items():
            matches = hits = 0
            for _ in range(384):
                w = stream.next()
                v, idx = apply(w[:, :-1], torch.zeros(2, 512, 256))[:, 256:].max(-1)
                matches += int((v > 0).sum())
                hits += int(((v > 0) & (idx == w[:, 257:])).sum())
            results[role] = [matches, hits]
        self.assertEqual(results, {"A": [54932, 23042], "B": [55835, 23737]})
        RESULTS["training_matches_hits"] = results

    def test_projection_ceiling(self):
        pilots = [dict(meta, pilot=True, steps=192, initial=str(meta["seed"]).zfill(64),
                       panels=p.PANELS, batches=p.PILOT_BATCHES, peak_bytes=10**8, swap_bytes=0,
                       started_s=idx*30, ended_s=idx*30+20, affinity=[meta["core"]],
                       wall_s=20., loop_s=15., seconds=dict(text=14., forward=.25))
                  for idx, slot in enumerate(p.slots(p.PILOT, [0, 1])) for meta in slot]
        self.assertEqual(p.projection(pilots, [0, 1])["cpu_s"], 60 + 48*88)
        pilots[0]["wall_s"] = pilots[0]["ended_s"] = 50.
        for row in pilots[2:]:
            row.update(started_s=50., ended_s=70.)
        with self.assertRaisesRegex(ValueError, "too large"):
            p.projection(pilots, [0, 1])


def small():
    """Identical training-only inputs, both warm, balanced first position."""
    arms = [start(991, bool(i)) for i in (0, 1)]
    stream = data()[0]["A"]
    sums = {k: [0., 0.] for k in ("text", "forward")}
    for block, first in enumerate((0, 1) + (0, 1, 1, 0)*4):
        batches = [stream.next() for _ in range(6)]
        for side in (first, 1-first):
            m, tr = arms[side]
            before = time.perf_counter()
            for w in batches:
                update(m, tr, w[:, :-1], w[:, 1:], tr.step_n / 768)
            split = time.perf_counter()
            with torch.no_grad():
                for _ in range(24):
                    m(w[:1, :-1])
            end = time.perf_counter()
            if block >= 2:
                sums["text"][side] += split-before
                sums["forward"][side] += end-split
    return dict(seconds=sums, **memory())


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromNames(["__main__", "test_decision"])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped:
        sys.exit(1)
    RESULTS["count"] = result.testsRun
    RESULTS["small"] = small()
    print(json.dumps(RESULTS, allow_nan=False))
