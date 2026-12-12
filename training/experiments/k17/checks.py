"""Live preflight via run.py PREFLIGHT. Synthetic rows exercise adjudication only."""
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

import decision as d
from model import (END, STOP, bpb, data, fingerprint, forward_time, memory,
                   restore, rotary_tables, start, state, stock, update, verified_data)
from sources import sha

RESULTS = {}


def fixtures():
    return [dict(seed=seed, init=seed, initial=sha(str(seed).encode()), order=(i+j) % 2,
                 treatment=bool(j), core=i%2, steps=768, batches=d.BATCHES.copy(),
                 panels=d.PANELS, peak_bytes=10**8, swap_bytes=0, wall_s=61,
                 scores=dict(A_after_A=3., A_after_B=3., B_after_B=2.5-.04*j),
                 seconds=dict(text=30., forward=.25))
            for i, seed in enumerate(d.SEEDS) for j in (0, 1)]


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

    def test_frequencies_and_offsets(self):
        for hd, length in ((16, 64), (64, 512)):
            whole = rotary_tables(length, hd)
            self.assertTrue(torch.equal(whole[0][0], torch.ones(hd//2)))
            self.assertFalse(whole[1][0].any())
            # Independent scalar formula at unit distance.
            omega = torch.tensor([2.5 * 64**(-2*j/hd) for j in range(hd//2)])
            torch.testing.assert_close(whole[0][1], omega.cos(), rtol=0, atol=5e-7)
            torch.testing.assert_close(whole[1][1], omega.sin(), rtol=0, atol=5e-7)
            for t in range(length):
                for table, row in zip(whole, rotary_tables(1, hd, offset=t)):
                    self.assertTrue(torch.equal(table[t:t+1], row))

    def test_only_rotary_changes(self):
        c, base = start(101)
        initial = fingerprint(state(c, base))
        m, tr = start(101, True)
        self.assertEqual(initial, fingerprint(state(m, tr)))
        self.assertEqual(sum(b.numel() for b in tr.bits), 3*12*64*64)
        self.assertEqual(m.heads, 4)
        self.assertTrue(all(b.dtype == torch.uint8 and (b <= 1).all() for b in tr.bits))
        x = torch.randint(256, (2, 64))
        control, treated = c(x), m(x)
        self.assertTrue(torch.equal(control[:, 0], treated[:, 0]))
        self.assertFalse(torch.equal(control[:, 1:], treated[:, 1:]))
        # With the registered table injected into stock, all logits must match.
        with patch.object(stock, "rotary_tables", rotary_tables):
            self.assertTrue(torch.equal(c(x), treated))
        self.assertTrue(torch.equal(control, c(x)))
        with self.assertRaises(ValueError):
            m(torch.zeros(1, 65, dtype=torch.long))

    def test_causality(self):
        m, _ = start(101, True)
        x = torch.randint(256, (3, 64))
        captured = []
        hook = m.tok.register_forward_hook(lambda module, args, out: captured.append(out))
        baseline = m(x)
        hook.remove()
        with torch.no_grad():
            for t in range(1, 64):
                future = x.clone()
                future[:, t:] ^= 255
                self.assertTrue(torch.equal(baseline[:, :t], m(future)[:, :t]))
            other = x.clone()
            other[1:] ^= 255
            self.assertTrue(torch.equal(m(other)[0], baseline[0]))
            m(x.flip(1))
            self.assertTrue(torch.equal(m(x), baseline))
        derivative, = torch.autograd.grad(baseline[0, 30, 3], captured[0])
        self.assertGreater(derivative[0, :31].abs().sum().item(), 0)
        self.assertFalse(derivative[0, 31:].any() or derivative[1:].any())

    def compare_resume(self, treatment):
        torch.manual_seed(101)
        plain = stock.Tiny(3, 64)
        ref = stock.BiVote(plain, seed=101, fast_sync=True, fast_ns3=True)
        m, tr = start(101, treatment)
        streams, _ = data()
        table = rotary_tables if treatment else stock.rotary_tables
        for i in range(30):
            w = streams["A"].next()
            x, y = w[:, :-1], w[:, 1:]
            with patch.object(stock, "rotary_tables", table):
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

    def test_frozen_lines(self):
        self.assertEqual(d.classify(.030, .040), "PASS")
        self.assertEqual(d.classify(-.020, .014999), "KILL")
        self.assertEqual(d.classify(.005, .015), "INCONCLUSIVE")
        self.assertEqual(d.classify(.02999, .035), "INCONCLUSIVE")
        self.assertEqual(d.classify(-.020, .030), "INCONCLUSIVE")
        bounds = d.limits([.01, .02, .03, .04, .05, .06])
        self.assertAlmostEqual(bounds["lower"], .035 - 2.0150483733330233*math.sqrt(.00035/6))
        for values in ([.05]*5, [.05]*7, [math.nan]*6):
            with self.assertRaises(ValueError):
                d.limits(values)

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
            events.append((len(batches), fingerprint(panel)))
            return 3.

        with patch.object(model, "update", trace), patch.object(model, "bpb", score), \
                patch.object(model, "forward_time", return_value=.2):
            row = model.arm(977, True)
        self.assertEqual(row["batches"], d.BATCHES)
        self.assertEqual(row["panels"], d.PANELS)
        self.assertEqual(batches, list(range(768)))
        panels = data()[1]
        self.assertEqual(events, [(n, fingerprint(panels[k]))
                                  for n, k in ((384, "A"), (768, "A"), (768, "B"))])

    def test_sole_endpoint(self):
        rows = fixtures()
        for row in rows[1::2]:
            row["scores"]["A_after_B"] = 200.
        self.assertEqual(d.screen(rows)["verdict"], "PASS")
        for row in rows[1::2]:
            row["scores"]["B_after_B"] = 2.48
        self.assertEqual(d.screen(rows)["verdict"], "INCONCLUSIVE")
        for row in rows[1::2]:
            row["scores"]["B_after_B"] = 2.51
        self.assertEqual(d.screen(rows)["verdict"], "KILL")

    def test_broken_pairs(self):
        for change in (dict(order=0), dict(seed=202), dict(init=999), dict(steps=769),
                       dict(treatment=False), dict(core=1), dict(batches={}), dict(panels="x"),
                       dict(wall_s=361), dict(swap_bytes=1), dict(initial="0"*64),
                       dict(scores=dict(A_after_A=3., A_after_B=3., B_after_B=math.nan))):
            rows = fixtures()
            rows[1].update(change)
            with self.assertRaises(ValueError):
                d.screen(rows)
        with self.assertRaises(ValueError):
            d.screen(fixtures()[:-1])

    def test_caps(self):
        rows = fixtures()
        rows[1]["peak_bytes"] += 16*1024**2
        for row in rows[1::2]:
            row["seconds"] = dict(text=32.4, forward=.25)
        self.assertEqual(d.screen(rows)["verdict"], "PASS")
        for field in ("text", "forward"):
            broken = copy.deepcopy(rows)
            broken[1]["seconds"][field] *= 2 if field == "forward" else 1.01
            with self.assertRaises(ValueError):
                d.screen(broken)
        rows[1]["peak_bytes"] += 1
        with self.assertRaises(ValueError):
            d.screen(rows)

    def test_lane_order(self):
        import run
        calls = []
        rows = fixtures()

        def dispatch(cmd, timeout):
            seed, side = map(int, cmd[-2:])
            calls.append((seed, side))
            row = rows[2*d.SEEDS.index(seed)+side]
            row["seconds"] = dict(text=1e-9, forward=1e-9)
            return run.encoded(row)

        with TemporaryDirectory() as tmp, patch("builtins.print"), \
                patch.object(run.subprocess, "check_output", dispatch):
            got = run.pairs(Path(tmp), [0], time.perf_counter(), run.cpu_seconds())
            self.assertEqual(d.screen(got)["verdict"], "PASS")
            self.assertEqual(len(list(Path(tmp).glob("arm-*.json"))), 12)
        self.assertEqual(calls, [(seed, (i+j)%2) for i, seed in enumerate(d.SEEDS)
                                 for j in (0, 1)])

    def test_projection(self):
        rows = [dict(wall_s=15, loop_s=10, steps=128, peak_bytes=300*d.MIB, swap_bytes=0)]*2
        projected = d.projection(rows, 2)
        self.assertEqual(projected["cpu_s"], 30 + 12*98)
        self.assertEqual(projected["wall_s"], 30 + 6*98)
        self.assertEqual(projected["peak_bytes"], 856*d.MIB)
        for bad in (dict(wall_s=90, loop_s=80), dict(peak_bytes=6*10**9)):
            with self.assertRaises(ValueError):
                d.projection([dict(rows[0], **bad), rows[1]], 2)

    def test_receipts(self):
        from run import read, validate_locks, write
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                validate_locks(folder, {}, 2)
            file = folder / "sizing.json"
            receipt = dict(mode="PLAN", status="PASS", context={}, result=d.plan())
            with patch("builtins.print"):
                write(file, receipt)
                with self.assertRaises(FileExistsError):
                    write(file, receipt)
            self.assertEqual(read(file, "PLAN", {})[0], d.plan())
            with self.assertRaises(ValueError):
                read(file, "PLAN", {"cpu": "other"})
            file.write_text(file.read_text().replace("0.03", "0.02"))
            with self.assertRaises(ValueError):
                read(file, "PLAN", {})

    def test_small_costs(self):
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(torch.get_num_threads(), 1)
        self.assertTrue(torch.are_deterministic_algorithms_enabled())
        arms = [start(977), start(977, True)]
        train, _ = data()
        elapsed = {name: [0., 0.] for name in ("text", "forward")}
        for i in range(128):
            w = train["AB"[i//64]].next()
            x, y = w[:, :-1], w[:, 1:]
            for j in (i%2, 1-i%2):
                before = time.perf_counter()
                update(*arms[j], x, y, i/768)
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
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Checks)
    names = [test._testMethodName for test in suite]
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped or result.testsRun != len(names):
        sys.exit(1)
    print(json.dumps(dict(tests=names, **RESULTS), allow_nan=False))
