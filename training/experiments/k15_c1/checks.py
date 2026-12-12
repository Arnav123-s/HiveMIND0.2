"""Executable pre-flight. Run via run.py PREFLIGHT from a clean checkout."""
import io
import json
import math
from tempfile import TemporaryDirectory
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

import decision as d
from model import (END, STOP, Tasks, data, fingerprint, forward_time, holdout, key, lab,
                   memory, restore, shift, start, state, stock, update, verified_data)
from sources import sha

RESULTS = {}


class Checks(unittest.TestCase):
    def test_boundaries(self):
        streams, panels = data()
        corpus = verified_data()
        self.assertEqual((END, STOP), (408005, 424645))
        RESULTS["archive_sha256"] = corpus.receipt["archive_sha256"]
        for role in ("A", "B"):
            raw = corpus.streams[role]
            stream = streams[role]
            self.assertEqual(stream.pos, 0)
            for i in range(384):
                w = stream.next()
                self.assertEqual(bytes(w[:, 1:].byte().numpy()), raw[i*1024+1:(i+1)*1024+1])
            self.assertEqual((stream.pos, stream.passes), (393216, 0))
            self.assertLess(stream.pos, END)
            self.assertEqual(bytes(panels[role].byte().numpy()), raw[END:STOP])
            self.assertEqual(panels[role].shape, (256, 65))
            RESULTS[role + "_reserve_sha256"] = sha(raw[END:STOP])

    def test_causality(self):
        m, tr = start(101, True)
        x = torch.randint(256, (3, 64))
        captured = []
        m.blocks[0].qkv.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
        z = torch.nn.LayerNorm.forward(m.blocks[0].ln1, m.tok(x))
        baseline = m(x)
        q = captured.pop()
        self.assertTrue(torch.equal(q[:, 0], z[:, 0]))
        self.assertTrue(torch.equal(q[:, 1:, :16], z[:, :-1, :16]))
        self.assertTrue(torch.equal(q[:, :, 16:], z[:, :, 16:]))
        self.assertTrue(torch.equal(shift(z[:, :1]), z[:, :1]))
        for t in range(1, 64):
            future = x.clone()
            future[:, t:] ^= 255
            self.assertTrue(torch.equal(baseline[:, :t], m(future)[:, :t]))
        other = x.clone()
        other[1:] ^= 255
        self.assertTrue(torch.equal(m(other)[0], baseline[0]))
        m(x.flip(1))
        self.assertTrue(torch.equal(m(x), baseline))
        # Autograd must have no path from this logit to later positions/other rows.
        derivative, = torch.autograd.grad(baseline[0, 30, 3], q)
        self.assertTrue(derivative[0, :31].abs().sum() > 0)
        self.assertFalse(derivative[0, 31:].any() or derivative[1:].any())
        update(m, tr, x[:, :-1], x[:, 1:], 0)

    def test_off_and_resume(self):
        torch.manual_seed(101)
        plain = stock.Tiny(3, 64)
        ref = stock.BiVote(plain, seed=101, fast_sync=True, fast_ns3=True)
        m, tr = start(101)
        streams, _ = data()
        for i in range(30):
            w = streams["A"].next()
            x, y = w[:, :-1], w[:, 1:]
            loss, _, ref.margin_scale = stock.chunked_margin_gated_loss(plain, x, y)
            ref.step(loss, done=i/768)
            update(m, tr, x, y, i/768)
            if i == 14:
                buf = io.BytesIO()
                torch.save(state(m, tr), buf)
                buf.seek(0)
                m, tr = start(404)
                restore(m, tr, torch.load(buf, weights_only=True, map_location="cpu"))
            self.assertEqual(fingerprint(state(plain, ref)), fingerprint(state(m, tr)))
            self.assertTrue(torch.equal(plain(x), m(x)))
        RESULTS["off_step30"] = fingerprint(state(m, tr))

    def test_leakage_and_mask(self):
        groups, banned = holdout()
        self.assertEqual(len(banned), 2048)
        self.assertEqual([len(g) for g in groups], [1000, 1048])
        tasks = Tasks(101)
        self.assertEqual(tasks.digest, Tasks(909).digest)
        RESULTS["held_sha256"] = tasks.digest
        p = groups[0][0][0][2:]
        original = lab.gen_example
        forced = iter([("R:"+p[::-1], p), ("C:"+p, p)])
        with patch.object(lab, "gen_example", lambda t, r: next(forced, original(t, r))):
            x, y = tasks.batch()
        self.assertGreaterEqual(tasks.rejected, 2)
        for row, target in zip(x.tolist(), y.tolist()):
            pos = row.index(ord("="))
            prompt = bytes(row[:pos]).decode()
            self.assertNotIn(key(prompt), banned)
            answer = prompt[2:] if prompt.startswith("C:") else prompt[2:][::-1]
            self.assertEqual(target[:pos], [-100]*pos)
            self.assertEqual([v for v in target if v != -100], lab.enc(answer)+[lab.NL])
        # Audit actual accepted examples independently of the rejection predicate.
        for _ in range(511):
            x, _ = tasks.batch()
            for row in x.tolist():
                payload = bytes(row[2:row.index(61)]).decode()
                self.assertTrue({payload, payload[::-1]}.isdisjoint(banned))
        self.assertEqual(tasks.draws, 32768)

    def test_power_and_bounds(self):
        lock = d.plan(dict(B_gain=.023))
        self.assertGreaterEqual(lock["power_vs_zero"], .8)
        self.assertLess(lock["power_at_previous_n"], .8)
        self.assertEqual(lock, d.plan(dict(B_gain=.023, macro=100., reverse=0., copy=99.)))
        for sd in (math.nan, 0., .04):
            with self.assertRaises(ValueError):
                d.plan(dict(B_gain=sd))
        bounds = {k: d.limits([0.]*6, lock["t95"]) for k in d.RETENTION}
        bounds["B_gain"] = d.limits([.04]*6, lock["t95"])
        self.assertEqual(d.classify(bounds, lock, True), "PASS")
        self.assertEqual(d.classify(bounds, lock, False), "KILL")
        bounds["B_gain"] = d.limits([.02, .04]*3, lock["t95"])
        self.assertEqual(d.classify(bounds, lock, True), "INCONCLUSIVE")
        bounds["B_gain"] = d.limits([.02]*6, lock["t95"])
        self.assertEqual(d.classify(bounds, lock, True), "KILL")

    def test_text_screen(self):
        from run import sizing
        result = sizing()
        lock = result["lock"]
        self.assertEqual(lock["n"], 6)
        self.assertAlmostEqual(lock["sizing_sd_bpb"], .02302689844912225)
        self.assertAlmostEqual(lock["power_vs_zero"], .86020942)
        self.assertAlmostEqual(lock["power_at_previous_n"], .77081378)
        self.assertLessEqual(lock["worker_cpu_reserve_s"], 5400)
        self.assertLessEqual(lock["two_core_wall_reserve_s"], 4200)
        arms = []
        for i, seed in enumerate(lock["seeds"]):
            for side in (0, 1):
                accuracy = 100. if not side else float(i)
                scores = dict(A_after_A=3., A_after_B=3., B_after_B=2.5-.04*side,
                              A_after_task=8., B_after_task=8., copy=accuracy,
                              reverse=accuracy, macro=accuracy)
                arms.append(dict(seed=seed, init=seed, initial=str(seed), order=(i+side)%2,
                                 shifted=bool(side), core=0, steps=1280, held="held",
                                 batches=str(seed), panels="panels", peak_bytes=10**8,
                                 swap_bytes=0, wall_s=61, scores=scores,
                                 seconds=dict(text=30, task=25, forward=.25)))
        report = d.screen(arms, lock)
        self.assertEqual(report["verdict"], "PASS")
        diag = report["task_diagnostics"]
        self.assertEqual(diag["worst_seed_floor"]["shift"], dict(seed=101, macro_pct=0.))
        self.assertEqual(diag["worst_delta_pp"], -100.)
        for key in ("A_after_task", "B_after_task", "B_after_B"):
            for arm in arms[1::2]:
                arm["scores"][key] += .04
            self.assertEqual(d.screen(arms, lock)["verdict"], "KILL", key)
            for arm in arms[1::2]:
                arm["scores"][key] -= .04
        for phase in d.CAPS:
            arms[1]["seconds"][phase] *= 2
            self.assertEqual(d.screen(arms, lock)["verdict"], "KILL", phase)
            arms[1]["seconds"][phase] /= 2
        arms[1]["peak_bytes"] += 16*d.MIB
        self.assertEqual(d.screen(arms, lock)["verdict"], "PASS")
        arms[1]["peak_bytes"] += 1
        self.assertEqual(d.screen(arms, lock)["verdict"], "KILL")

    def test_receipt_gate(self):
        from run import validate_locks, write, read
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                validate_locks(folder, {})
            file = folder / "calibration.json"
            receipt = dict(mode="CALIBRATE", status="PASS", context={}, lock=5)
            with patch("builtins.print"):
                write(file, receipt)
            self.assertEqual(read(file, "CALIBRATE", {})[0]["lock"], 5)
            with self.assertRaises(ValueError):
                read(file, "CALIBRATE", {"cpu": "different"})
            file.write_text(file.read_text().replace('"lock": 5', '"lock": 4'))
            with self.assertRaises(ValueError):
                read(file, "CALIBRATE", {})
        with self.assertRaises(ValueError):
            d.calibrate([])
        self.assertEqual(d.WORKER_TIMEOUT_S, 360)
        controls, shifted = [], []
        for i, seed in enumerate(d.CAL_SEEDS):
            for side in range(3):
                init = seed + (50000 if side else 0)
                accuracy = 40 + i * side
                row = dict(seed=seed, init=init, initial=str(init), shifted=side == 2,
                           order=(i+side)%2 if side < 2 else 2, steps=1280, core=i,
                           held="held", batches=str(seed), panels="panels", wall_s=360,
                           peak_bytes=10**8, swap_bytes=0, seconds=dict(text=201, task=98, forward=.2),
                           scores=dict(A_after_A=3., A_after_B=3., B_after_B=3.+i*side*.001,
                                       A_after_task=8., B_after_task=8., macro=accuracy,
                                       copy=accuracy+1, reverse=accuracy-1))
                (shifted if side == 2 else controls).append(row)
        result = d.calibrate(controls, shifted)
        self.assertEqual(result["matched"]["differences"]["macro"], list(range(5)))
        self.assertAlmostEqual(result["matched"]["paired_variance"]["macro"], 2.5)
        self.assertEqual(result["per_seed"][1]["matched_shift"]["reverse"], 41)
        for change in (dict(wall_s=360.01), dict(initial="different"), dict(batches="other"),
                       dict(shifted=False), dict(init=101)):
            with self.assertRaises(ValueError):
                d.calibrate(controls, [dict(shifted[0], **change), *shifted[1:]])

    def test_opcode_diagnostic(self):
        models = [start(101), start(101, True)]

        def zero(_, args):
            z = shift(args[0])
            z[:, 0, :16] = 0
            return (z,)

        models[0][0].blocks[0].qkv.register_forward_pre_hook(zero)
        tasks = Tasks(101)
        traces = [[], []]
        for i in range(50):
            x, y = tasks.batch()
            for j, (model, trainer) in enumerate(models):
                if i in (0, 9, 19, 29, 39, 49):
                    with torch.no_grad():
                        logits = model(x)
                        point = [i+1]
                        for op in ("C", "R"):
                            take = x[:, 0] == ord(op)
                            point.append(F.cross_entropy(logits[take].flatten(0, 1),
                                                         y[take].flatten()).item())
                        traces[j].append(point)
                update(model, trainer, x, y, i/512)
        z = models[0][0].blocks[0].ln1(models[0][0].tok(x)).detach()
        ratio = (zero(None, [z])[0][:, 0].norm()/z[:, 0].norm()).item()
        self.assertTrue(0 < ratio < 1)
        RESULTS["opcode"] = dict(columns=["step", "copy_ce", "reverse_ce"],
                                 norm_ratios=[ratio, 1.0], zero=traces[0], self_copy=traces[1])

    def test_small_costs(self):
        arms = [start(101), start(101, True)]
        train, panels = data()
        tasks = Tasks(101)
        elapsed = {name: [0., 0.] for name in d.CAPS}
        for i in range(64):
            w = train["A"].next()
            for phase, (x, y) in (("text", (w[:, :-1], w[:, 1:])), ("task", tasks.batch())):
                for j in (i%2, 1-i%2):
                    before = time.perf_counter()
                    update(*arms[j], x, y, i/512)
                    elapsed[phase][j] += time.perf_counter() - before
        for i in range(20):
            for j in (i%2, 1-i%2):
                elapsed["forward"][j] += forward_time(arms[j][0], panels["B"][:1, :-1])
        ratios = {name: b/a for name, (a, b) in elapsed.items()}
        RESULTS["small"] = dict(ratios=ratios, seconds=elapsed, **memory())
        print("small ratios", ratios, file=sys.stderr)
        for name, cap in d.CAPS.items():
            self.assertLessEqual(ratios[name], cap, name)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Checks)
    names = [test._testMethodName for test in suite]
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped or result.testsRun != len(names):
        sys.exit(1)
    print(json.dumps(dict(tests=names, **RESULTS), allow_nan=False))
