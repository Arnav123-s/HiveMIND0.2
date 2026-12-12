"""Executable K16 design checks. No experiment seeds are scored."""

import math
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from training.experiments import k14_contract as c
from training.experiments import k16_contract as k
from training.experiments.k13 import engine as e
from training.experiments.k16 import audit, panels, runner, timing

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
        with torch.no_grad():
            functional = torch.func.functional_call(m.model, views[0], (x,))
        e.install_switches(m, restored)
        with torch.no_grad():
            installed = m.model(x)
        self.assertTrue(torch.equal(functional, installed))
        self.assertTrue(
            torch.equal(functional.double().log_softmax(-1), k.read(m, x, [])["F"])
        )
        self.assertEqual(m.aux_digest(), aux)
        for layer, key in zip(tr.layers, m.weight_keys, strict=True):
            self.assertTrue(torch.equal(views[0][key], layer.weight))

    def test_sham_directions_and_rng(self):
        m = c.new_engine(202)
        m.model.eval()
        before, rng = m.digest(), random.Random(3)
        pages = (rng.randbytes(k.PAGE),)
        real = k.weights(m, pages)
        sham, info = k.sham(m, pages, 1)
        repeat, second = k.sham(m, pages, 1)
        self.assertEqual(info, second)
        self.assertEqual(info["real_sha256"], e.data.sha(pages[0]))
        for i, (key, live) in enumerate(
            zip(m.weight_keys, m.switch_arrays(), strict=True)
        ):
            a, h = [(v[key] > m.bi.beta[i][:, None]).numpy() for v in (real[0], sham)]
            self.assertEqual(e.directions(live, a), e.directions(live, h))
            self.assertEqual(a.sum(), h.sum())
            self.assertFalse((a == h).all())
            self.assertTrue(torch.equal(repeat[key], sham[key]))
        self.assertEqual(m.digest(), before)

    def test_future_and_other_windows_hidden(self):
        m = c.new_engine(303)
        m.model.eval()
        rng = random.Random(4)
        views = k.weights(m, tuple(rng.randbytes(k.PAGE) for _ in range(3)))
        x = e.as_windows(rng.randbytes(4 * 9))[:, :-1]

        def outputs(x):
            with torch.no_grad():
                lp = [m.model(x).double().log_softmax(-1)]
                lp.extend(
                    torch.func.functional_call(m.model, w, (x,))
                    .double()
                    .log_softmax(-1)
                    for w in views
                )
                return [
                    k.mix(lp, x),
                    k.posterior(lp, x),
                    *k.controls(lp, x, 3, lp[1]).values(),
                ]

        ref = outputs(x)
        for pos in range(8):
            changed = x.clone()
            changed[0, pos + 1 :] ^= 255
            changed[1:] ^= 255
            for left, right in zip(ref, outputs(changed), strict=True):
                self.assertTrue(torch.equal(left[0, : pos + 1], right[0, : pos + 1]))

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
            torch.testing.assert_close(
                k.posterior(lp, x[:, :-1])[:, t].exp(), posterior.T
            )
            torch.testing.assert_close(
                out[:, t].exp(), (prob * posterior[:, :, None]).sum(0)
            )
            torch.testing.assert_close(
                fixed[:, t].exp(), (prob * pi[:, None, None]).sum(0)
            )
            label = x[:, t + 1, None]
            prefix = prefix * prob.gather(2, label.expand(4, -1, -1)).squeeze(-1)
            score += out[:, t].gather(1, label).squeeze(1)
        torch.testing.assert_close(score, prefix.sum(0).log())
        self.assertTrue((score >= prefix[0].log() - 1e-12).all())
        lp[2][0, 0, 0] = math.nan
        with self.assertRaises(ValueError):
            k.mix(lp, x[:, :-1])

    def test_condition_on_non_target_without_refitting(self):
        g = torch.Generator().manual_seed(971)
        x = torch.zeros(3, 8, dtype=torch.long)
        lp = [
            torch.randn(3, 8, 256, generator=g, dtype=torch.double).log_softmax(-1)
            for _ in range(4)
        ]
        for h in (1, 2, 3):
            for age in range(1, h + 1):
                views = lp[: h + 1]
                out = k.controls(views, x, age)
                keep = [i for i in range(h + 1) if i != age]
                prior = torch.tensor([h] + [1] * (h - 1), dtype=torch.double)
                for t in range(8):
                    w = torch.stack([lp[j][:, :t, 0].sum(1) for j in keep], dim=1)
                    w = (w + prior.log()).softmax(1)
                    expected = sum(
                        w[:, i, None] * lp[j][:, t].exp() for i, j in enumerate(keep)
                    )
                    torch.testing.assert_close(out["L"][:, t].exp(), expected)
                views[age] = views[age].roll(1, dims=-1)
                torch.testing.assert_close(out["L"], k.controls(views, x, age)["L"])
        for bad in (0, -1, 4):
            with self.assertRaises(ValueError):
                k.controls(lp, x, bad)

    def test_sham_keeps_routing_when_its_own_likelihood_collapses(self):
        x = torch.zeros((1, 8), dtype=torch.long)
        live = torch.full((1, 8, 256), -math.log(256), dtype=torch.double)
        fake = torch.full_like(live, -100.0)
        fake[..., 42] = 0
        naive = k.mix([live, fake], x)
        self.assertTrue(torch.allclose(naive[:, -1], live[:, -1]))
        out = k.controls([live, live], x, 1, fake)
        self.assertGreater(out["H"][0, -1, 42].exp(), 0.5)
        torch.testing.assert_close(out["L"], live)

    def test_isolated_panel_trace_and_reused_views(self):
        m = c.new_engine(202)
        rng = random.Random(20)
        data = rng.randbytes(65 * 9)
        pages = tuple(rng.randbytes(k.PAGE) for _ in range(3))
        before = m.digest()
        with tempfile.TemporaryDirectory() as d:
            tape, trace = Path(d) / "views", Path(d) / "trace"
            with patch.object(k, "sham", side_effect=AssertionError("sham inside S")):
                scored = panels.evaluate(
                    m, data, pages, spool=tape, posterior_path=trace
                )
            self.assertEqual(scored["live"], panels.evaluate(m, data)["served"])
            self.assertEqual(e.data.sha(trace.read_bytes()), scored["posterior_sha256"])
            w = e.np.fromfile(trace, dtype="<f8").reshape(65, 8, 4)
            e.np.testing.assert_allclose(w.sum(-1), 1.0)
            e.np.testing.assert_allclose(w[:, 0, 0], 0.5)
            with patch.object(
                torch.func, "functional_call", wraps=torch.func.functional_call
            ) as call:
                panels.reduce_controls(data, tape, 3, 2)
                self.assertEqual(call.call_count, 0)
                out = panels.reduce_controls(data, tape, 3, 3, model=m, pages=pages)
                self.assertEqual(call.call_count, 2)  # one DA intervention per batch
            for field in ("live", "served", "posterior_sha256"):
                self.assertEqual(out[field], scored[field])
            self.assertEqual(set(out["scores"]), set("ULH"))
            self.assertEqual(m.digest(), before)
            tape.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "short"):
                panels.reduce_controls(data, tape, 3, 3)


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
            "effects": dict(k.LINES, **dict.fromkeys(k.STRICT, 0.001)),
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


def fixture():
    probes = {}
    for a in k.ARMS:
        p = {key: panel() for key in k.stats.CELLS}
        for t in "ABCD":
            p["entry_" + t] = panel()
            p["early_" + t] = panel()
        p["early_A"] = p["AA"] = panel(2**128 - 1)
        p["DA"] = panel(2**96 - 1)
        probes[a] = p
    for a in "HLU":
        probes[a] = {cell: probes[a][cell] for cell in (("DA",) if a == "H" else k.OLD)}
    return probes


class Decision(unittest.TestCase):
    def test_losses_net_rescue_and_six_cells(self):
        probes = fixture()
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
        self.assertEqual(fx["plasticity_B"], 0)
        self.assertAlmostEqual(fx["tax_B"], -0.1)
        self.assertEqual(result["recovered"]["S"], 16)
        self.assertEqual(result["broken"]["S"], 8)
        self.assertEqual(fx["vs_L_DA"], 8 / 32768)
        self.assertEqual(fx["vs_U_DA"], 8 / 32768)
        probes["F"]["DA"] = panel(2**128 - 1)
        self.assertEqual(k.pair(probes)["effects"], {})
        probes["S"]["AA"] = panel()
        with self.assertRaisesRegex(ValueError, "shared fork"):
            k.pair(probes)

    def test_all_lines_and_multiplicity(self):
        self.assertEqual(len(k.LINES), 29)
        self.assertEqual(k.decide(rows())[0], "PASS")
        for name in k.LINES:
            with self.subTest(name=name):
                trial = rows()
                for r in trial:
                    r["effects"][name] = k.LINES[name] - 0.001
                self.assertEqual(k.decide(trial)[0], "KILL")
                trial[0]["effects"][name] += 0.008
                verdict, bounds = k.decide(trial)
                self.assertEqual(verdict, "INCONCLUSIVE")
                lo, hi = bounds[name][1:]
                self.assertAlmostEqual(lo, k.LINES[name] - 0.0023646242516)
                self.assertAlmostEqual(hi, k.LINES[name] + 0.0049146334976266)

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
            self.assertEqual(k.decide(trial, valid=False)[0], "INCONCLUSIVE", key)
            self.assertEqual(k.decide(trial)[0], "KILL", key)
            self.assertEqual(
                k.decide(trial, valid=False, verified_breach=True)[0], "KILL"
            )

    def test_corrupt_denominator_never_overrides_invalidity(self):
        for key in ("n_ns", "n_read", "n_peak"):
            trial = rows()
            trial[0][key] = 1
            self.assertEqual(k.decide(trial, valid=False)[0], "INCONCLUSIVE")
            for invalid in ({"effects": {}}, {"gains": [0] * 3}, {"f_lost": 31}):
                self.assertEqual(
                    k.decide([dict(trial[0], **invalid), *trial[1:]])[0], "INCONCLUSIVE"
                )
        self.assertEqual(
            k.decide(None, valid=False, verified_breach=1)[0], "INCONCLUSIVE"
        )

    def test_relative_forgetting(self):
        trial = rows()
        trial[0].update(acquired=1100, f_lost=33)
        self.assertEqual(k.decide(trial)[0], "PASS")
        trial[0]["f_lost"] = 32
        self.assertEqual(k.decide(trial)[0], "INCONCLUSIVE")

    def test_all_four_matched_probes(self):
        for cell in ("early_B", "BA", "BB", "entry_C"):
            for field, value in (
                ("bpb", 4.0),
                ("prediction_sha256", "cd" * 32),
                ("correct_bits", panel(1)["correct_bits"]),
            ):
                p = fixture()
                p["R"][cell][field] = value
                with self.assertRaisesRegex(ValueError, "R != F"):
                    k.pair(p)

    def test_live_floor_and_tax_separate_from_retention(self):
        p = fixture()
        p["S"]["BB"] = panel(0, 3.1)
        p["F"]["BB"] = p["R"]["BB"] = panel(0, 3.015)
        fx = k.pair(p)["effects"]
        self.assertAlmostEqual(fx["plasticity_B"], -0.015)
        self.assertAlmostEqual(fx["tax_B"], -0.085)
        trial = rows()
        for r in trial:
            r["effects"].update(plasticity_B=fx["plasticity_B"], tax_B=fx["tax_B"])
        self.assertEqual(k.decide(trial)[0], "PASS")
        for r in trial:
            r["effects"]["plasticity_B"] = -0.021
        overall, bounds = k.decide(trial)
        self.assertEqual(overall, "KILL")
        self.assertEqual(k.verdict(bounds, k.RETENTION), "PASS")

    def test_bible_cannot_mask_austen(self):
        for cell in ("DA", "DB", "DC"):
            trial = rows()
            for r in trial:
                r["effects"]["old_U"] = 0.1
                r["effects"]["vs_U_" + cell] = 0.0009
            self.assertEqual(k.decide(trial)[0], "KILL")
            for r in trial:
                r["effects"]["vs_U_" + cell] = 0.001
                r["effects"]["vs_L_" + cell] = 0.0
            self.assertEqual(k.decide(trial)[0], "INCONCLUSIVE")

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
                "close": 8 * 8,
                "merge": 8 * 3,
                "capture": 8 * 3,
                "workers": 8 * 5,
                "controls": 8,
                "audit": 8,
                "cross_seed": 1,
            },
        )
        self.assertEqual(k.panel_forwards(), 608)
        self.assertAlmostEqual(
            k.project(1, dict.fromkeys(k.COUNTS, 1)), 1 + 1.1 * sum(k.COUNTS.values())
        )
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

    def test_full_seed_accounting_and_order(self):
        self.assertEqual(
            [audit.order(s)[1:4] for s in c.SEEDS[:3]],
            [list("NRF"), list("RFN"), list("FNR")],
        )
        series = {
            name: [{"cpu_ns": 10**6, "wall_ns": 10**6}] * (n // 8)
            for name, n in k.COUNTS.items()
            if name not in ("workers", "controls", "audit", "cross_seed")
        }

        def clocks(s):
            return {"cpu_seconds": s, "wall_seconds": s}

        for name in ("close", "merge", "capture"):
            series[name] = [dict(v, cpu_ns=0) for v in series[name]]
        workers = dict.fromkeys(audit.order(101), clocks(1))
        with patch.object(timing, "samples", return_value=series):
            report = timing.project(
                None,
                workers,
                clocks(60),
                clocks(3),
                clocks(2),
                clocks(100),
                500_000_000,
                True,
                0,
            )
            for clock in ("wall", "cpu"):
                self.assertAlmostEqual(
                    report[clock]["projected_s"], 100 + 1.1 * (8 * (60 + 3) + 2)
                )
                self.assertEqual(report[clock]["costs_s"]["merge"], 0.001)
            series["merge"].pop()
            with self.assertRaises(ValueError):
                timing.project(
                    None,
                    workers,
                    clocks(60),
                    clocks(3),
                    clocks(2),
                    clocks(100),
                    1,
                    True,
                    0,
                )

    def test_no_launch_after_failed_pilot(self):
        from argparse import Namespace

        from training.experiments.k16 import preflight

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            args = Namespace(out=directory, mode="SCREEN")
            log = directory / "preflight.log"
            log.write_text(f"PASS ALL {sum(preflight.EXPECTED.values())}")
            receipt = {
                "measurement_verified": True,
                "swap_peak_bytes": 0,
                "returncode": 0,
                "stop_reason": None,
                "label": "tests",
                "log": str(log),
            }
            job = Namespace(child=lambda *args: receipt)
            report = {"workers": [], "projection": {"may_launch": False}}
            with (
                patch.object(runner, "manifest", return_value={}),
                patch.object(runner, "seed_run") as run,
            ):
                self.assertEqual(
                    runner.run(job, args, report), "ABORT_PROJECTION_OR_SIGNAL"
                )
                run.assert_called_once_with(job, args, 101, True, report)

    def test_watchdog_and_reserve(self):
        budget = timing.ScreenBudget()
        with timing.supervised(budget) as job:
            self.assertEqual(job.memory_receipt()["job_ceiling_bytes"], 9_000_000_000)
            self.assertEqual(budget.reserve_seconds, 60)
            with patch.object(budget, "wall_seconds", return_value=4140):
                self.assertLessEqual(budget.remaining(), 0)
            with patch.object(budget, "cpu_seconds", return_value=5340):
                self.assertLessEqual(budget.remaining(), 0)

    def test_capture_audit_subtick_and_tampering(self):
        probes = {"N": {"AA": {"switches": "a"}}}
        history = []
        stages = []
        for _ in range(3):
            history.insert(0, "a")
            stages.append(
                {
                    "kind": "stage",
                    "capture": {
                        "wall_ns": 500000,
                        "cpu_ns": 0,
                        "frames": history.copy(),
                    },
                }
            )
        with patch.object(audit, "events", return_value=stages):
            self.assertEqual(
                audit.readouts(None, "F", probes, False, {}), (0, [500000] * 3)
            )
            for change in ({"cpu_ns": -1}, {"wall_ns": 0}, {"frames": ["b"]}):
                with (
                    patch.dict(stages[0]["capture"], change),
                    self.assertRaises(ValueError),
                ):
                    audit.readouts(None, "F", probes, False, {})
