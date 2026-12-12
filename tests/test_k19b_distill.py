"""Causal top-four storage, gradients and optimizer preflight on CPU."""

import random
import unittest
from unittest.mock import patch

from training.experiments import k14_contract as stream
from training.experiments.k13 import engine
from training.experiments.k19b import distill as d

torch, F = engine.torch, engine.F
TRACE = bytes([91, 12, 200, 0, 101, 80, 45, 29]) * 32


class Capture(unittest.TestCase):
    def test_temperature_counts_and_no_state_change(self):
        model = stream.new_engine(101)
        raw = random.Random(22).randbytes(65 * 9)
        stream.update(model, raw[: 64 * 9])
        for training in (True, False):
            model.model.train(training)
            before = model.digest()
            trace = d.capture(model, bytearray(raw))
            self.assertEqual(model.digest(), before)
            self.assertEqual(len(trace), 65 * 64)
        with torch.no_grad():
            rows = engine.as_windows(raw)
            z = torch.cat([model.model(b[:, :-1]) for b in rows.split(64)])
            values, ids = z.double().sort(descending=True, stable=True)
            packed = torch.tensor(list(trace)).reshape(65, 8, 8)
            self.assertTrue(torch.equal(packed[:, :, :4], ids[:, :, :4]))
            q = (values[:, :, :4] / 2).softmax(-1)
            masses = packed[:, :, 4:]
            self.assertTrue(bool((masses > 0).all() and (masses.sum(-1) == 255).all()))
            self.assertLess(float((masses - 1 - 251 * q).abs().max()), 1)

    def test_ties_including_cutoff_and_extreme_teacher(self):
        logits = torch.zeros(1, 8, 256)
        logits[0, 1, [91, 88]] = 5
        logits[0, 2, 255] = 1e6
        trace = d._encode(logits)
        self.assertEqual(trace[:8], bytes([0, 1, 2, 3, 64, 64, 64, 63]))
        self.assertEqual(trace[8:12], bytes([88, 91, 0, 1]))
        self.assertEqual(trace[16:24], bytes([255, 0, 1, 2, 252, 1, 1, 1]))

    def test_every_prefix_independent_of_label_and_suffix(self):
        model = stream.new_engine(202)
        row = b"Abcdefgh!"
        raw = row + b"".join(row[:i] + bytes(255 - x for x in row[i:]) for i in range(1, 9))
        trace = d.capture(model, raw)
        with torch.no_grad():
            logits = model.model(engine.as_windows(raw)[:, :-1])
        for n in range(1, 9):
            self.assertTrue(torch.equal(logits[0, :n], logits[n, :n]))
            self.assertEqual(trace[: n * 8], trace[n * 64 : n * 64 + n * 8])

    def test_capture_rejects_invalid_and_restores_mode_on_failure(self):
        model = stream.new_engine(101)
        model.model.train()
        before = model.digest()

        def bad(batch):
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(model.model.training)
            self.assertEqual(batch.shape, (1, 8))
            return torch.full((1, 8, 256), float("nan"))

        with patch.object(model.model, "forward", side_effect=bad):
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                d.capture(model, bytes(9))
        self.assertEqual(model.digest(), before)
        for raw in (b"", bytes(10), "a" * 9):
            with self.assertRaises(ValueError):
                d.capture(model, raw)

    def test_wire_rejects_bad_length_ids_and_probabilities(self):
        d.validate(TRACE, 4)
        for invalid in (
            TRACE[:-1], TRACE + b"0", bytes([12]) + TRACE[1:],
            TRACE[:4] + bytes([100]) + TRACE[5:],
            TRACE[:4] + bytes([101, 90, 64, 0]) + TRACE[8:],
            TRACE[:4] + bytes([80, 101]) + TRACE[6:],
        ):
            with self.assertRaises(ValueError):
                d.validate(invalid, 4)


class Objective(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(123)
        self.z = torch.randn(68, 8, 256, generator=rng, requires_grad=True)
        self.y = torch.randint(256, (68, 8), generator=rng)

    def compute(self, role, trace=None, mask=None):
        loss = d._loss(self.z, self.y, role, d._targets(role, trace, mask), mask)
        return loss.item(), torch.autograd.grad(loss, self.z)[0]

    def test_hard_controls_match_repeated_rows(self):
        for role, weight in (("W", 4), ("W2", 2)):
            value, gradient = self.compute(role)
            z = torch.cat([self.z] + [self.z[-4:]] * (weight - 1))
            y = torch.cat([self.y] + [self.y[-4:]] * (weight - 1))
            loss = F.cross_entropy(z.reshape(-1, 256), y.flatten())
            self.assertAlmostEqual(value, loss.item(), delta=2e-6)
            torch.testing.assert_close(gradient, torch.autograd.grad(loss, self.z)[0])

    def test_soft_kl_and_detached_norm_against_independent_double_oracle(self):
        value, actual = self.compute("T", TRACE)
        z = self.z.double()
        labels = F.one_hot(self.y, 256).double()
        hard = -(labels * z.log_softmax(-1)).sum(-1)
        q = torch.tensor([101, 80, 45, 29], dtype=torch.double) / 255
        p = (z[-4:, :, [91, 12, 200, 0]] / 2).softmax(-1)
        combined = hard[-4:] + 4 * (q * (q / p).log()).sum(-1)
        gh = torch.autograd.grad(hard.sum(), z, retain_graph=True)[0][-4:]
        gc = torch.autograd.grad(combined.sum(), z, retain_graph=True)[0][-4:]
        scale = gh.norm(dim=-1) / gc.norm(dim=-1)
        oracle = (hard[:64].sum() + 2 * (combined * scale).sum()) / 576
        self.assertAlmostEqual(value, oracle.item(), delta=2e-6)
        expected = torch.autograd.grad(oracle, z)[0]
        torch.testing.assert_close(actual.double(), expected, atol=2e-9, rtol=1e-5)

    def test_right_argmax_still_changes_direction_at_matched_strength(self):
        self.y[-4:].fill_(91)
        _, hard = self.compute("W2")
        _, soft = self.compute("T", TRACE)
        torch.testing.assert_close(soft[:64], hard[:64], atol=0, rtol=0)
        torch.testing.assert_close(soft.norm(dim=-1), hard.norm(dim=-1), atol=1e-9, rtol=1e-6)
        self.assertTrue(bool(((soft - hard)[-4:].norm(dim=-1) > 1e-6).all()))

    def test_sham_uses_supplied_targets_and_omission_substitutes_only_selected_rows(self):
        _, soft = self.compute("T", TRACE)
        _, sham = self.compute("H", TRACE)
        _, hard = self.compute("W2")
        _, leave = self.compute("L", TRACE, [False, True, False, True])
        torch.testing.assert_close(sham, soft, atol=0, rtol=0)
        torch.testing.assert_close(leave[-4::2], soft[-4::2], atol=0, rtol=0)
        torch.testing.assert_close(leave[-3::2], hard[-3::2], atol=0, rtol=0)

    def test_smoothing_is_teacher_free_and_strength_matched(self):
        _, smooth = self.compute("S")
        _, hard = self.compute("W2")
        expected = self.z[-4:].softmax(-1) - 0.9 * F.one_hot(self.y[-4:], 256) - 0.1 / 256
        torch.testing.assert_close(smooth.norm(dim=-1), hard.norm(dim=-1), atol=1e-9, rtol=1e-6)
        torch.testing.assert_close(F.normalize(smooth[-4:], dim=-1), F.normalize(expected, dim=-1))


class Integration(unittest.TestCase):
    def test_actual_update_fused_fresh_ce_schedule_and_no_veto(self):
        model = stream.new_engine(303)
        trainer = model.bi
        for tick in (401, 513, 625, 736):
            trainer.step_n = trainer.t = tick - 1
            before = trainer.total_flip_count
            with (
                patch.object(F, "cross_entropy", wraps=F.cross_entropy) as ce,
                patch.object(trainer, "finish", wraps=trainer.finish) as finish,
            ):
                result = d.update(model, bytes(68 * 9), "T", TRACE)
            self.assertEqual([call.args[0].shape for call in ce.call_args_list], [(512, 256), (32, 256)])
            finish.assert_called_once_with(model.model, done=tick / 736)
            self.assertEqual(result["step"], tick)
            self.assertEqual(result["eta"], stream.POST_A_ETA)
            self.assertEqual(result["lrs"], [0.001, 0.0003])
            self.assertEqual(result["vetoed"], 0)
            self.assertEqual(result["committed"], trainer.total_flip_count - before)
            self.assertEqual(result["proposed"], result["committed"])

    def test_bad_clocks_doses_and_controls_rejected_before_mutation(self):
        model = stream.new_engine(101)
        for step, rows, role, trace, mask in (
            (399, 68, "T", TRACE, None), (736, 68, "T", TRACE, None),
            (400, 64, "T", TRACE, None), (400, 68, "T", TRACE[1:], None),
            (400, 68, "X", None, None), (400, 68, "H", None, None),
            (400, 68, "W2", TRACE, None), (400, 68, "T", TRACE, [False] * 4),
            (400, 68, "L", TRACE, [0] * 4), (400, 68, "L", TRACE, [True]),
        ):
            model.bi.step_n = model.bi.t = step
            before = model.digest()
            with self.assertRaises(ValueError):
                d.update(model, bytes(rows * 9), role, trace, mask)
            self.assertEqual(model.digest(), before)
