"""K19 capture and optimizer checks against the real causal Tiny model."""

import random
import unittest
from unittest.mock import patch

from training.experiments import k14_contract as c
from training.experiments.k13 import data, engine
from training.experiments.k19 import distill

torch = engine.torch


class Distillation(unittest.TestCase):
    def test_capture_matches_ordinary_predictions_and_preserves_state(self):
        model = c.new_engine(101)
        raw = random.Random(22).randbytes(65 * 9)
        c.update(model, raw[: 64 * 9])
        for training in (True, False):
            model.model.train(training)
            digest = model.digest()
            trace = distill.capture(model, bytearray(raw))
            self.assertEqual(model.digest(), digest)
            self.assertEqual(len(trace), 65 * 8)
            score = c.evaluate(model, raw)
            self.assertEqual(data.sha(trace), score["prediction_sha256"])

    def test_all_prefixes_ignore_future_bytes(self):
        model = c.new_engine(202)
        row = b"Abcdefgh!"
        # For t = 0..7, change every unseen byte, including the label at t+1.
        raw = row + b"".join(row[:n] + bytes(255 - x for x in row[n:]) for n in range(1, 9))
        trace = distill.capture(model, raw)
        with torch.no_grad():
            logits = model.model(engine.as_windows(raw)[:, :-1])
        for n in range(1, 9):
            self.assertTrue(torch.equal(logits[0, :n], logits[n, :n]))
            self.assertEqual(trace[:n], trace[n * 8 : n * 8 + n])

    def test_lowest_tie_and_failure_restores_mode(self):
        model = c.new_engine(101)
        x = torch.zeros((1, 8, 256))
        x[:, :, [17, 212]] = 3

        def tied(batch):
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(model.model.training)
            self.assertEqual(batch.shape, (1, 8))
            return x

        with patch.object(model.model, "forward", side_effect=tied):
            self.assertEqual(distill.capture(model, bytes(9)), bytes([17]) * 8)
            x[0, 0, 1] = float("nan")
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                distill.capture(model, bytes(9))
        self.assertTrue(model.model.training)
        for raw in (b"", bytes(10)):
            with self.assertRaises(ValueError):
                distill.capture(model, raw)

    def check_objective(self, hard_only):
        model = c.new_engine(101)
        model.bi.step_n = model.bi.t = 400
        raw = random.Random(33).randbytes(68 * 9)
        x = engine.as_windows(raw)
        labels = x[:, 1:]
        trace = labels[64:] if hard_only else (labels[64:] + 71) % 256
        # Independent oracle: materialize 80 rows and run a single mean CE.
        with torch.no_grad():
            scores = model.model(x[:, :-1]).double()
            logits = torch.cat([scores] + [scores[64:]] * 3)
            y = torch.cat([labels, labels[64:], trace, trace])
            expected = engine.F.cross_entropy(logits.reshape(-1, 256), y.flatten())
        result = distill.update(model, raw, trace.byte().numpy().tobytes())
        self.assertAlmostEqual(result["loss"], expected.item(), delta=2e-5)
        self.assertEqual(result["step"], 401)
        self.assertGreater(model.model.tok.weight.grad.abs().sum().item(), 0)

    def test_weighted_loss_all_positions(self):
        self.check_objective(False)

    def test_hard_only_matches_fourfold_replay(self):
        self.check_objective(True)

    def test_schedule_and_unrestricted_votes(self):
        model = c.new_engine(303)
        trainer = model.bi
        for tick in (401, 513, 625, 736):
            trainer.step_n = trainer.t = tick - 1
            before = trainer.total_flip_count
            with (
                patch.object(trainer, "_vote_evidence", wraps=trainer._vote_evidence) as votes,
                patch.object(trainer, "finish", wraps=trainer.finish) as finish,
            ):
                result = distill.update(model, bytes(68 * 9), bytes(32))
            finish.assert_called_once_with(model.model, done=tick / 736)
            self.assertEqual([v.args[2] for v in votes.call_args_list], [c.POST_A_ETA] * 12)
            self.assertEqual(result["lrs"], [0.001, 0.0003])
            self.assertEqual(result["vetoed"], 0)
            self.assertEqual(result["committed"], trainer.total_flip_count - before)
            self.assertEqual(result["proposed"], result["committed"])

    def test_reject_bad_clocks_and_doses_before_training(self):
        model = c.new_engine(101)
        for step, rows, size in (
            (399, 68, 32),
            (736, 68, 32),
            (400, 64, 32),
            (400, 68, 31),
            (400, 68, 33),
        ):
            model.bi.step_n = model.bi.t = step
            before = model.digest()
            with self.assertRaises(ValueError):
                distill.update(model, bytes(rows * 9), bytes(size))
            self.assertEqual(model.digest(), before)
