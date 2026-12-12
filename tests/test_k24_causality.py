"""Causality checks on the full K24 graph using synthetic bytes only."""
import inspect

import pytest
import torch

from training.experiments.k24.vote import SignedVote
from training.experiments.train import Tiny, chunked_margin_gated_loss


@pytest.fixture
def trained():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2401)
            model = Tiny(3, 64)
            trainer = SignedVote(model, 2401)
            batch = torch.randint(256, (1025,)).unfold(0, 513, 512)
            loss, _, trainer.margin_scale = chunked_margin_gated_loss(
                model, batch[:, :-1], batch[:, 1:]
            )
            trainer.step(loss, done=0.0)
            assert trainer.flips and any(q.any() for q in trainer.slow)
            yield model.eval(), trainer, torch.randint(256, (2, 512))
    finally:
        torch.set_num_threads(threads)


@torch.no_grad()
def test_stock_graph_serves_bytes_only(trained):
    model, _, x = trained
    for predict in (model.forward, model.next_piece, model.hidden):
        assert tuple(inspect.signature(predict).parameters) == ("x",)
    reference = Tiny(3, 64).eval()
    reference.load_state_dict(model.state_dict(), strict=True)
    logits = model.next_piece(x)
    assert logits.shape == (2, 512, 256) and logits.dtype == torch.float32
    assert torch.equal(logits, reference(x))


@torch.no_grad()
def test_every_prefix_after_signed_update(trained):
    model, _, x = trained
    row = x[:1]
    expected = model(row)
    # At cut k, the target for logit k-1 and every later byte changes.
    for k in range(1, 512):
        altered = row.clone()
        altered[:, k:] ^= 255
        observed = model(altered)
        assert torch.equal(expected[:, :k], observed[:, :k]), k
        assert not torch.equal(expected[:, k], observed[:, k]), k


@torch.no_grad()
def test_no_information_crosses_512_byte_rows(trained):
    model, _, x = trained
    expected = model(x)
    for i in (0, 1):
        altered = x.clone()
        altered[i] ^= 255
        observed = model(altered)
        assert torch.equal(expected[1 - i], observed[1 - i])
        assert not torch.equal(expected[i], observed[i])


@torch.no_grad()
def test_fast_and_slow_counters_are_training_only(trained):
    model, trainer, x = trained
    expected = model(x)
    for counters in (trainer.slow, trainer.evid):
        for tensor in counters:
            tensor.neg_()
        assert torch.equal(expected, model(x))
        for tensor in counters:
            tensor.neg_()
