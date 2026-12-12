"""S-W20 causal emission, matched initialization and hostile-control invariants."""

import pytest

torch = pytest.importorskip("torch")
from training.experiments import train
from training.experiments.w20.model import Hourglass, make_trainer
from training.experiments.w20.stream import stream_logits


@pytest.fixture(autouse=True)
def _deterministic():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(3101)
            yield
    finally:
        torch.set_num_threads(threads)


def test_rejects_wrong_wiring_and_context():
    with pytest.raises(ValueError):
        Hourglass(64)
    with pytest.raises(ValueError):
        Hourglass(8, layers=2)
    for length in (0, 513):
        with pytest.raises(ValueError):
            Hourglass(8)(torch.zeros(1, length, dtype=torch.long))


@pytest.mark.parametrize("stride", [8, 16])
@pytest.mark.parametrize("hostile", [False, True])
def test_incremental_reference_and_boundaries(stride, hostile):
    model = Hourglass(stride, hostile=hostile, layers=4, dim=32)
    if hostile:
        torch.nn.init.normal_(model.bias_head.weight, std=0.1)
    data = torch.randint(256, (2, 512))
    with torch.no_grad():
        full = model(data)
        assert torch.equal(full, model.next_piece(data))
        torch.testing.assert_close(full, stream_logits(model, data), rtol=0, atol=1e-4)
        for length in (1, stride, stride + 1, 2 * stride, 3 * stride + 5):
            prefix = data[:, :length]
            assert model.components(prefix)[1].size(1) == (length - 1) // stride
            torch.testing.assert_close(model(prefix), full[:, :length], rtol=0, atol=1e-5)
        other = data.clone()
        other[1].bitwise_xor_(255)
        assert torch.equal(model(other)[0], full[0])


@pytest.mark.parametrize("stride", [8, 16])
def test_slow_update_is_delayed_and_mixed_by_final_block(stride):
    model = Hourglass(stride)
    data = torch.randint(256, (2, 3 * stride + 1))
    h, delta, rope = model.components(data)
    logits = model.inject(h, delta, rope)
    effect = logits - model.inject(h, torch.zeros_like(delta), rope)
    assert effect[:, :stride].count_nonzero() == 0
    assert effect[:, stride].abs().max() > 1e-3
    assert (effect[:, stride] - effect[:, stride + 1]).abs().max() > 1e-3
    assert torch.equal(logits, torch.nn.functional.linear(model.hidden(data), model.tok.weight))
    loss, _, _ = model.loss(data[:, :-1], data[:, 1:])
    loss.backward()
    for block in model.blocks:
        for projection in block.qlinears():
            grad = projection.weight.grad
            assert grad.isfinite().all() and grad.norm() > 0


@pytest.mark.parametrize("stride", [8, 16])
def test_learned_hostile_is_exactly_a_group_logit_bias(stride):
    hostile = Hourglass(stride, hostile=True)
    torch.manual_seed(3101)
    fast = train.Tiny(3, 64)
    del fast.blocks[1]
    assert len(hostile.blocks) == 2
    assert hostile.bias_head.weight.count_nonzero() == 0
    x = torch.randint(256, (2, 4 * stride))
    y = torch.randint(256, x.shape)
    y[:, 3] = -100
    # With a zero projection the hostile loss must match the unmodified
    # trainer on just the two fast blocks, even with masked targets.
    loss, rho, scale = hostile.loss(x, y)
    ref, ref_rho, ref_scale = train.chunked_margin_gated_loss(fast, x, y)
    assert torch.equal(loss, ref) and (rho, scale) == (ref_rho, ref_scale)
    make_trainer(hostile).step(hostile.loss(x, y)[0])
    h, bias, rope = hostile.components(x)
    effect = hostile(x) - hostile.inject(h, torch.zeros_like(bias), rope)
    assert effect[:, :stride].count_nonzero() == 0
    assert bias.abs().max() > 1e-4
    torch.testing.assert_close(effect[:, stride:], bias.repeat_interleave(stride, 1),
                               rtol=0, atol=1e-6)


@pytest.mark.parametrize("stride", [8, 16])
def test_initial_tensors_and_rounding_draws_match(stride):
    models, trainers = [], []
    for build in (lambda: train.Tiny(3, 64), lambda: Hourglass(stride),
                  lambda: Hourglass(stride, hostile=True)):
        torch.manual_seed(3101)
        model = build()
        models.append(model)
        trainers.append(make_trainer(model, seed=3101))
    stock, candidate, hostile = models
    baseline, treatment, control = trainers
    assert stock.state_dict().keys() == candidate.state_dict().keys()
    for name, value in stock.state_dict().items():
        assert torch.equal(value, candidate.state_dict()[name])
    for i, layer in enumerate(hostile.qlinears()):
        j = i if i < 4 else i + 4
        assert torch.equal(layer.weight, stock.qlinears()[j].weight)
        assert torch.equal(control.evid[i], baseline.evid[j])
    x = torch.randint(256, (2, 64))
    y = torch.randint(256, x.shape)
    for model, trainer in zip(models, trainers):
        loss = model.loss(x, y) if model is not stock else train.chunked_margin_gated_loss(model, x, y)
        trainer.step(loss[0])
    for trainer in (treatment, control):
        assert torch.equal(trainer.rng.get_state(), baseline.rng.get_state())
