"""Compare to the original stock trainer and exercise both sides of the FP32 cliff."""
import io

import pytest
import torch

from training.experiments import train
from training.experiments.k20b.clocks import COUNTERS, MAX, Trainer
from training.experiments.k20b.model import Induction


def _trainer(treatment=False, stock=False):
    torch.manual_seed(29)
    model = (Induction if treatment else train.Tiny)(2, 32)
    if stock:
        return train.BiVote(model, seed=29, fast_sync=True, fast_ns3=True)
    return Trainer(model, seed=29, extra=treatment)


def _update(t, batch, i):
    loss, _, t.margin_scale = train.chunked_margin_gated_loss(t.model, batch[:, :-1], batch[:, 1:])
    t.step(loss, done=i / 768)


def _rows(n):
    return torch.randint(256, (n, 2, 65), generator=torch.Generator().manual_seed(18))


def test_untreated_stock_parity_and_shared_rounding():
    stock, control, extra = _trainer(stock=True), _trainer(), _trainer(True)
    for a, b in zip(control.evid, extra.evid[:-1], strict=True):
        assert torch.equal(a, b)
    independent = extra.extra_rng.get_state()
    for i, batch in enumerate(_rows(30)):
        for t in (stock, control, extra):
            _update(t, batch, i)
            assert torch.equal(stock.rng.get_state(), t.rng.get_state())
        assert not torch.equal(independent, extra.extra_rng.get_state())
        independent = extra.extra_rng.get_state()
        assert control.clocks() == dict(step_n=i + 1, flips=stock.flips, adam=i + 1)
        for attr in ("bits", "evid", "alpha", "beta"):
            for a, b in zip(getattr(stock, attr), getattr(control, attr), strict=True):
                assert torch.equal(a, b)
        for a, b in zip(stock.model.parameters(), control.model.parameters(), strict=True):
            assert torch.equal(a, b)
        params = [p for group in stock.opt.param_groups for p in group["params"]]
        for p, (m, v) in zip(params, control.opt.moments, strict=True):
            assert torch.equal(stock.opt.state[p]["exp_avg"], m)
            assert torch.equal(stock.opt.state[p]["exp_avg_sq"], v)
    assert control.flips > 0


@pytest.mark.parametrize("treatment", [False, True])
@pytest.mark.parametrize("base", [2**24 - 1, 2**63 + 17])
def test_exact_checkpoint_and_next_step(treatment, base):
    t, other = _trainer(treatment), _trainer(treatment)
    t.step_n = t.opt.steps = base
    a, b = _rows(2)
    _update(t, a, 0)
    f = io.BytesIO()
    torch.save(t.state_dict(), f)
    f.seek(0)
    other.load_state_dict(torch.load(f, weights_only=True))
    for x in t, other:
        _update(x, b, 1)
        assert x.step_n == x.opt.steps == base + 2
    torch.testing.assert_close(t.state_dict(), other.state_dict(), rtol=0, atol=0)


def test_overflow_refused_before_mutation():
    t = _trainer(True)
    t.step_n = t.opt.steps = MAX - 1
    _update(t, _rows(1)[0], 0)
    assert COUNTERS.unpack(t.state_dict()["counters"]) == (MAX, t.flips, MAX)
    rng = t.rng.get_state()
    with pytest.raises(OverflowError):
        t.begin()
    with pytest.raises(OverflowError):
        t.opt.step()
    t.step_n = t.opt.steps = 0
    t.flips = MAX
    with pytest.raises(OverflowError):
        t.finish()
    t.flips, t.opt.steps = 0, 1
    with pytest.raises(ValueError):
        t.begin()
    assert torch.equal(rng, t.rng.get_state())
