"""K24 counter trajectory, attribution controls and continuation preflight."""
import io

import pytest
import torch

from training.experiments.k24.vote import SignedVote
from training.experiments.train import BiVote, Tiny, chunked_margin_gated_loss


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def make(**options):
    torch.manual_seed(3101)
    return SignedVote(Tiny(1, 16), 3101, **options)


def update(vote):
    row = (torch.arange(130).reshape(2, 65) + vote.step_n) % 256
    loss, _, vote.margin_scale = chunked_margin_gated_loss(vote.model, row[:, :-1], row[:, 1:])
    vote.step(loss, vote.step_n / 416)


def exact(x, y):
    torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_disabled_equals_stock_every_update():
    off = make(enabled=False)
    torch.manual_seed(3101)
    stock = BiVote(Tiny(1, 16), fast=True, seed=3101)
    assert not off.slow and off.state_bytes() == stock.state_bytes()
    unused = off.slow_rng.get_state()
    for _ in range(12):
        update(stock)
        update(off)
        for name in ("bits", "evid", "alpha", "beta", "eta_mult", "flips"):
            exact(getattr(off, name), getattr(stock, name))
        exact(off.model.state_dict(), stock.model.state_dict())
        exact(off.opt.state_dict(), stock.opt.state_dict())
        exact(off.rng.get_state(), stock.rng.get_state())
    assert off.flips > 0
    exact(off.slow_rng.get_state(), unused)


@pytest.mark.parametrize("reset", [False, True])
def test_old_state_coupling_and_only_actual_crossings_reset(reset):
    v = make(reset=reset)
    v.bits[0][0, :8] = torch.tensor([0, 1, 0, 1, 0, 1, 1, 0])
    v.evid[0][0, :8] = torch.tensor([64, -64] * 4)
    v.slow[0][0, :8] = torch.tensor([-64 * 256, 64 * 256] * 4)
    u = torch.zeros_like(v.slow[0], dtype=torch.float32)
    u[0, :8] = torch.tensor([65, -65, 64, -64, 300, -300, 300, -300])
    mask = v._commit_evidence(0, u)
    assert mask[0, :8].tolist() == [True, True, False, False, True, True, False, False]
    assert v.bits[0][0, :8].tolist() == [1, 0, 0, 1, 1, 0, 1, 0]
    assert v.evid[0][0, :8].tolist() == [32, -32, 63, -63, 32, -32, 127, -127]
    q = [-63 * 256, 63 * 256]
    assert v.slow[0][0, :8].tolist() == (([0, 0] + q) * 2 if reset else q * 4)


@pytest.mark.parametrize("matched", [False, True])
def test_independent_rounding_against_signed_scalar_rule(matched):
    v = make(matched=matched)
    v.bits[0].zero_()
    q = v.slow[0]
    q.copy_(torch.arange(q.numel()).view_as(q) - 401)
    f = v.evid[0].double()
    s = q.double() / 256
    u = torch.full_like(s, -8.75)
    fast = u + ((0 if matched else s) - f) / 128
    slow = 256 * (s + (f - s) / 128)

    def rounded(x, seed):
        draw = torch.rand(x.shape, generator=torch.Generator().manual_seed(seed))
        return x.floor() + (draw < x - x.floor())

    v._commit_evidence(0, u.float())
    exact(v.evid[0], rounded(fast, 3102).to(torch.int8))
    exact(q, rounded(slow, 3103).to(torch.int16))


def test_slow_charge_after_256_steps():
    v = make()
    v.evid[0].fill_(64)
    u = torch.zeros_like(v.evid[0], dtype=torch.float32)
    for _ in range(256):
        v._commit_evidence(0, u)
        v.evid[0].fill_(64)
    charge = v.slow[0].double().mean().item() / (256 * 64)
    assert charge == pytest.approx(1 - (127 / 128)**256, abs=0.0001)


def test_fixed_storage_and_inference_independence():
    m = Tiny(3, 64)
    v = SignedVote(m, 3101)
    assert v.state_bytes() - BiVote.state_bytes(v) == 294912
    assert all(q.dtype == torch.int16 and not q.any() for q in v.slow)
    x = torch.arange(64)[None, :]
    logits = m(x)
    for q in v.slow:
        q.fill_(-125 * 256)
    exact(logits, m(x))


def test_stratified_sham_changes_only_slow():
    a, b = make(), make()
    for _ in range(4):
        update(a)
        update(b)
    before = a.state_dict()
    changed = a.shuffle(3101)
    assert changed == b.shuffle(3101) and changed >= 0.25
    after = a.state_dict()
    exact(after, b.state_dict())
    for q, shuffled, bits, fast in zip(before.pop("slow"), after.pop("slow"), a.bits, a.evid):
        for row, perm, labels in zip(q, shuffled, 3 * bits.int() + fast.sign()):
            for label in labels.unique():
                idx = labels == label
                exact(row[idx].sort().values, perm[idx].sort().values)
    exact(before, after)


@pytest.mark.parametrize("mode", [{}, {"reset": True}, {"matched": True}, {"enabled": False}])
def test_serialized_resume_bit_exact(mode):
    v = make(**mode)
    for _ in range(5):
        update(v)
    saved = v.state_dict()
    buf = io.BytesIO()
    torch.save(saved, buf)
    for _ in range(3):
        update(v)
    expected = v.state_dict()
    resumed = make(**mode)
    buf.seek(0)
    resumed.load_state_dict(torch.load(buf, weights_only=True))
    exact(resumed.state_dict(), saved)
    for _ in range(3):
        update(resumed)
    exact(resumed.state_dict(), expected)


@pytest.mark.parametrize("corrupt", ["arm", "adam", "clock", "slow", "weight", "moment"])
def test_reject_corrupt_snapshot_before_mutation(corrupt):
    v = make()
    update(v)
    saved = v.state_dict()
    if corrupt == "arm":
        saved["config"] = make(reset=True).state_dict()["config"]
    if corrupt == "adam":
        saved["optimizer"]["state"][0]["step"].add_(1)
    if corrupt == "clock":
        saved["step_n"] = 2**24
    if corrupt == "slow":
        saved["slow"][0][0, 0] = -32768
    if corrupt == "weight":
        saved["bits"][0][0, 0] ^= 1
    if corrupt == "moment":
        saved["optimizer"]["state"][0]["exp_avg_sq"][0, 0] = -1
    before = v.state_dict()
    with pytest.raises(ValueError):
        v.load_state_dict(saved)
    exact(before, v.state_dict())


def test_trainer_refuses_449th_update():
    v = make()
    v.step_n = 448
    with pytest.raises(ValueError, match="clock"):
        v.finish()
    assert v.step_n == 448
