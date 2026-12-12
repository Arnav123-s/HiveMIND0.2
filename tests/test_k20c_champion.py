"""K20c invariants using the same W13 small checkpoint fixture as the store tests."""
import hashlib
import io

import numpy as np
import pytest
import torch

from test_update_store import DATA, OTHER, check, factory, us

head = us.k20c_champion
ARM = "integrated"


@pytest.mark.parametrize("fixed", [True, False])
@pytest.mark.parametrize("cut", [1, 2, 4, 127, 128, 255, 511])
def test_changed_suffix_and_other_rows_are_invisible(factory, fixed, cut):
    s = factory(arm="fixed" if fixed else ARM)
    x = torch.randint(256, (2, 512))
    y = x.clone()
    y[0, cut:] ^= 255
    y[1] ^= 255
    with torch.no_grad():
        assert not s.read(x)[:, 0].count_nonzero()  # null slot
        assert torch.equal(s.model(x)[0, :cut], s.model(y)[0, :cut])
        read = s.read.serving()
        raw = bytes(x[0].tolist())
        assert read(raw)[:cut].tobytes() == read(raw[:cut]).tobytes()
        assert read(raw)[-1:].tobytes() == read(raw, last=True).tobytes()


def test_distant_value_and_null(factory):
    s = factory(arm="fixed")
    # Repeated four-byte history maps the final query to a slot 500 bytes away.
    x = torch.arange(512).remainder(255)[None]
    x[0, -4:] = x[0, :4]
    y = x.clone()
    y[0, 4] = 237
    assert not torch.equal(s.read(x)[0, -1], s.read(y)[0, -1])
    for n in (0, 513):
        with pytest.raises(ValueError):
            s.read(torch.zeros(1, n, dtype=torch.long))


@pytest.mark.parametrize("arm", ["bare", "fixed", ARM])
@pytest.mark.parametrize("stop", [1, 4, 7])
def test_resume_replay_rollback_and_next_update(factory, arm, stop):
    s = factory(arm=arm)
    base = s.state()
    s.advance(DATA)
    first = s.save()
    before = s.state()
    expected = s.advance(OTHER, replay=True)
    final = s.state()
    key = s.save()
    with torch.no_grad():
        logits = s.model(torch.arange(128)[None]).numpy().tobytes()
    s.rollback(first)
    check(s, before)
    prefix = s.advance(OTHER, replay=True, stop=stop)
    s.save()
    t = factory(arm=arm)
    with pytest.raises(ValueError, match="wrong stream"):
        t.advance(DATA)
    assert prefix + t.advance(OTHER) == expected
    check(t, final)
    with torch.no_grad():
        assert logits == t.model(torch.arange(128)[None]).numpy().tobytes()
    # The interrupted trajectory has different parent IDs but identical learned state.
    t.save()
    t.rollback(key)
    check(t, final)
    next_loss = t.advance(DATA)
    next_state = t.state()
    u = factory(arm=arm)
    assert next_loss == u.advance(DATA)
    check(u, next_state)
    u.rollback()
    check(factory(arm=arm), base)


@pytest.mark.parametrize("arm", ["bare", "fixed", ARM])
def test_paired_session(factory, arm):
    data = np.random.default_rng(1).bytes(8193)
    s = factory(arm=arm, paired=True)
    with pytest.raises(ValueError, match="fresh"):
        s.advance(data, replay=True)
    losses = s.advance(data)
    state = s.state()
    assert s.cursor == 8192 and s.step == 8
    s.rollback()
    prefix = s.advance(data, stop=3)
    s.save()
    t = factory(arm=arm, paired=True)
    assert prefix + t.advance(data) == losses
    check(t, state)
    t.save()
    check(factory(arm=arm, paired=True), state)


def test_full_width_voting_and_immutable_identity(factory):
    s, f = factory("s", arm=ARM), factory("f", arm="fixed")
    assert s.read.draw == f.read.draw
    assert torch.equal(f.read.bits, torch.eye(32, dtype=torch.uint8))
    assert f.read.vote is None
    assert torch.equal(f.read.alpha, s.read.alpha) and torch.equal(f.read.beta, s.read.beta)
    fixed = f.read.layer.weight.detach().clone()
    initial = s.read.bits.clone()
    for _ in range(6):
        f.advance(DATA)
        s.advance(DATA)
    assert torch.equal(fixed, f.read.layer.weight)
    assert s.read.vote.flips > 0
    assert ((initial != s.read.bits).any(0)[1::2]).any()
    assert s.read.vote.evid[0].shape == initial.shape
    assert all((p != q).any() for p, q in ((f.read.alpha, s.read.alpha), (f.read.beta, s.read.beta)))


def test_mode_and_seed_bound_at_base(factory):
    s = factory(arm=ARM)
    for kwargs in ({}, {"arm": "fixed"}, {"arm": ARM, "seed": 1}, {"arm": ARM, "paired": True}):
        with pytest.raises(ValueError, match="wrong K20c"):
            factory(**kwargs)
    assert s.head == us.BASE
    assert s.max_bytes > us.MAX_BYTES == factory("old").max_bytes == 262144


@pytest.mark.parametrize("field,bad", [
    ("k20c_alpha", -1), ("k20c_fast", -128), ("k20c_beta_exp_avg_sq", -1),
    ("k20c_alpha_step", 0), ("k20c_governor", np.nan), ("k20c_flips", 999999),
    ("k20c_bits", None), ("config", "0"*64),
])
def test_invalid_head_rejected_with_fresh_digest(factory, field, bad):
    s = factory(arm=ARM)
    s.advance(DATA)
    state = s.state()
    if bad is None:
        state[field] = state[field][:, :-1]
    else:
        state[field].flat[0] = bad
    stream = io.BytesIO()
    np.savez(stream, parent=s.head, **state)
    raw = stream.getvalue()
    with pytest.raises(ValueError):
        s._decode(raw, hashlib.sha256(raw).hexdigest())


def test_checked_clocks_and_rejected_publication(factory):
    s = factory(arm=ARM)
    base = s.state()
    s.advance(DATA)
    with pytest.raises(ValueError, match="evaluation"):
        s.save(evaluate=lambda _: False)
    check(s, base)
    s.read.vote.flips = 2**64 - 1
    with pytest.raises(OverflowError):
        s.advance(DATA)
    check(factory(arm=ARM), base)
    opt = s.read.vote.opt
    for p, state in opt.state.items():
        p.grad = torch.ones_like(p)
        state["step"].fill_(2**53)
    opt.step()
    assert all(st["step"].item() == 2**53 + 1 for st in opt.state.values())
