"""Faults and long-lived clocks at the same store boundary as the W13 tests."""
import hashlib
import io
import itertools
import numpy as np
import pytest
import torch

from test_update_store import DATA, OTHER, _tiny_store, us

MODES = [dict(k20c=a, k24=b) for a, b in itertools.product((False, True), repeat=2)]


@pytest.fixture(params=MODES, ids=["off", "k24", "k20c", "stack"])
def make(request, tmp_path, monkeypatch):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        factory = _tiny_store(tmp_path, monkeypatch)
        try:
            yield lambda init=False, **kw: factory(initialize=init, **request.param, **kw)
        finally:
            torch.set_num_threads(previous)


def receipt(s):
    return dict(expected_parent=s.head, request_id=(s.uuid, s.sequence + 1))


def exact(s):
    state = {k: (v.shape, v.dtype, v.tobytes()) for k, v in s.state().items()}
    with torch.no_grad():
        for t in (64, 512):
            x = torch.arange(t+1) % 256
            logits = s.model(x[:-1][None])[0]
            state[t] = (logits.numpy().tobytes(), torch.nn.functional.cross_entropy(
                logits.double(), x[1:]).numpy().tobytes())
    return state


def apply(s, data, **options):
    request = receipt(s)
    losses = s.advance(data, **request, **options)
    return losses, s.save(**request)


@pytest.mark.parametrize("start", [2**24-8, 2**24, 2**32, 2**53+8])
def test_exact_clock_replay_and_rollback(make, start):
    s = make(True)
    s.step, s.cursor, s._saved_step = start, start * 128, start
    for k, t in s._tensors():
        if k.endswith("_step"):
            t.fill_(start)
    losses, first = apply(s, DATA)
    state = exact(s)
    r = make()
    assert exact(r) == state
    with np.load(s.folder / (first + ".npz"), allow_pickle=False) as z:
        assert z["schema"].item() == "sw9-2"
        for k in z.files:
            if k.endswith("_step") or k in ("step", "cursor", "start_cursor", "sequence", "replay", "phase"):
                assert z[k].dtype == np.dtype("<u8")
            if k.endswith("_step") or k == "step":
                assert z[k].item() == start + 8
    cont, second = apply(r, OTHER, replay=True)
    uninterrupted = exact(r)
    request = receipt(r)
    rolled = r.rollback(first, **request)
    assert rolled not in (first, second) and r.sequence == 3 and exact(r) == state
    assert r.rollback(first, **request) == rolled and exact(make()) == state
    prefix, _ = apply(r, OTHER, stop=4, replay=True)
    r = make()
    assert r.pending_session().tail == OTHER[512:]
    suffix, _ = apply(r, None)
    assert prefix + suffix == cont and exact(r) == uninterrupted == exact(make())
    assert r.step == start + 16
    assert len(losses) == 8 and r.pending_session().tail == OTHER[768:]


def test_refuse_overflow_before_mutation(make):
    s = make(True)
    for step, cursor in ((2**64-8, 0), ((2**64-1024)//128, 2**64-1024)):
        s.step, s.cursor, s._saved_step = step, cursor, step
        for k, t in s._tensors():
            if k.endswith("_step"):
                t.fill_(step)
        before = exact(s)
        with pytest.raises(OverflowError):
            s.advance(DATA, **receipt(s), observe=lambda _: pytest.fail("late refusal"))
        assert exact(s) == before
    s.reload()
    opt = s.update.opt
    last = opt.state[s.update.alpha[-1]]["step"]
    last.fill_(2**64-1)
    before = exact(s)
    with pytest.raises(OverflowError):
        opt.step()
    assert exact(s) == before


def test_requests_fail_closed(make):
    with pytest.raises(ValueError):
        make()
    s = make(True)
    with pytest.raises(ValueError):
        make(True)
    with pytest.raises(TypeError):
        s.advance(DATA)
    request = receipt(s)
    expected = s.advance(DATA, **request)
    first = s.save(**request)
    before = exact(s)
    r = make()
    assert r.save(**request) == first
    with pytest.raises(ValueError, match="no pending input"):
        r.advance(None, **receipt(r))
    assert r.advance(DATA, **request, observe=lambda _: pytest.fail("duplicate update")) == expected
    assert r.save(**request) == first
    for data, options in [(OTHER, {}), (DATA, {"stop": 3}), (DATA, {"replay": True})]:
        with pytest.raises(ValueError):
            r.advance(data, **request, **options)
        assert before == exact(r)
    with pytest.raises(ValueError):
        r.advance(DATA, **receipt(r))  # wrong boundary byte
    apply(r, OTHER)
    with pytest.raises(ValueError):
        s.advance(OTHER[:-1]+b'x', **receipt(s), observe=lambda _: pytest.fail("stale update"))
    with pytest.raises(ValueError):
        r.advance(DATA, **request)
    assert r.sequence == 2


def test_intent_recovery_and_lost_resume_ack(make, monkeypatch):
    s = make(True)
    apply(s, DATA)
    _, partial = apply(s, OTHER, replay=True, stop=3)
    req = receipt(s)
    with monkeypatch.context() as patch:
        def fail(_):
            raise OSError("HEAD rename refused")
        patch.setattr(s, "_publish", fail)
        with pytest.raises(OSError, match="HEAD rename"):
            apply(s, None)
    assert s.head == partial and not (s.folder / "INTENT").exists()
    assert len(list(s.folder.glob("*.npz"))) == 2
    expected, key = apply(s, None)
    r = make()
    assert r.advance(None, **req) == expected
    assert r.save(**req) == key
    assert r.step == 16 and r.sequence == 3


def test_rehashed_poison_and_flag_mismatch(make, tmp_path, monkeypatch):
    s = make(True)
    _, key = apply(s, DATA)
    before = exact(s)
    wrong = dict(k20c=not bool(s.flags & 1), k24=bool(s.flags & 2))
    with pytest.raises(ValueError):
        _tiny_store(tmp_path, monkeypatch)(initialize=False, **wrong)
    with np.load(s.folder / (key + ".npz"), allow_pickle=False) as archive:
        state = dict(archive)
    poisons = dict(adam_45_step=np.array(8., np.float32), adam_46_exp_avg_sq=-1,
                   original=255, cursor=7, flags=20, alpha_44=0, beta_45=0, phase=0,
                   k20c_alpha_step=0, k20c_bits=2, k24_45_slow=32513, k24_45_bits=2,
                   k24_45_governor=np.nan, k20c_alpha_exp_avg_sq=-1,
                   reservoir=np.zeros(262145, np.uint8))
    for field, bad in poisons.items():
        if field not in state:
            continue
        buf = io.BytesIO()
        value = bad if isinstance(bad, np.ndarray) else np.full_like(state[field], bad)
        np.savez_compressed(buf, **{**state, field: value})
        raw = buf.getvalue()
        digest = hashlib.sha256(raw).hexdigest()
        (s.folder / (digest + ".npz")).write_bytes(raw)
        with pytest.raises(ValueError):
            s.rollback(digest, **receipt(s))
        assert s.head == key and exact(s) == before


def test_fallible_live_swap_and_rejection(make):
    class Engine:
        reject = False

        def swap_last_block(self, data):
            self.data = data and {k: v.detach().numpy().tobytes() for k, v in data.items()}
            if self.reject:
                self.reject = False
                raise ValueError("invalid swap")

    engine = Engine()
    s = make(True, engine=engine)
    _, key = apply(s, DATA)
    saved = exact(s), engine.data
    for op in ("learn", "rollback", "reject"):
        request = receipt(s)
        engine.reject = op != "reject"
        with pytest.raises(ValueError, match="invalid swap|evaluation rejected"):
            if op == "rollback":
                s.rollback(**request)
            else:
                s.advance(OTHER, **request)
                s.save(**request, evaluate=lambda staged: False)
        assert make().head == key and (exact(s), engine.data) == saved


def test_k24_signed_trace_survives_real_crossing():
    k = us.k26
    bank = k.Votes("k24", torch.zeros(8, 8, dtype=torch.uint8), 8, 7, True)
    bank.fast.fill_(63)
    bank.slow.fill_(256)
    bank.vote(-torch.eye(8), 1., 0., torch.Generator().manual_seed(8), torch.Generator().manual_seed(9))
    assert bank.flips.item() > 0
    assert torch.all(bank.fast[bank.bits.bool()] == 32)
    # 256 + (256*63 - 256) / 128, using pre-reset f.
    assert torch.all(bank.slow == 380)


def test_k20c_causality_and_distant_read():
    torch.manual_seed(8)
    x = torch.arange(256)[None]
    z = torch.randn(256, 32)
    w = torch.eye(32)
    delta = us.k26.read_delta(x, z, w)
    assert torch.count_nonzero(delta[:, 0]) == 0
    y = x.clone()
    y[:, 200:] = 7
    assert torch.equal(us.k26.read_delta(y, z, w)[:, :200], delta[:, :200])
    y = x.clone()
    y[:, 2] = 33
    assert not torch.equal(us.k26.read_delta(y, z, w)[:, -1], delta[:, -1])


@pytest.mark.parametrize("step", [4, 2**24, 2**24+1])
def test_legacy_migration_checked_before_conversion(tmp_path, monkeypatch, step):
    with torch.random.fork_rng(devices=[]):
        factory = _tiny_store(tmp_path, monkeypatch)
        s = factory(initialize=True)
        old = factory("previous")
        phase = 1 + (step-1) % 8
        old.advance(DATA, stop=phase)
        fields = old.state()
        for name in ("flags", "phase", "start_cursor", "original", "mode"):
            del fields[name]
        fields.update(schema=np.array("sw9-1"), step=np.int64(step), cursor=np.int64(128*step),
                      replay=np.int64(0), parent=np.array(us.BASE))
        for j in range(45, 48):
            fields[f"adam_{j}_step"] = np.float32(step)
        path = tmp_path / "verified.npz"
        np.savez(path, **fields)
        raw = path.read_bytes()
        key = hashlib.sha256(raw).hexdigest()
        for bad in (None, OTHER):
            with pytest.raises(ValueError):
                s.migrate(path, key, bad, **receipt(s))
        if step > 2**24:
            with pytest.raises(ValueError, match="legacy Adam clock"):
                s.migrate(path, key, DATA, **receipt(s))
            assert s.head == us.BASE
        else:
            s.migrate(path, key, DATA, **receipt(s))
            s = factory(initialize=False)
            assert s.step == step and s.pending_session().tail == DATA[phase*128:]
            apply(s, None if phase < 8 else OTHER)
            assert s.step == step + (8-phase if phase < 8 else 8)
        assert path.read_bytes() == raw
