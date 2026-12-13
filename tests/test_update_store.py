"""S-W9 persistence contract on a small CPU model. No export required."""
import io
import multiprocessing
import os
from pathlib import Path
import sys

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training" / "experiments"))
import update_store as us

device = us.device
DATA = bytes(range(256)) * 4 + b"x"
OTHER = DATA[::-1]


def _tiny_store(tmp_path, monkeypatch):
    def load(directory, *, rescue, simd=None, lazy_prefix=False, low_ram=False):
        assert rescue and low_ram and not lazy_prefix
        m = device.train.Tiny(layers=2, dim=32)
        kernels = None
        if simd is not None:
            from update_kernels import UpdateKernels
            kernels = UpdateKernels(simd)
        u = device.AnchoredLastBlock(m, 7, kernels=kernels)
        with torch.no_grad():
            for b in u.bits:
                b.random_(2)
            u.install()
        return m, u, {"packed_sha256": "1" * 64}

    (tmp_path / "p3b_eval_slice.bin").write_bytes(bytes(2048))
    monkeypatch.setattr(device, "load", load)
    return lambda name="store", **kwargs: us.UpdateStore(tmp_path, tmp_path / name, **kwargs)


@pytest.fixture
def factory(tmp_path, monkeypatch):
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield _tiny_store(tmp_path, monkeypatch)
    finally:
        torch.set_num_threads(old)


def check(store, expected):
    state = store.state()
    assert state.keys() == expected.keys()
    for key in state:
        np.testing.assert_array_equal(state[key], expected[key], err_msg=key)


def _w13_state(store):
    """Keep the original receipt-free sw9-1-u64 fixture after the format upgrade."""
    state = store.state()
    for name in ("flags", "start_cursor", "phase", "mode", "original"):
        del state[name]
    state["schema"] = np.array("sw9-1-u64")
    return state


def _clock_snapshot(store, step, *, legacy=False, **overrides):
    """Seed a valid all-fresh cursor near a boundary without millions of updates."""
    state = _w13_state(store)
    dtype = np.int64 if legacy else np.uint64
    state.update(schema=np.array("sw9-1" if legacy else "sw9-1-u64"),
                 step=np.array(step, dtype), cursor=np.array(step * 128, dtype),
                 replay=np.array(0, dtype), source=np.array(us._sha(DATA)))
    for i in range(45, 48):
        state[f"adam_{i}_step"] = np.array(step, np.float32 if legacy else np.uint64)
    buf = io.BytesIO()
    np.savez(buf, parent=store.head, **(state | overrides))
    data = buf.getvalue()
    key = us._sha(data)
    (store.folder / (key + ".npz")).write_bytes(data)
    return key


@pytest.mark.parametrize("boundary", [2**24, 2**56])
def test_uint64_clocks_exact_through_boundary_and_resume(factory, boundary):
    store = factory()
    store.rollback(_clock_snapshot(store, boundary - 1))
    store.advance(DATA)
    store.save()
    assert store.step == boundary and store.cursor == boundary * 128
    uninterrupted = store.advance(OTHER)
    expected = store.state()
    store.reload()
    first = store.advance(OTHER, stop=1)
    key = store.save()
    with np.load(store.folder / (key + ".npz"), allow_pickle=False) as z:
        assert z["cursor"].item() == (boundary + 1) * 128
        for k in ("step", "adam_45_step", "adam_46_step", "adam_47_step"):
            assert z[k].dtype == np.uint64 and z[k].item() == boundary + 1
        assert z["cursor"].dtype == z["replay"].dtype == np.uint64
    resumed = factory()
    assert first + resumed.advance(OTHER) == uninterrupted
    check(resumed, expected)


@pytest.mark.parametrize("step", [2**24 - 4, 2**24])
def test_verified_legacy_migration_retains_original(factory, step, monkeypatch):
    store = factory()
    old = _clock_snapshot(store, step, legacy=True)
    original = (store.folder / (old + ".npz")).read_bytes()
    publication = store.rollback(old)
    store = factory()
    assert store.head == publication != old and store.restored_from == old
    if step % 8:
        with pytest.raises(ValueError, match="wrong stream"):
            store.advance(OTHER)
        with pytest.raises(ValueError, match="no new updates"):
            store.save()
        assert factory().head == publication
    store.advance(DATA)
    new = store.save()
    assert new != old and (store.folder / (old + ".npz")).read_bytes() == original
    store = factory()
    assert store.step == (step // 8 + 1) * 8
    assert store.state()["adam_45_step"].item() == store.step
    monkeypatch.setattr(us, "HISTORY", 1)
    store.advance(OTHER)
    store.save()
    assert (store.folder / (old + ".sw9-1")).read_bytes() == original
    store.rollback(old)
    assert factory().step == step


@pytest.mark.parametrize("step, overrides", [
    (2**24 + 1, {}), (2**24 + 2, {}),
    (8, {"adam_45_step": np.array(7.5, np.float32)}),
    (8, {"adam_47_step": np.array(8, np.float64)}),
    (8, {"cursor": np.array(1024, np.uint64)}),
])
def test_refuse_unsafe_legacy_clocks(factory, step, overrides):
    store = factory()
    key = _clock_snapshot(store, step, legacy=True, **overrides)
    with pytest.raises(ValueError):
        store.rollback(key)
    assert factory().head == us.BASE


def test_refuse_one_tick_mismatch_above_double_precision(factory):
    store = factory()
    key = _clock_snapshot(store, 2**56 + 1, adam_46_step=np.array(2**56, np.uint64))
    with pytest.raises(ValueError, match="Adam clock"):
        store.rollback(key)
    assert factory().head == us.BASE


def test_cursor_overflow_refused_before_any_window(factory):
    store = factory()
    # Seven fresh windows would fit. Refuse the whole eight-window request.
    store.rollback(_clock_snapshot(store, 2**57 - 8))
    before = store.state()
    with pytest.raises(OverflowError, match="uint64"):
        store.advance(DATA)
    check(store, before)
    store.advance(DATA, stop=7)
    key = store.save()
    with pytest.raises(OverflowError, match="uint64"):
        factory().advance(DATA)
    assert factory().head == key


def test_adam_uint64_maximum_refuses_without_partial_update():
    params = [torch.nn.Parameter(torch.ones(3)) for _ in range(2)]
    opt = device._CPUAdamW([dict(params=[p], lr=.1) for p in params])
    for p in params:
        p.grad = torch.ones_like(p)
    opt.state[params[1]]["step"].fill_(2**64 - 2)
    opt.step()
    assert opt.state[params[1]]["step"].item() == 2**64 - 1
    tensors = [*params, *(v for s in opt.state.values() for v in s.values())]
    original = [t.clone() for t in tensors]
    with pytest.raises(OverflowError, match="uint64"):
        opt.step()
    assert all(torch.equal(t, ref) for t, ref in zip(tensors, original, strict=True))


@pytest.mark.parametrize("stop", [1, 2, 4, 7])
def test_restart_during_replay_and_exact_rollback(factory, stop):
    store = factory()
    base = store.state()
    store.advance(DATA, replay=True)
    first = store.save()
    state = store.state()
    uninterrupted = store.advance(OTHER, replay=True)
    final = store.state()
    tokens = torch.arange(32)[None]
    with torch.no_grad():
        logits = store.model(tokens)
    store.rollback(first)
    check(store, state)
    prefix = store.advance(OTHER, replay=True, stop=stop)
    store.save()
    resumed = factory()
    with pytest.raises(ValueError, match="wrong stream"):
        resumed.advance(DATA)
    assert prefix + resumed.advance(OTHER) == uninterrupted
    check(resumed, final)
    assert torch.equal(logits, resumed.model(tokens))
    resumed.save()
    assert resumed.step == 16 and resumed.cursor == 14 * 128
    resumed.rollback(first)
    check(factory(), state)
    resumed.rollback()
    check(factory(), base)


def test_first_session_is_unmodified_w8b_and_reservoir_survives(factory):
    direct = factory("direct")
    losses = device.adapt(direct.model, direct.update, DATA)
    s = factory()
    assert s.advance(DATA) == losses
    for k, t in device.overlay(direct.update).items():
        assert torch.equal(t, device.overlay(s.update)[k])
    s.save()
    for _ in range(10):
        s.advance(OTHER)
        s.save()
    assert s.cursor == 88 * 128 and s.pool.shape == (64, 129)
    assert s.pool.ne(0).any(1).all()
    check(factory(), s.state())


def test_stale_parent_and_failed_evaluation_restore_live_state(factory):
    a, b = factory(), factory()
    a.advance(DATA)
    first = a.save()
    expected = a.state()
    with pytest.raises(ValueError, match="stale parent"):
        b.rollback()
    b.advance(OTHER)
    with pytest.raises(ValueError, match="stale parent"):
        b.save()
    assert b.head == first
    check(b, expected)
    a.advance(OTHER)
    with pytest.raises(ValueError, match="evaluation"):
        a.save(evaluate=lambda model: False)
    check(a, expected)
    check(factory(), expected)
    with pytest.raises(ValueError, match="holdout"):
        a.advance(DATA[:256] + bytes(769))
    with pytest.raises(ValueError):
        a.rollback("../bad")
    assert a.head == first


def test_reject_hash_corruption_and_recover_base(factory):
    store = factory()
    store.advance(DATA)
    first = store.save()
    store.advance(OTHER)
    current = store.save()
    path = store.folder / (first + ".npz")
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="hash"):
        store.rollback(first)
    assert factory().head == current
    (store.folder / "HEAD").write_text(first)
    with pytest.raises(ValueError, match="hash"):
        factory()
    recovered = factory(rollback_to=current)
    assert recovered.head not in (first, current)
    assert recovered.restored_from == current and recovered.sequence == 3
    check(recovered, store.state())
    publication = recovered.rollback()
    restarted = factory()
    assert restarted.head == publication != us.BASE
    assert restarted.restored_from == us.BASE and restarted.sequence == 4
    check(restarted, restarted._base)


@pytest.mark.parametrize("field,value", [
    ("base", "0"*64), ("packed", "0"*64), ("schema", "sw9-2"),
    ("adam_45_step", 0), ("adam_46_exp_avg_sq", -1), ("adam_47_exp_avg", np.nan),
    ("blocks.11.ln1.weight", 2), ("beta_44", 0), ("beta_47", 0), ("cursor", 9),
])
def test_reject_incompatible_state_even_with_recomputed_hash(factory, field, value):
    s = factory()
    s.advance(DATA)
    state = _w13_state(s)
    state[field][...] = value
    buf = io.BytesIO()
    np.savez(buf, **state, parent=s.head)
    data = buf.getvalue()
    key = us._sha(data)
    (s.folder / (key + ".npz")).write_bytes(data)
    with pytest.raises(ValueError):
        s.rollback(key)
    assert factory().head == us.BASE


def test_pruning_preserves_new_head_and_recent_history(factory, monkeypatch):
    monkeypatch.setattr(us, "HISTORY", 2)
    s = factory()
    keys = []
    for _ in range(4):
        s.advance(DATA)
        keys.append(s.save())
    assert {p.stem for p in s.folder.glob("*.npz")} == set(keys[-2:])
    publication = s.rollback(keys[-2])
    reopened = factory()
    assert reopened.head == publication and publication not in keys
    assert reopened.restored_from == keys[-2] and reopened.parent == keys[-1]
    assert {p.stem for p in s.folder.glob("*.npz")} == {publication, keys[-1]}


def _interrupt(store, stage):
    # Abrupt death leaves no Python finally blocks to clean up the transaction.
    count = 0
    def boundary():
        nonlocal count
        count += 1
        if count == stage:
            os._exit(73)

    sync, replace = os.fsync, os.replace
    def cut_sync(fd):
        boundary()
        sync(fd)
        boundary()

    def cut_rename(a, b):
        replace(a, b)
        boundary()

    os.fsync, os.replace = cut_sync, cut_rename
    store.save()


def _crash_matrix(tmp_path):
    # Five crash points each for the object and HEAD. Verify every tensor
    # and cursor after every interruption.
    torch.set_num_threads(1)
    factory = _tiny_store(tmp_path, pytest.MonkeyPatch())
    ctx = multiprocessing.get_context("fork")
    s = factory()
    s.advance(DATA)
    old = s.save()
    before = s.state()
    s.advance(OTHER)
    after = s.state()
    reader = factory()
    assert len(os.listdir("/proc/self/task")) == 1
    for trial in range(100):
        stage = trial % 10 + 1
        child = ctx.Process(target=_interrupt, args=(s, stage))
        child.start()
        child.join()
        assert child.exitcode == 73
        reader.reload()
        assert (reader.head == old) == (stage < 8)
        check(reader, before if stage < 8 else after)
        assert reader.sequence == s.sequence + int(stage >= 8)
        # Rollback now publishes a new parent. Restage the same interval
        # against that parent so the next cut exercises a real save.
        parent = reader.head
        previous = old
        old = reader.rollback(previous)
        assert old not in (previous, parent) and reader.restored_from == previous
        check(reader, before)
        assert s.reload() == old
        s.advance(OTHER)
        check(s, after)
    assert not list(s.folder.glob(".pending-*"))


@pytest.mark.skipif(sys.platform != "linux", reason="Linux directory locks and fork")
def test_100_interrupted_publications_never_tear(tmp_path, monkeypatch):
    # Other suites can leave native threads running in the pytest process.
    # Only fork from a pristine single-threaded interpreter.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    driver = multiprocessing.get_context("spawn").Process(target=_crash_matrix, args=(tmp_path,))
    driver.start()
    driver.join()
    assert driver.exitcode == 0


def test_repeated_updates_bound_displacement_without_freezing(factory):
    # A repeated stream pushes the same rows in similar directions. Reloading
    # must keep the original P3b centre even after reaching the boundary.
    s = factory()
    reached = False
    for session in range(1, 13):
        before = [a.detach().clone() for a in s.update.alpha[1:]]
        s.advance(DATA)
        u = s.update
        for i, (_, base, _) in enumerate(u.anchors, 1):
            delta = (u.alpha[i].detach() - base) / u.alpha_0[i]
            rms = delta.square().mean().sqrt().item()
            assert rms <= .125001
            reached |= rms > .124999
            assert u.opt.state[u.alpha[i]]["step"].item() == session * 8
        assert any(not torch.equal(prev, a) for prev, a in zip(before, u.alpha[1:], strict=True))
        s.save()
        s = factory()
    assert reached
    # Interrupt after projection, then resume and compare the whole state.
    key = s.head
    full = s.advance(OTHER)
    expected = s.state()
    s.rollback(key)
    first = s.advance(OTHER, stop=4)
    s.save()
    resumed = factory()
    assert first + resumed.advance(OTHER) == full
    check(resumed, expected)


def test_pre_guard_snapshot_rolls_back_exactly_and_is_bounded_on_update(factory):
    old = factory()
    old.update.max_scale_rms = None  # S-W9
    for _ in range(6):
        old.advance(DATA)
    key = old.save()
    original = old.state()

    def displacement(u):
        return max(((u.alpha[i].detach() - base) / u.alpha_0[i]).square().mean().sqrt().item()
                   for i, (_, base, _) in enumerate(u.anchors, 1))

    current = factory()
    check(current, original)
    assert displacement(current.update) > .125001
    current.advance(OTHER)
    current.save()
    assert displacement(factory().update) <= .125001
    current.rollback(key)
    check(factory(), original)


def test_simd_state_matches_each_step_and_cross_backend_resume(factory):
    import subprocess
    cpu = Path(__file__).resolve().parents[1] / "bench" / "cpu"
    subprocess.run(["make", "-C", str(cpu), "libhm_cpu.so"], check=True)
    reference = factory("ref")
    expected = []
    losses = reference.advance(DATA, observe=lambda s: expected.append(s.state()))
    losses += reference.advance(OTHER, replay=True, observe=lambda s: expected.append(s.state()))

    def compare(store):
        check(store, expected[store.step - 1])

    s = factory(simd="auto")
    got = s.advance(DATA, observe=compare)
    first = s.save()
    got += s.advance(OTHER, replay=True, stop=4, observe=compare)
    s.save()
    resumed = factory(simd="scalar")
    compare(resumed)
    got += resumed.advance(OTHER, observe=compare)
    assert got == losses
    resumed.save()
    check(factory(), expected[-1])
    resumed.rollback(first)
    check(factory(simd="auto"), expected[7])
