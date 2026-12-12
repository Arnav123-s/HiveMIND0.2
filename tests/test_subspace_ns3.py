"""CPU-only S-W12 contract. No P3b payload required."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
CPU = ROOT / "bench/cpu"
sys.path[:0] = [str(ROOT / "training/experiments"), str(CPU)]
import full48
import ondevice as device
import subspace_ns3 as sub
import full48_snapshot as store
from update_kernels import UpdateKernels

DATA = bytes(range(256))*4 + b"X"


@pytest.fixture(scope="module", autouse=True)
def library():
    subprocess.run(["make", "-C", str(CPU), "libhm_cpu.so"], check=True)
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("m,n", [(32, 32), (96, 32), (128, 32), (32, 128)])
def test_rectangular_low_rank(m, n):
    torch.manual_seed(3)
    x, dy = torch.randn(9, n), torch.randn(9, m)
    for rank in (9, 4, 0):
        dy[rank:] = 0
        torch.testing.assert_close(sub.subspace_ns3(x, dy), device.train.ns3(dy.T @ x),
                                   atol=3e-6, rtol=2e-5)
    with pytest.raises(ValueError, match="aligned"):
        sub.subspace_ns3(x[:-1], dy)
    with pytest.raises(ValueError, match="FP32"):
        sub.subspace_ns3(x.half(), dy.half())


def fresh(dense=False, blocks=2, *, continual=False):
    torch.manual_seed(193)
    model = device.train.Tiny(layers=blocks, dim=16)
    u = device.FullModel(model, 7, UpdateKernels("scalar"), dense=dense, continual=continual)
    layers = []
    for q, a in zip(u.layers, u.alpha_0, strict=True):
        raw = np.packbits((q.weight.detach().numpy() > 0), axis=1)
        layers.append((raw, a, -0.5*a))
    u.restore_base(layers)
    return u


def test_all_projections_warmup_and_centering():
    u = fresh(blocks=12)
    before = [q.weight.detach().clone() for q in u.layers]
    frozen = [p for p in u.model.parameters() if not p.requires_grad]
    fixed = [p.detach().clone() for p in frozen]
    full48.train_steps(u, DATA, stop=2)
    assert len(u.layers) == 48 and u.flips == 0
    assert all(torch.equal(q.weight, w) for q, w in zip(u.layers, before))
    assert all(s["step"] == 2 and s["exp_avg_sq"].sum() > 0 for s in u.opt.state.values())
    # Exercise both flip directions and the post-flip density correction.
    for e, bits in zip(u.evid, u.bits):
        e.copy_(torch.where(bits.bool(), -100, 100))
    full48.train_steps(u, DATA, stop=3)
    assert u.flips == sum(b.numel() for b in u.bits)
    for i, q in enumerate(u.layers):
        assert q.weight.grad is not None and not torch.equal(q.weight, before[i])
        assert not torch.equal(u.alpha[i], u.anchors[i][1])
        assert torch.equal(u.evid[i], torch.where(u.bits[i].bool(), 32, -32))
        torch.testing.assert_close(q.weight.mean(1), before[i].mean(1), atol=1e-7, rtol=0)
        assert torch.equal(q.weight, u.alpha[i][:, None] * u.bits[i] + u.beta[i][:, None])
    assert all(torch.equal(p, v) and p.grad is None for p, v in zip(frozen, fixed))
    assert not u.project.gradients and not u.project.inputs


@pytest.mark.parametrize("dense", [False, True])
def test_restart_and_rollback(tmp_path, dense):
    u = fresh(dense)
    base = store.fingerprint(u)
    full48.train_steps(u, DATA, stop=4)
    path = tmp_path / "step4.npz"
    sha = store.save(path, u, DATA)
    with pytest.raises(FileExistsError):
        store.save(path, u, DATA)
    mid = store.fingerprint(u)
    full48.train_steps(u, DATA)
    final = store.fingerprint(u)
    other = fresh(dense)
    torch.rand(99)
    store.restore(path, sha, other, DATA)
    assert store.fingerprint(other) == mid
    full48.train_steps(other, DATA)
    assert store.fingerprint(other) == final
    assert other.records[-1]["loss"] == u.records[-1]["loss"]
    assert store.fingerprint(fresh(dense)) == base
    with pytest.raises(ValueError, match="fresh"):
        store.restore(path, sha, other, DATA)
    with pytest.raises(ValueError, match="stream"):
        store.restore(path, sha, fresh(dense), DATA[:-1]+b"Y")
    with pytest.raises(ValueError, match="dense"):
        store.restore(path, sha, fresh(not dense), DATA)
    path.write_bytes(path.read_bytes()[:-7])
    with pytest.raises(ValueError, match="hash"):
        store.restore(path, sha, fresh(dense), DATA)


def test_output_hook_accumulates_chunks():
    u = fresh()
    x, y = device.windows(DATA)
    h = u.model.tok(x[:1])
    for block in u.model.blocks:
        h = block(h, device.train.rotary_tables(128, 4, "cpu"), project=u.project)
    loss, _, _ = device.train.margin_loss_from_hidden(u.model, u.model.lnf(h), y[:1], chunk=32)
    loss.backward()
    for q in u.layers:
        g = u.project.gradients[q].T @ u.project.inputs[q]
        torch.testing.assert_close(q.weight.grad, g)
        u.project.vote(q, g)
        with pytest.raises(RuntimeError, match="missing"):
            u.project.vote(q, g)


def test_avx512_qkv_input_gradient():
    kernels = UpdateKernels("auto")
    if not kernels.fast_prefix:
        pytest.skip("AVX-512 MKL path unavailable")
    q = device.train.QLinear(768, 2304)
    x = torch.randn(1, 128, 768, requires_grad=True)
    grad = torch.randn(1, 128, 2304)
    y = sub.Projections(kernels)(q, x)
    y.backward(grad)
    assert torch.equal(y, q(x))
    assert torch.equal(x.grad[0], grad[0] @ q.weight)
    assert torch.equal(q.weight.grad, grad[0].T @ x[0])


def test_holdout_rejected_before_model_load(tmp_path):
    (tmp_path / "p3b_eval_slice.bin").write_bytes(DATA[:129])
    with pytest.raises(ValueError, match="evaluation"):
        full48.check_training(tmp_path, DATA)
    with pytest.raises(ValueError, match="short"):
        full48.check_training(tmp_path, DATA[1:])


def test_native_votes_exact_vs_bivote():
    kernels = UpdateKernels("auto")
    if kernels.backend != "avx512":
        pytest.skip("native voting unavailable")
    u = fresh()
    ref = fresh()
    u.kernels = kernels
    for step, scale in enumerate([1., 0.35, 0.57, 0.999, 1.]):
        for i, bits in enumerate(u.bits):
            evidence = torch.randint(-127, 128, bits.shape, dtype=torch.int8)
            gv = torch.randn(bits.T.shape).T
            gv[0].zero_()
            gv[1, 0] = -1e7
            for arm in (u, ref):
                arm.evid[i].copy_(evidence)
                arm.margin_scale = scale
                arm.eta_mult[i] = 0.5 * 1.05**step
            eta = 12. - 1.3125 * (1+step)
            actual = u._cast_votes(i, gv, eta)
            expected = ref._cast_votes(i, gv, eta)
            assert actual == int(expected)
            assert torch.equal(u.bits[i], ref.bits[i])
            assert torch.equal(u.evid[i], ref.evid[i])
            assert torch.equal(u.rng.get_state(), ref.rng.get_state())


def test_interrupted_checkpoint_does_not_publish(tmp_path, monkeypatch):
    u = fresh()
    full48.train_steps(u, DATA, stop=1)

    def interrupt(file, **state):
        file.write(b"partial")
        raise OSError("interrupted")

    monkeypatch.setattr(np, "savez", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        store.save(tmp_path / "incomplete.npz", u, DATA)
    assert not list(tmp_path.iterdir())


def test_saturated_gelu_rows_do_not_receive_spurious_votes():
    # A zero dY column must remain zero even in the first QR panel. Absolute
    # reconstruction error can look tiny before the row RMS division.
    torch.manual_seed(19)
    x, dy = torch.randn(32, 64), torch.randn(32, 256)
    dy[:, :16] = 0.
    dy[:, 16:24] *= 1e-10
    ref = device.train.ns3(dy.T @ x)
    vote = sub.subspace_ns3(x, dy)

    def normalized(v):
        return (-v / v.square().mean(1, keepdim=True).sqrt().clamp(min=1e-8)).clamp(-3, 3)

    assert not torch.count_nonzero(vote[:16])
    torch.testing.assert_close(normalized(vote), normalized(ref), atol=1e-4, rtol=1e-4)


@torch.no_grad()
def test_continual_budget_is_from_original_and_uses_signed_votes():
    u = fresh(continual=True)
    # A production-size budget on one synthetic matrix. Include both
    # directions, a tie, and an old reversal with strong opposing votes.
    base = torch.zeros(2, 65536, dtype=torch.uint8)
    base[0, 1] = 1
    u.base_bits[0] = base
    u.bits[0] = base.clone()
    u.bits[0][0, :4] ^= 1
    u.evid[0] = torch.zeros_like(base, dtype=torch.int8)
    u.evid[0][0, :4] = torch.tensor([48, -60, 48, -100])
    a0 = u.anchors[0][1]
    u.alpha[0].add_(.1)
    u._bound_displacement(0, a0)
    assert torch.nonzero(u.bits[0] != base).tolist() == [[0, 0], [0, 1]]
    assert u.evid[0][0, :4].tolist() == [48, -60, 0, 0]
    assert torch.allclose(u.alpha[0], a0 + u.alpha_0[0]*u.radius)
    u.bits[0][0, 10] ^= 1
    u.evid[0][0, 10] = 61
    u._bound_displacement(0, a0)
    assert torch.nonzero(u.bits[0] != base).tolist() == [[0, 1], [0, 10]]
    assert int(base.sum()) == 1


def test_continual_guard_after_resume_and_at_publication(tmp_path):
    u = fresh(continual=True)
    full48.train_steps(u, DATA, stop=4)
    path = tmp_path / "guard.npz"
    digest = store.save(path, u, DATA)
    with pytest.raises(ValueError, match="guarded"):
        store.restore(path, digest, fresh(), DATA)
    restored = store.restore(path, digest, fresh(continual=True), DATA)
    for learner in (u, restored):
        for e, b in zip(learner.evid, learner.bits):
            e.copy_(torch.where(b.bool(), -100, 100))
        full48.train_steps(learner, DATA, stop=7)
        assert any(not torch.equal(b, b0) for b, b0 in zip(learner.bits, learner.base_bits))
        with torch.no_grad():
            for a in learner.alpha:
                a.add_(.1)
        full48.train_steps(learner, DATA)
        # These micro matrices have less than a one-bit allowance.
        for i, (p0, a0, b0) in enumerate(learner.anchors):
            assert torch.equal(learner.bits[i], learner.base_bits[i])
            a, b = learner.alpha[i], learner.beta[i]
            assert ((a-a0)/learner.alpha_0[i]).square().mean().sqrt() <= learner.radius + 1e-7
            torch.testing.assert_close(a*learner.density[i]+b, p0*a0+b0, rtol=0, atol=1e-7)
            assert torch.equal(learner.layers[i].weight, a[:, None]*learner.bits[i]+b[:, None])
    assert store.fingerprint(u) == store.fingerprint(restored)
    path = tmp_path / "guard-final.npz"
    digest = store.save(path, u, DATA)
    nxt = store.restore(path, digest, fresh(continual=True), DATA)
    assert store.fingerprint(u) == store.fingerprint(nxt)


def test_deep_windows_are_isolated_and_recoverable(tmp_path, monkeypatch):
    from standalone import Standalone, open_trainer

    # Use all 48 guarded projections, at small width, with the real store and
    # checkpoint codec. Never exercise the user's data in this public fixture.
    class Engine:
        plan = {"prefill_threads": 2}

        def swap_full(self, bits, alpha, beta):
            self.levels = torch.cat(alpha).detach().clone()

        def close(self):
            pass

    seeds = []

    def load(export, seed, *, simd, continual):
        assert continual is True and simd == "auto"
        seeds.append(seed)
        return fresh(blocks=12, continual=True), {}

    monkeypatch.setattr(device, "load_full", load)
    (tmp_path / "p3b_eval_slice.bin").write_bytes(b"")
    folder = tmp_path / "store"
    folder.mkdir()
    original = folder / "HEAD"
    original.write_text("last-block")

    def factory(*args, **kwargs):
        return Engine()

    with Standalone(tmp_path, folder, engine_factory=factory) as plain:
        assert plain.trainer_factory is open_trainer
        assert not (folder / ".deep-adapt").exists()

    def deep():
        return Standalone(tmp_path, folder, engine_factory=factory, deep_adapt=True)

    with deep() as m, deep() as stale:
        assert stale.attach().head == full48.BASE
        assert len(m.learn(DATA)) == 8
        first, state = m.store.head, m.store.state_sha256
        levels = m.engine.levels
        assert seeds == [1201, 1201, 1201]
        with pytest.raises(ValueError, match="stale"):
            stale.rollback()
        assert len(m.learn(DATA[::-1])) == 8
        assert seeds[-2:] == [1202, 1202]
        assert (m.store.step, m.store.cursor) == (16, 2048)
        second = m.store.head
        assert first != second
        with pytest.raises(ValueError, match="identifier"):
            m.rollback("../HEAD")
        assert m.store.head == second

    with deep() as m:
        assert m.attach().head == second and seeds[-1] == 1203
        assert m.rollback(first) == first
        assert torch.equal(m.engine.levels, levels)
        assert m.store.state_sha256 == state
        assert (m.store.step, m.store.cursor, m.store.update.step_n) == (8, 1024, 0)
        assert not any(t.any() for t in m.store.update.evid)
        path = m.store.folder / (second + ".bin")
        path.write_bytes(path.read_bytes()[:-1])
        with pytest.raises(ValueError, match="boundary hash"):
            m.rollback(second)
        assert m.store.head == first and torch.equal(m.engine.levels, levels)
        assert m.rollback() == full48.BASE
        assert m.store.step == m.store.cursor == 0
        assert original.read_text() == "last-block"
