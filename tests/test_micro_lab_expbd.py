"""Stage 1 tests: no long seed runs."""
import pytest
import torch

from training.experiments import micro_lab as lab


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_serialization_preserves_votes_and_retries():
    bits = torch.zeros(1, 2)
    x = torch.tensor([[63., 63.]])
    v = torch.tensor([[75, 70]], dtype=torch.int16)
    previous = torch.tensor([[63, 63]], dtype=torch.int16)
    saved = v.clone()
    corr = torch.ones(2, 2)
    solved = lab._expbd_solve(x, v, previous, bits, corr)
    assert (solved >= 64).tolist() == [[True, False]]
    assert 48 <= solved[0, 1] < 64
    assert torch.equal(v, saved)
    assert torch.equal(x, torch.tensor([[63., 63.]]))
    # Commit/reset the leader by the ordinary BiVote rule, then retry.
    bits[0, 0] = 1
    solved[0, 0] = 32
    v[0, 0] = 32
    retry = lab._expbd_solve(solved, v, previous, bits, corr)
    assert retry[0, 1] >= 64


def test_swap_cancels_and_identity_passes_pair():
    v = torch.tensor([[75, -70]], dtype=torch.int16)
    x = torch.tensor([[63., -63.]])
    corr = torch.ones(2, 2)
    bits = torch.tensor([[0., 1.]])
    solved = lab._expbd_solve(x, v, v, bits, corr)
    assert ((1 - 2 * bits) * solved >= 64).all()
    bits.zero_()
    v = v.abs()
    x = x.abs()
    identity = lab._expbd_solve(x, v, v, bits, None)
    explicit_identity = lab._expbd_solve(x, v, v, bits, torch.eye(2))
    assert (identity >= 64).all()
    assert torch.equal(identity, explicit_identity)


@pytest.mark.parametrize("corr", [None, torch.eye(20)])
def test_cap_and_evidence_order(corr):
    v = torch.arange(70, 90, dtype=torch.int16)[None, :]
    x = torch.full((1, 20), 63.)
    solved = lab._expbd_solve(x, v, v, torch.zeros_like(x), corr)
    assert (solved >= 64).tolist() == [[False] * 4 + [True] * 16]


@pytest.mark.parametrize("identity", [False, True])
def test_stage1_smoke_and_configuration(identity, monkeypatch):
    instances = []
    original = lab.EXPBD

    class Capture(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            instances.append(self)

        def _flip_potentials(self, i, e):
            saved = e.clone()
            result = super()._flip_potentials(i, e)
            assert torch.equal(e, saved)
            return result

    monkeypatch.setattr(lab, "EXPBD", Capture)
    result = lab.run_cell("add", trainer="bin-expbd", steps=12, dim=8,
                          bs=4, held_n=4, seed=2, diagnostics=True,
                          expbd_identity=identity)
    tr = instances[0]
    assert tr.gamma == .98 and tr.tau == 64
    assert tr.ortho and tr.alpha_beta_adamw
    assert (tr._expbd_moments is None) == identity
    assert result["expbd_identity"] == identity
    assert result["flips"] > 0
    assert result["diagnostics"]["flips_per_row_per_step"]["max"] <= 16


def test_expbd_flags_are_opt_in():
    with pytest.raises(ValueError, match="requires bin-expbd"):
        lab.run_cell("add", "bin-muonbivote", 1, expbd_identity=True)
    with pytest.raises(ValueError, match="gamma"):
        lab.run_cell("add", "bin-expbd", 1, gamma=.95)


def test_shipping_stack_bit_identical_to_diagnostics_commit(monkeypatch):
    """Read the pinned baseline when Git history is available, not a mock."""
    import subprocess
    import types
    from pathlib import Path

    baseline_sha = "43b6ede4e7173494ab361d622c4d360313a41de8"
    repo = Path(lab.__file__).resolve().parents[2]
    try:
        source = subprocess.check_output(
            ["git", "show", f"{baseline_sha}:training/experiments/micro_lab.py"],
            cwd=repo, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("pinned diagnostics baseline unavailable in checkout")
    baseline = types.ModuleType("micro_lab_baseline")
    baseline.__file__ = lab.__file__
    exec(compile(source, baseline.__file__, "exec"), baseline.__dict__)

    def run(module, **kw):
        snapshots = []
        original = module.BiVote

        class Capture(original):
            def finish(self, model, *args, **kwargs):
                super().finish(model, *args, **kwargs)
                tensors = [*model.parameters(), *self.state, *self.evid,
                           self.rng.get_state(), torch.get_rng_state()]
                snapshots.append(tuple(t.detach().numpy().tobytes() for t in tensors))

        with monkeypatch.context() as patch:
            patch.setattr(module, "BiVote", Capture)
            result = module.run_cell("add", trainer="bin-muonbivote", steps=12,
                                     gamma=.98, alpha_beta_adamw=True, dim=8,
                                     bs=4, held_n=4, seed=7, diagnostics=True, **kw)
        result.pop("wall_s")
        return result, snapshots

    assert run(baseline) == run(lab) == run(lab, expbd_identity=False)


def test_lazy_ring_fill_wrap_and_weights():
    layer = torch.nn.Linear(2, 1)
    tracker = lab._LazyCovariance([layer], seed=7)
    tracker.active = True
    for step in range(1, 52):
        tracker.step = step
        h = torch.full((64, 2), float(step))
        h[:, 1] = 0
        layer(h)
        if step == 1:
            assert tracker.size[layer] == 64
            assert tracker.F[layer].dtype == torch.float16
            assert torch.equal(tracker.weights(layer), torch.full((64,), 1 / 64))
    assert tracker.size[layer] == 3200
    assert tracker.cursor[layer] == 64
    assert tracker.F[layer][:64, 0].eq(51).all()
    assert tracker.F[layer][64:128, 0].eq(2).all()
    ages = torch.cat((torch.zeros(64), torch.arange(49, 0, -1).repeat_interleave(64)))
    expected = .98 ** ages
    torch.testing.assert_close(tracker.weights(layer), expected / expected.sum())
    expected_d2 = 1.
    for step in range(2, 52):
        expected_d2 = .98 * expected_d2 + .02 * step ** 2
    torch.testing.assert_close(tracker.d2[layer], torch.tensor([expected_d2, 0.]))
    # A zero-energy channel has no cross-correlation but a unit diagonal.
    torch.testing.assert_close(tracker.corr(layer, torch.arange(2)), torch.eye(2))


def test_lazy_crossing_columns_and_single_admission():
    crossing = torch.tensor([[True, False, True, False],
                             [False, True, False, False],
                             [True, False, False, True]])
    assert lab._expbd_crossing_columns(crossing).tolist() == [0, 2, 3]
    v = torch.tensor([[75, 0, 70, 0], [0, 75, 0, 0], [75, 0, 0, 70]])
    x = torch.zeros_like(v, dtype=torch.float32)
    calls = []

    def corr(cols):
        calls.append(cols.tolist())
        return torch.ones(len(cols), len(cols))

    solved = lab._expbd_solve(x, v, v, x, None, lazy_corr=corr)
    dense = lab._expbd_solve(x, v, v, x, torch.ones(4, 4))
    assert torch.equal(solved, dense)
    assert solved[1, 1] >= 64
    assert calls and all(c == [0, 2, 3] for c in calls)

    def unexpected(cols):
        pytest.fail("single crossing must not request a Gram")

    assert lab._expbd_solve(x[1:2], v[1:2], v[1:2], x[1:2], None,
                           lazy_corr=unexpected)[0, 1] >= 64


def test_lazy_default_off_bit_identical_to_stage1(monkeypatch):
    import subprocess
    import types
    from pathlib import Path

    repo = Path(lab.__file__).resolve().parents[2]
    try:
        source = subprocess.check_output(
            ["git", "show", "a7945f4:training/experiments/micro_lab.py"],
            cwd=repo, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("pinned Stage 1 baseline unavailable in checkout")
    baseline = types.ModuleType("micro_lab_stage1")
    baseline.__file__ = lab.__file__
    exec(compile(source, baseline.__file__, "exec"), baseline.__dict__)

    def run(module, **kw):
        snapshots = []
        original = module.EXPBD

        class Capture(original):
            def finish(self, model, *args, **kwargs):
                super().finish(model, *args, **kwargs)
                tensors = [*model.parameters(), *self.state, *self.evid, *self.x,
                           self.rng.get_state(), torch.get_rng_state()]
                snapshots.append(tuple(t.detach().numpy().tobytes() for t in tensors))

        with monkeypatch.context() as patch:
            patch.setattr(module, "EXPBD", Capture)
            result = module.run_cell("add", trainer="bin-expbd", steps=12, dim=8,
                                     bs=4, held_n=4, seed=7, diagnostics=True, **kw)
        result.pop("wall_s")
        return result, snapshots

    assert run(baseline) == run(lab) == run(lab, expbd_lazy=False)


def test_lazy_diagnostics_cadence_and_independence(monkeypatch):
    calls = []
    original = lab._LazyFlipDiagnostics._input

    def measure(self, layer, args):
        if self.active:
            calls.append(layer)
        return original(self, layer, args)

    monkeypatch.setattr(lab._LazyFlipDiagnostics, "_input", measure)
    opts = dict(trainer="bin-expbd", steps=101, dim=8, bs=4, held_n=4,
                seed=7, expbd_lazy=True)
    measured = lab.run_cell("add", diagnostics=True, **opts)
    unmeasured = lab.run_cell("add", **opts)
    assert calls and len(calls) == len(set(calls))
    assert measured.pop("diagnostics")["flips_per_row_per_step"]["max"] <= 16
    measured.pop("wall_s")
    unmeasured.pop("wall_s")
    assert measured == unmeasured
