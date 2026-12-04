"""Checkpoint-swap functionality (no retention efficacy experiments)."""
import copy

import pytest
import torch

from training.experiments import micro_lab as lab
from training.experiments import micro_lab_swap as swap


@pytest.fixture(autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def config(**overrides):
    values = dict(pair="add-mul", seed=101, phase1=50, phase2=50,
                  savings_max=5, dim=16, bs=8, held_n=32)
    return swap.Config(**(values | overrides))


def digest(cell):
    return lab._state_digest(cell.state())


@pytest.mark.parametrize("task,tr,flags,expected", [
    ("add", "bin-muonbivote", {},
     "e97a2b54b6e021e8f4c7e5ba8671becb93d5a829176c6c54959c842db0ad899b"),
    ("copyrev", "bin-muonbivote", {"raw_grad_gate": True},
     "507cc58ddb1f33bc2aefec5a496b7c7219ddb64b3cf0bc2ef809cd01d48e9b99"),
    ("mul", "ste", {},
     "be931be1f199c55f5ce04565d0df1502c33fcbf78052e69ada5f7c03ddac6e47"),
    ("logic", "bin-pwm", {"flip_schedule": "redblack"},
     "3482a83a5e07d679c4f5076f28183a9a7f1532e2c62bdc0d29e5f900e7bacfad"),
])
def test_rawgate_base_digest(task, tr, flags, expected):
    # Captured on rawgate HEAD 3f9dfa4 with torch 2.15.0+cpu, one thread.
    result = lab.run_cell(task, tr, steps=12, bs=8, dim=16, seed=101,
                          held_n=16, eval_every=6, state_digest=True, **flags)
    assert result["state_digest"] == expected


@pytest.mark.parametrize("full_shape", [False, True], ids=["small", "harness"])
def test_checkpoint_50_plus_50(tmp_path, full_shape):
    cfg = config(dim=64, bs=256, held_n=4096) if full_shape else config()
    held = lab.held_set("add", cfg.held_n, seed=cfg.held_seed)
    full = swap.Cell(cfg)
    for _ in range(100):
        full.train("add")

    part = swap.Cell(cfg)
    for _ in range(50):
        part.train("add")
    path = tmp_path / "mid.pt"
    part.save(path)
    mid_digest, mid_score = digest(part), part.score(held)
    resumed = swap.Cell(cfg)
    resumed.load(path)
    assert digest(resumed) == mid_digest
    assert resumed.score(held) == mid_score
    for _ in range(50):
        resumed.train("add")
    assert digest(full) == digest(resumed)
    assert full.score(held) == resumed.score(held)


def test_cell_matches_run_cell(tmp_path):
    cfg = config(phase1=5, phase2=5)
    path = tmp_path / "legacy.pt"
    lab.run_cell("add", "bin-muonbivote", steps=cfg.horizon, bs=cfg.bs,
                 dim=cfg.dim, gamma=.98, seed=cfg.seed, held_seed=cfg.held_seed,
                 held_n=cfg.held_n, checkpoint_step=cfg.horizon,
                 checkpoint_path=path)
    expected = torch.load(path, weights_only=True)
    cell = swap.Cell(cfg)
    for _ in range(cfg.horizon):
        cell.train("add")
    actual = cell.state()
    for key in ("model", "trainer", "optimizer", "grads", "trainer_rng", "torch_rng", "data_rng"):
        assert lab._state_digest({key: actual[key]}) == lab._state_digest({key: expected[key]})


def test_swap_identity_and_components():
    cfg = config()
    cell = swap.Cell(cfg)
    held = lab.held_set("add", cfg.held_n, seed=cfg.held_seed)
    for _ in range(5):
        cell.train("add")
    s1 = cell.state()
    score = cell.score(held)
    assert swap.swap_evaluate(cell, s1, held) == dict.fromkeys(swap.SWAP_GROUPS, score)
    assert digest(cell) == lab._state_digest(s1)
    for _ in range(5):
        cell.train("mul")
    snap = cell.state()
    names = {name + ".weight" for name, m in cell.model.named_modules()
             if isinstance(m, lab.QLinear)}
    # Check every evaluated hybrid's sources, not just equality of possibly-zero scores.
    for groups in swap.SWAP_GROUPS.values():
        bits, scales, other = (s1 if use_s1 else snap for use_s1 in groups)
        hybrid = swap.swapped_state(snap, bits, scales, other, names)
        cell.restore(hybrid)
        cell.tr.install()
        for i, layer in enumerate(cell.tr.layers):
            b = bits["trainer"]["state"][i]
            a = scales["trainer"]["log_a"][i].exp()
            beta = scales["trainer"]["beta"][i]
            assert torch.equal(cell.tr.state[i], b)
            assert torch.equal(cell.tr.evid[i], snap["trainer"]["evid"][i])
            assert torch.equal(layer.weight, a[:, None] * b + beta[:, None])
        for name, t in cell.model.state_dict().items():
            if name not in names:
                assert torch.equal(t, other["model"][name])
        opt = cell.tr.opt.state_dict()
        for i, source in enumerate((other, scales)):
            expected = source["optimizer"]
            group = opt["param_groups"][i]
            assert group == expected["param_groups"][i]
            for param in group["params"]:
                assert lab._state_digest({"opt": opt["state"][param]}) == lab._state_digest(
                    {"opt": expected["state"][param]})
    cell.restore(snap)
    swap.swap_evaluate(cell, s1, held)
    assert digest(cell) == lab._state_digest(snap)


def test_r_resets_only_counters():
    cfg = config()
    cell = swap.Cell(cfg)
    for _ in range(5):
        cell.train("add")
    before = cell.state()
    swap.reset_counters(cell)
    after = cell.state()
    gen = torch.Generator().manual_seed(cfg.seed + 1000003)
    for a, b in zip(after["trainer"]["evid"], before["trainer"]["evid"]):
        assert torch.equal(a, torch.randint(-32, 33, a.shape, dtype=a.dtype, generator=gen))
        assert not torch.equal(a, b)
    after["trainer"]["evid"] = copy.deepcopy(before["trainer"]["evid"])
    assert lab._state_digest(before) == lab._state_digest(after)


def test_c2_skip_whole_example_and_margin():
    # Two scored positions and one unscored prompt/pad; row 0 confident at
    # equality, row 1 wrong, row 2 correct but low-margin, row 3 EOS wrong.
    y = torch.tensor([[-100, 1, 2]] * 4)
    logits = torch.tensor([[[5., 0., 0.], [0., 2., 0.], [0., 0., 2.]],
                           [[0., 0., 0.], [3., 2., 0.], [0., 0., 3.]],
                           [[0., 0., 0.], [0., 1.9, 0.], [0., 0., 5.]],
                           [[0., 0., 0.], [0., 5., 0.], [3., 0., 2.]]],
                          requires_grad=True)
    loss, skipped = lab._skip_correct_loss(logits, y)
    assert skipped.tolist() == [True, False, False, False]
    loss.backward()
    base = logits.detach().clone().requires_grad_()
    torch.nn.functional.cross_entropy(base.flatten(0, 1), y.flatten()).backward()
    assert not logits.grad[0].any()
    assert torch.equal(logits.grad[1:], base.grad[1:])
    loss, skipped = lab._skip_correct_loss(logits[:1], y[:1])
    assert loss is None and skipped.all()


def test_c2_no_update_for_all_skipped(monkeypatch):
    cell = swap.Cell(config())
    before = cell.state()
    # Force all rows to be classified as confident-correct. No gradient,
    # no counter decay/rounding, no AdamW drift, but schedule clock advances.
    monkeypatch.setattr(lab, "_skip_correct_loss", lambda logits, y:
                        (None, torch.ones(y.shape[0], dtype=torch.bool)))
    assert cell.train("add", skip_correct=True) == cell.config.bs
    after = cell.state()
    for key in ("model", "optimizer", "trainer_rng"):
        assert lab._state_digest({key: before[key]}) == lab._state_digest({key: after[key]})
    assert all(torch.equal(a, b) for a, b in zip(before["trainer"]["evid"], after["trainer"]["evid"]))
    assert cell.step == cell.tr.step_n == 1


@pytest.mark.parametrize("total,steps", [
    (1, [1]), (10, [10]), (29, [10, 29]), (300, [10, 30, 100, 300]),
    (1000, [10, 30, 100, 300, 1000]), (1001, [10, 30, 100, 300, 1000, 1001]),
])
def test_snapshot_schedule(total, steps):
    assert swap.snapshot_steps(total) == steps


def test_vote_histogram():
    h = swap.VoteHistogram()
    assert h.summary()["mean"] is None
    h(torch.tensor([-1., 2., 3., 4., 130.]))
    h(torch.tensor([0., 0., 0., 0., 0.]))
    assert h.summary() == {"count": 10, "mean": 14., "overflow": 1,
                           "bin_width": .125, "p50": .0625, "p90": 4.0625, "p99": 128.}


def test_pairing_and_savings(tmp_path):
    cfg = config(pair="copyrev-logic", phase1=2, phase2=2, savings_max=1)
    result = swap.run(cfg, tmp_path)
    assert list(result["arms"]) == list(swap.ARMS)
    for arm in swap.ARMS:
        assert [r["step"] for r in result["arms"][arm]] == [2]
        record = result["arms"][arm][-1]
        assert set(record["swap"]) == set(swap.SWAP_GROUPS)
        assert record["refit"]["steps"] == 50
        assert record["refit"]["data_seed"] == cfg.seed + 2000003
        final = swap.Cell(cfg)
        final.load(tmp_path / f"{arm}-2.pt")
        assert digest(final) == record["digest"]
    c = swap.Cell(cfg)
    c.load(tmp_path / "C-2.pt")
    c2 = swap.Cell(cfg)
    c2.load(tmp_path / "C2-2.pt")
    assert c.rng.getstate() == c2.rng.getstate()
    p = swap.Cell(cfg)
    p.load(tmp_path / "P-2.pt")
    r = swap.Cell(cfg)
    r.load(tmp_path / "R-2.pt")
    assert p.rng.getstate() == r.rng.getstate()
    assert result["savings"]["target"] == .95 * result["s1_exact_match"]
    assert result["savings"]["from_scratch"]["steps"] is not None
    held = lab.held_set("copyrev", cfg.held_n, seed=cfg.held_seed)
    assert swap.scored_exact_match(c.model, held) == c.score(held)



def test_refit_freezes_everything_except_scales_and_their_moments():
    cfg = config()
    cell = swap.Cell(cfg)
    for _ in range(5):
        cell.train("add")
    for _ in range(5):
        cell.train("mul")
    held = lab.held_set("add", cfg.held_n, seed=cfg.held_seed)
    before = cell.state()
    result = swap.refit_scales(cell, "add", held)
    after = cell.state()
    assert result["steps"] == 50 and result["exact_match"] == cell.score(held)
    for key in ("log_a", "beta"):
        assert any(not torch.equal(a, b) for a, b in zip(
            after["trainer"][key], before["trainer"][key]))
        after["trainer"][key] = copy.deepcopy(before["trainer"][key])
    for name, m in cell.model.named_modules():
        if isinstance(m, lab.QLinear):
            after["model"][name + ".weight"] = before["model"][name + ".weight"]
    for param in after["optimizer"]["param_groups"][1]["params"]:
        assert after["optimizer"]["state"][param]["step"] == before["optimizer"]["state"][param]["step"] + 50
        after["optimizer"]["state"][param] = before["optimizer"]["state"][param]
    assert lab._state_digest(after) == lab._state_digest(before)
