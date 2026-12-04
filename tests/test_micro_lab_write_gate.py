"""Margin write-gate correctness, separate vote/optimizer gradients, and forks."""
import random

import pytest
import torch
import torch.nn.functional as F

from training.experiments import micro_lab as lab


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_whole_answer_margin_and_ignore_mask():
    # Rows: all correct at threshold, correct but low margin, one wrong
    # despite another confident answer, and no supervised positions.
    logits = torch.tensor([
        [[0., 9., 0.], [3., 1., 0.], [0., 5., 1.]],
        [[0., 9., 0.], [3., 1., 0.], [0., 2., 1.]],
        [[0., 9., 0.], [3., 1., 0.], [99., 0., 0.]],
        [[0., 9., 0.], [3., 1., 0.], [0., 5., 1.]],
    ], requires_grad=True)
    targets = torch.tensor([[-100, 0, 1], [-100, 0, 1],
                            [-100, 0, 1], [-100, -100, -100]])
    assert lab._margin_write_excluded(logits, targets, 2.).tolist() == [
        True, False, False, False]
    assert lab._margin_write_excluded(logits, targets, -100.).tolist() == [
        True, True, False, False]


@pytest.mark.parametrize("margin_gate", [False, True])
@pytest.mark.parametrize("all_excluded", [False, True])
def test_only_votes_masked_before_ns_and_original_denominator(
        monkeypatch, margin_gate, all_excluded):
    def init(write_gate):
        torch.manual_seed(101)
        model = lab.Tiny(d=16, layers=1)
        trainer = lab.BiVote(model, gamma=0.98, ortho=True,
                             margin_write_gate=write_gate)
        trainer.begin()
        return model, trainer

    x, y = lab.make_batch("add", random.Random(101), 4)
    exclude = torch.tensor([True, True, True, True] if all_excluded
                           else [True, False, True, False])

    def loss_fn(logits):
        if margin_gate:
            return lab._margin_gated_loss(
                logits, y, M_lo=2., M_hi=5., eps=0.05, rho_0=0.25, s_min=0.35)[0]
        return F.cross_entropy(logits.reshape(-1, lab.VOCAB), y.flatten())

    model, tr = init(True)
    logits = model(x)
    tr.write_excluded = exclude
    loss_fn(logits).backward()

    # Independent reference: mask actual per-token CE contributions, retain
    # the base denominator and any soft margin loss weights. This backward is
    # only a test oracle, not part of the trainer.
    reference, ref = init(False)
    logits_ref = reference(x)
    scored = y != -100
    ce = F.cross_entropy(logits_ref.reshape(-1, lab.VOCAB), y.flatten(),
                         reduction="none").reshape_as(y)
    if margin_gate:
        _, gates, _, scale = lab._margin_gated_loss(
            logits_ref, y, M_lo=2., M_hi=5., eps=0.05, rho_0=0.25, s_min=0.35)
        weights = torch.zeros_like(ce)
        weights[scored] = gates
        ce = ce * weights
        tr.margin_scale = scale
    (ce.masked_fill(exclude[:, None], 0).sum() / scored.sum()).backward()
    expected = [m.weight.grad.clone() for m in ref.layers]

    # The raw gradient for every parameter is still the ordinary loss grad.
    baseline, baseline_tr = init(False)
    loss_fn(baseline(x)).backward()
    for p, q in zip(model.parameters(), baseline.parameters()):
        assert torch.equal(p.grad, q.grad)

    # Inspect the actual matrix fed into Newton-Schulz.
    actual_inputs = []
    original_ns = lab.ns3

    def capture(g):
        actual_inputs.append(g.clone())
        return original_ns(g)

    monkeypatch.setattr(lab, "ns3", capture)
    if all_excluded:
        rounding_rng = torch.Generator().set_state(tr.rng.get_state())
        gamma = tr.gamma if tr.margin_scale is None else 1 - tr.margin_scale * (1 - tr.gamma)
        expected_evid = []
        for counters in tr.evid:
            val = gamma * counters.float()
            fl = val.floor()
            expected_evid.append((fl + (torch.rand(val.shape, generator=rounding_rng)
                                        < val - fl).float()).to(torch.int16))

    tr.finish(model)
    assert len(actual_inputs) == len(expected)
    for actual, want in zip(actual_inputs, expected):
        torch.testing.assert_close(actual, want, atol=1e-7, rtol=1e-5)
        if all_excluded:
            assert torch.count_nonzero(actual) == 0
    if all_excluded:
        assert all(torch.equal(a, b) for a, b in zip(tr.evid, expected_evid))
        assert torch.equal(tr.rng.get_state(), rounding_rng.get_state())
        assert tr.flips == 0

    baseline_tr.margin_scale = tr.margin_scale
    baseline_tr.finish(baseline)
    # AdamW-owned parameters, including learned alpha/beta, update identically
    # on this same input state even when every binary vote is excluded.
    for group, ref_group in zip(tr.opt.param_groups, baseline_tr.opt.param_groups):
        for p, q in zip(group["params"], ref_group["params"]):
            assert torch.equal(p, q)


def test_write_gate_checkpoint_and_telemetry(tmp_path, monkeypatch):
    kwargs = dict(task="add", trainer="bin-muonbivote", steps=9, bs=8, dim=16,
                  seed=101, held_n=16, eval_every=4, state_digest=True,
                  margin_gate=True, margin_write_gate=True)
    # Give telemetry deterministic nontrivial fractions independent of how
    # quickly this tiny model learns in nine steps.
    masks = []

    def fake_mask(logits, y, M):
        mask = (torch.arange(y.shape[0]) % 2 == 0)
        masks.append(mask)
        return mask

    monkeypatch.setattr(lab, "_margin_write_excluded", fake_mask)
    full = lab.run_cell(**kwargs)
    assert len(masks) == 9
    assert full["margin_write_gate"] == {
        "M": 2., "mean_excluded_fraction": 0.5, "final_500_excluded_fraction": 0.5}
    path = tmp_path / "fork.pt"
    lab.run_cell(**kwargs, checkpoint_path=path, checkpoint_step=5,
                 stop_at_checkpoint=True)
    resumed = lab.run_cell(**kwargs, resume_from=path)
    assert {k: v for k, v in full.items() if k != "wall_s"} == {
        k: v for k, v in resumed.items() if k != "wall_s"}
    off = lab.run_cell(**{**kwargs, "margin_write_gate": False})
    assert "margin_write_gate" not in off


def test_single_training_forward_backward_and_cli(monkeypatch, tmp_path):
    import json
    import sys

    forwards, backwards, margins = [], [], []
    forward = lab.Tiny.forward
    margin = lab._margin_write_excluded

    def counted_forward(self, *args, **kwargs):
        logits = forward(self, *args, **kwargs)
        if torch.is_grad_enabled():
            forwards.append(logits)
            logits.register_hook(lambda grad: backwards.append(grad.shape))
        return logits

    def checked_margin(logits, y, M):
        assert logits is forwards[-1]
        margins.append(M)
        return margin(logits, y, M)

    monkeypatch.setattr(lab.Tiny, "forward", counted_forward)
    monkeypatch.setattr(lab, "_margin_write_excluded", checked_margin)
    monkeypatch.setattr(lab, "HERE", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["micro_lab.py", "--steps", "2",
                                    "--only", "add/bin-muonbivote",
                                    "--margin-gate", "--margin-write-gate",
                                    "--margin-write-gate-M", "3.5"])
    lab.main()
    result, = json.loads((tmp_path / "results.json").read_text())
    assert result["margin_write_gate"]["M"] == 3.5
    assert len(forwards) == len(backwards) == 2
    assert margins == [3.5, 3.5]


@pytest.mark.parametrize("flags", [{"flip_schedule": "redblack"}, {"b_filter": 0.5},
                                   {"row_gate": True}])
def test_reject_incompatible_reduction_or_leak(flags):
    with pytest.raises(ValueError, match="margin_write_gate requires synchronous BiVote"):
        lab.run_cell("add", "bin-muonbivote", 2, margin_write_gate=True, **flags)


def test_final_500_window(monkeypatch):
    step = 0

    def mask(logits, y, M):
        nonlocal step
        step += 1
        return torch.full((y.shape[0],), step == 1, dtype=torch.bool)

    monkeypatch.setattr(lab, "_margin_write_excluded", mask)
    result = lab.run_cell("add", "bin-muonbivote", 501, bs=1, dim=4,
                          held_n=1, eval_every=501, margin_write_gate=True)
    assert result["margin_write_gate"]["mean_excluded_fraction"] == 1 / 501
    assert result["margin_write_gate"]["final_500_excluded_fraction"] == 0.
