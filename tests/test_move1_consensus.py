import random

import pytest
import torch

from training.experiments import micro_lab as lab
from training.experiments import move1_consensus as screen


@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(1)


def test_fresh_batches_are_prompt_disjoint_and_deterministic():
    current = lab.make_batch("sub", random.Random(42), 256)
    left = screen.fresh_batches("sub", random.Random(123), current)
    right = screen.fresh_batches("sub", random.Random(123), current)
    seen = screen.batch_prompts(current)
    for a, b in zip(left, right):
        assert a[0].shape[0] == 256
        assert all(torch.equal(x, y) for x, y in zip(a, b))
        prompts = screen.batch_prompts(a)
        assert not prompts.intersection(seen)
        seen.update(prompts)


def test_exact_delta_matches_full_forward_and_restores():
    torch.manual_seed(10)
    model = lab.Tiny(d=8)
    tr = lab.BiVote(model, ortho=True)
    batches = [lab.make_batch("sub", random.Random(i), 4) for i in range(4)]
    scorer = screen.ExactScorer(tr, batches)
    old = [p.detach().clone() for p in model.parameters()]
    for i in range(len(tr.layers)):
        coord = (i, 0, 0)
        baseline = [screen.HeldPrefix.loss_sum(model(x), y) / int((y != -100).sum())
                    for x, y in batches]
        delta = scorer.delta(coord)
        with torch.no_grad():
            tr.state[i][0, 0] = 1 - tr.state[i][0, 0]
            tr.install()
            after = [screen.HeldPrefix.loss_sum(model(x), y) / int((y != -100).sum())
                     for x, y in batches]
            tr.state[i][0, 0] = 1 - tr.state[i][0, 0]
            tr.install()
        assert delta == pytest.approx(sum(a-b for a,b in zip(after,baseline)), abs=1e-12)
        assert all(torch.equal(a, b) for a,b in zip(old, model.parameters()))


def test_global_cap_and_gate_reset(monkeypatch):
    torch.manual_seed(1)
    model = lab.Tiny(d=8)
    tr = lab.BiVote(model, ortho=True, gamma=.98, tau=64, total_steps=20,
                    flip_telemetry_window=(1, 1))
    coords = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)]
    magnitudes = [70, 95, 95, 100]
    originals = {coord: int(tr.state[i][r, c]) for coord in coords for i, r, c in [coord]}
    def evidence(i, g, eta):
        e = torch.zeros_like(tr.evid[i])
        for coord, mag in zip(coords, magnitudes):
            j, r, c = coord
            if j == i:
                e[r, c] = mag if originals[coord] == 0 else -mag
        return e
    monkeypatch.setattr(tr, "_vote_evidence", evidence)
    class Scorer:
        def __init__(self, *args): pass
        def deltas(self, candidates):
            return [0 if coord == coords[-1] else -1 for coord in candidates]
    monkeypatch.setattr(screen, "ExactScorer", Scorer)
    policy = screen.CommitPolicy("sub", 101, consensus=True, cap=1, sample_denominator=0)
    batch = lab.make_batch("sub", random.Random(42), 8)
    tr.begin()
    model(batch[0]).sum().backward()
    tr.finish(model, commit_policy=lambda tr, planned: policy(tr, planned, batch))
    for k, (i, r, c) in enumerate(coords):
        old = originals[coords[k]]
        assert int(tr.state[i][r,c]) == (1-old if k == 1 else old)
        expected = magnitudes[k] * (1 if old == 0 else -1)
        if k == 1: expected = 32 if old == 0 else -32
        if k == 3: expected = 0
        assert int(tr.evid[i][r,c]) == expected
    assert tr.flips == tr.flip_telemetry_summary()["total_window_flips"] == 1
    assert policy.gate_rejected == 1 and policy.deferred == 2


def test_observer_does_not_change_control_state():
    config = dict(task="sub", trainer="bin-muonbivote", steps=20, bs=16, dim=8,
                  seed=101, gamma=.98, tau=64, held_n=16, eval_every=20,
                  flip_telemetry_window=(1,20), state_digest=True)
    original = lab.run_cell(**config)
    policy = screen.CommitPolicy("sub", 101, sample_denominator=8)
    observed = lab.run_cell(**config, commit_policy=policy)
    assert original["state_digest"] == observed["state_digest"]
    assert policy.sample
    assert sum(policy.counts) == original["flips"]


def test_paired_bars_win_count_and_guard():
    cells = []
    for task in screen.TASKS:
        for seed in screen.SEEDS:
            for arm in screen.ARMS:
                delta = .04 if task == "sub" and arm in ("B", "D") else 0
                if task == "add" and arm == "D": delta = -.02
                cells.append(dict(task=task, seed=seed, arm=arm,
                                  exact_match=.2+delta, flips=1, audit_n=1, audit_harm=0))
    result = screen.summarize(cells)
    assert result["B"]["passes"] is True
    assert result["A"]["passes"] is False
    assert result["C"]["passes"] is False
    assert result["D"]["passes"] is False
    assert screen.summarize(cells[:-1])["D"]["passes"] is False
    assert screen.summarize([c for c in cells if c["task"] != "sub"])["B"]["passes"] is None


def test_gated_checkpoint_resumes_identically(tmp_path):
    config = dict(task="sub", trainer="bin-muonbivote", steps=10, bs=8, dim=8,
                  seed=101, gamma=.98, tau=64, held_n=16, eval_every=10,
                  flip_telemetry_window=(1,10), state_digest=True)
    def policy():
        return screen.CommitPolicy("sub", 101, consensus=True, cap=3,
                                   sample_denominator=3)
    whole = policy()
    full = lab.run_cell(**config, commit_policy=whole)
    half = policy()
    checkpoint = tmp_path / "half.pt"
    lab.run_cell(**config, commit_policy=half, checkpoint_path=checkpoint,
                 checkpoint_step=5, stop_at_checkpoint=True, checkpoint_interval=2)
    resumed = policy()
    result = lab.run_cell(**config, commit_policy=resumed, resume_from=checkpoint)
    assert full["state_digest"] == result["state_digest"]
    assert whole.summary() == resumed.summary()
    assert whole.nominated > 0 and whole.gate_rejected > 0


def test_batched_exact_suffix_agrees_with_scalar():
    torch.manual_seed(23)
    model = lab.Tiny(d=8)
    tr = lab.BiVote(model, ortho=True)
    batches = [lab.make_batch("sub", random.Random(i), 5) for i in range(4)]
    scorer = screen.ExactScorer(tr, batches)
    coordinates = [(i, r, c) for i in range(len(tr.layers))
                   for r, c in ((0, 0), (1, 2), (2, 1))]
    before = [p.detach().clone() for p in model.parameters()]
    scalar = scorer.deltas(coordinates)
    batched = scorer.batched_deltas(coordinates, chunk_size=2)
    assert batched == pytest.approx(scalar, abs=2e-6)
    assert [d < 0 for d in batched] == [d < 0 for d in scalar]
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
