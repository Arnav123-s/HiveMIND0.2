"""Read-only synchronous threshold-candidate prevalence regressions."""
import json

import pytest
import torch

from training.experiments import micro_lab as lab


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_histogram_windows_and_flipping_row_filter():
    probe = lab._PrevalenceProbe()
    candidates = torch.arange(6)[None, :] < torch.tensor([1, 2, 3, 5, 6])[:, None]
    # Only the first four rows actually flip, even if the last has candidates.
    flip = torch.zeros_like(candidates)
    flip[:4, 0] = True
    for step in (0, 499, 500, 1499, 1500, 1999, 2000):
        probe.observe(step, candidates, flip)
    probe.observe(0, candidates, torch.zeros_like(flip))
    result = probe.report()
    for window, repeats in (("overall", 7), ("early", 2), ("mid", 2), ("late", 2)):
        entry = result[window]
        assert entry["flipping_rows"] == 4 * repeats
        assert entry["candidate_count_distribution"] == dict.fromkeys(("1", "2", "3", "4+"), repeats)
        assert entry["f_ge2"] == 0.75
        assert entry["mean_candidates_per_flipping_row"] == 2.75  # uncapped 5
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_empty_windows():
    for entry in lab._PrevalenceProbe().report().values():
        assert entry == {
            "flipping_rows": 0,
            "f_ge2": None,
            "candidate_count_distribution": dict.fromkeys(("1", "2", "3", "4+"), 0),
            "mean_candidates_per_flipping_row": None,
        }


@pytest.mark.parametrize("margin_gate", [False, True])
def test_probe_preserves_every_step(monkeypatch, margin_gate):
    snapshots, observed_counts = [], []

    class Capture(lab.BiVote):
        def finish(self, model, done=0., **kwargs):
            before = [s.clone() for s in self.state]
            super().finish(model, done, **kwargs)
            tensors = [*model.parameters(), *self.state, *self.evid, self.rng.get_state()]
            snapshots.append(tuple(t.detach().numpy().tobytes() for t in tensors))
            for old, new in zip(before, self.state):
                counts = (old != new).sum(dim=1)
                observed_counts.extend(counts[counts > 0].tolist())

    monkeypatch.setattr(lab, "BiVote", Capture)
    kwargs = dict(task="add", trainer="bin-muonbivote", steps=12, bs=8, dim=16,
                  seed=101, gamma=0.98, held_n=16, state_digest=True,
                  margin_gate=margin_gate, freeze_from=8)
    off = lab.run_cell(**kwargs)
    expected = snapshots.copy()
    snapshots.clear()
    observed_counts.clear()
    on = lab.run_cell(**kwargs, prevalence_probe=True)
    assert snapshots == expected
    assert {k: v for k, v in on.items() if k not in ("wall_s", "prevalence_probe")} == {
        k: v for k, v in off.items() if k != "wall_s"}
    assert observed_counts  # non-vacuous; the freeze excludes later rows
    overall = on["prevalence_probe"]["overall"]
    assert overall == on["prevalence_probe"]["early"]
    assert overall["flipping_rows"] == len(observed_counts)
    assert overall["candidate_count_distribution"] == {
        str(k): observed_counts.count(k) for k in (1, 2, 3)
    } | {"4+": sum(c >= 4 for c in observed_counts)}
    assert overall["mean_candidates_per_flipping_row"] == sum(observed_counts) / len(observed_counts)
    assert overall["f_ge2"] == sum(c >= 2 for c in observed_counts) / len(observed_counts)
    assert sum(observed_counts) == on["flips"]


def test_checkpoint_probe(tmp_path):
    kwargs = dict(task="add", trainer="bin-muonbivote", steps=9, bs=8, dim=16,
                  seed=101, held_n=16, eval_every=4, margin_gate=True, state_digest=True)
    path = tmp_path / "probe.pt"
    full = lab.run_cell(**kwargs, prevalence_probe=True)
    lab.run_cell(**kwargs, prevalence_probe=True, checkpoint_path=path,
                 checkpoint_step=5, stop_at_checkpoint=True)
    resumed = lab.run_cell(**kwargs, prevalence_probe=True, resume_from=path)
    assert {k: v for k, v in full.items() if k != "wall_s"} == {
        k: v for k, v in resumed.items() if k != "wall_s"}
    assert lab.run_cell(**kwargs, resume_from=path)["state_digest"] == full["state_digest"]
    lab.run_cell(**kwargs, checkpoint_path=path, checkpoint_step=5, stop_at_checkpoint=True)
    with pytest.raises(ValueError, match="lacks prevalence_probe"):
        lab.run_cell(**kwargs, prevalence_probe=True, resume_from=path)


@pytest.mark.parametrize("flags", [
    {"trainer": "ste"},
    {"flip_schedule": "redblack"},
    {"kawasaki": True},
])
def test_unsupported_commit_semantics_are_explicit(flags):
    kwargs = dict(task="add", trainer="bin-muonbivote", steps=1, prevalence_probe=True)
    with pytest.raises(ValueError, match="synchronous BiVote"):
        lab.run_cell(**{**kwargs, **flags})
