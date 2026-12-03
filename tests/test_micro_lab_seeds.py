"""Acceptance checks for paired micro-lab runs (CPU, one Torch thread)."""
import random

import pytest
import torch

from training.experiments import micro_lab as lab


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_default_add_2000():
    result = lab.run_cell("add", "bin-muonbivote", 2000, gamma=0.98,
                          alpha_beta_adamw=True)
    print(f"default add: EM={result['exact_match']}, flips={result['flips']}")
    # Reference is approximate and may depend on the Torch/CPU environment.
    assert result["exact_match"] == pytest.approx(0.9414, abs=0.03)
    assert result["flips"] == pytest.approx(594026, rel=0.05)


def test_paired_seeds(monkeypatch):
    initial, at_500, batches, exams = [], [], [], []
    make_batch, exact_match = lab.make_batch, lab.exact_match

    class Capture(lab.BiVote):
        def __init__(self, model, **kwargs):
            super().__init__(model, **kwargs)
            initial.append(self.snapshot(model))

        def snapshot(self, model):
            tensors = [*model.parameters(), *self.state, *self.evid,
                       self.rng.get_state()]
            return tuple(t.detach().numpy().tobytes() for t in tensors)

        def finish(self, model, done=0., **kwargs):
            super().finish(model, done, **kwargs)
            if self.step_n == 500:
                at_500.append(self.snapshot(model))

    def capture_batch(task, rng, bs):
        batch = make_batch(task, rng, bs)
        batches.append(tuple(t.numpy().tobytes() for t in batch))
        return batch

    def capture_exam(model, held):
        exams.append(tuple(held))
        return exact_match(model, held)

    monkeypatch.setattr(lab, "BiVote", Capture)
    monkeypatch.setattr(lab, "make_batch", capture_batch)
    monkeypatch.setattr(lab, "exact_match", capture_exam)

    def run(seed, schedule):
        initial.clear()
        at_500.clear()
        batches.clear()
        exams.clear()
        result = lab.run_cell("add", "bin-bivote", 510, bs=16, dim=16,
                              seed=seed, held_seed=42, held_n=64,
                              flip_schedule=schedule)
        return result, initial[0], at_500[0], batches.copy(), exams.copy()

    sync, sync_init, sync_500, sync_batches, sync_exams = run(0, "sync")
    hybrid, hybrid_init, hybrid_500, hybrid_batches, hybrid_exams = run(0, "hybrid")
    other, other_init, other_500, other_batches, other_exams = run(1, "sync")
    assert sync_init == hybrid_init
    assert sync_500 == hybrid_500
    assert sync_batches == hybrid_batches
    expected_first = make_batch("add", random.Random(0), 16)
    assert sync_batches[1] == tuple(t.numpy().tobytes() for t in expected_first)
    assert sync_exams == hybrid_exams == other_exams
    assert sync["curve"][:5] == hybrid["curve"][:5]
    assert sync["curve"][4][0] == 500
    assert sync_init != other_init
    assert sync_500 != other_500
    assert sync_batches[1:] != other_batches[1:]  # fixed probe is batch zero
    assert sync["flips"] != other["flips"]
    assert sync["flips"] != hybrid["flips"]
    print("sync:", sync["curve"], "hybrid:", hybrid["curve"],
          "different seed:", other["curve"])
    print("flips:", sync["flips"], hybrid["flips"], other["flips"])


@pytest.mark.parametrize("seed,n", [(None, 32), (0, 256), (0, 32)])
def test_held_exam_overrides(monkeypatch, seed, n):
    rng = random.Random(9000 if seed is None else seed)
    expected = []
    while len(expected) < n:
        example = lab.gen_example("add", rng)
        if example not in expected:
            expected.append(example)

    observed = []
    exact_match = lab.exact_match

    def capture(model, held):
        observed.extend(held)
        return exact_match(model, held)

    monkeypatch.setattr(lab, "exact_match", capture)
    lab.run_cell("add", "bin-bivote", 1, dim=16, bs=8,
                 held_seed=seed, held_n=None if n == 256 else n)
    assert observed == expected


@pytest.mark.parametrize("trainer", ["bin-bivote", "bin-muonbivote", "bin-pwm"])
@pytest.mark.parametrize("seed", [None, 0])
def test_init_and_stream_seeds(monkeypatch, trainer, seed):
    initial_seed, counter_seed, first_batch = [], [], []
    make_batch = lab.make_batch

    class Capture(lab.BiVote):
        def __init__(self, model, **kwargs):
            initial_seed.append(torch.initial_seed())
            counter_seed.append(kwargs.get("seed", 7))
            super().__init__(model, **kwargs)

    def capture_batch(task, rng, bs):
        batch = make_batch(task, rng, bs)
        first_batch.append(batch)
        return batch

    monkeypatch.setattr(lab, "BiVote", Capture)
    monkeypatch.setattr(lab, "make_batch", capture_batch)
    lab.run_cell("sub", trainer, 1, dim=16, bs=8, seed=seed)
    assert initial_seed == [1234 if seed is None else seed]
    assert counter_seed == [7 if seed is None else seed]
    expected = make_batch("sub", random.Random(556 if seed is None else seed), 8)
    # Batch zero is the independent, fixed loss probe.
    assert all(torch.equal(a, b) for a, b in zip(first_batch[1], expected))
