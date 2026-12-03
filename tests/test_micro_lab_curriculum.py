"""Acceptance checks for the opt-in addition curriculum."""
import random
from types import SimpleNamespace

import pytest
import torch

from training.experiments import micro_lab as lab


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_default_matches_parent(monkeypatch):
    # Captured at a7fb17056e4386c2ef2f13b4036bc54a8ce09d9b
    # (PyTorch 2.15.0+cpu). Freeze only the wall-clock measurement.
    monkeypatch.setattr(lab, "time", SimpleNamespace(time=lambda: 0.0))
    expected = {
        "task": "add", "trainer": "bin-muonbivote", "dim": 16, "votes": 16,
        "gate": True, "gamma": 0.95, "tau": 64, "steps": 10,
        "exact_match": 0.0, "steps_to_90": None, "final_train_loss": 7.922,
        "curve": [[5, 0.0], [10, 0.0]], "loss150": None, "probe100": None,
        "probe450": None, "stagger": False, "servo": False, "kawasaki": False,
        "swaps": 0, "swap_flips": 0, "buckets": [], "flip_schedule": "sync",
        "total_flip_count": 188, "flip_reversal_rate_4step": 0.0,
        "flips": 188, "bit_balance": 0.5044, "wall_s": 0.0,
    }
    args = ("add", "bin-muonbivote", 10)
    kwargs = dict(bs=16, dim=16, eval_every=5, held_n=32)
    result = lab.run_cell(*args, **kwargs)
    assert result == expected
    assert lab.run_cell(*args, **kwargs, curriculum=False) == expected
    print("default result:", result)


@pytest.mark.parametrize("steps", [10, 13])
def test_curriculum_training_batches(monkeypatch, steps):
    make_batch = lab.make_batch
    batches, exams = [], []
    carries = {3: False, 4: False}
    bs = 64

    def capture(task, rng, bs, *, curriculum_stage=None):
        standard_rng = random.Random()
        standard_rng.setstate(rng.getstate())
        batch = make_batch(task, rng, bs, curriculum_stage=curriculum_stage)
        batches.append(curriculum_stage)
        if curriculum_stage in (None, 5):
            expected = make_batch(task, standard_rng, bs)
            assert all(torch.equal(a, b) for a, b in zip(batch, expected))
            assert rng.getstate() == standard_rng.getstate()
        if curriculum_stage is not None:
            for x, y in zip(*batch):
                prompt, answer = bytes(x[x != 0].tolist()).decode("ascii").split("=")
                left, right = prompt.split("+")
                assert str(int(left)) == left and str(int(right)) == right
                assert answer == str(int(left) + int(right))
                assert bytes(y[y != -100].tolist()).decode("ascii") == answer + "\n"
                if curriculum_stage < 5:
                    digits = {1: 1, 2: 2, 3: 2, 4: 3}[curriculum_stage]
                    assert len(left) == len(right) == digits
                    carry = any(int(a) + int(b) >= 10 for a, b in zip(left, right))
                    if curriculum_stage == 2:
                        assert not carry
                    if curriculum_stage in carries:
                        carries[curriculum_stage] |= carry
        return batch

    exact_match = lab.exact_match

    def capture_exam(model, held):
        exams.append(held)
        return exact_match(model, held)

    monkeypatch.setattr(lab, "make_batch", capture)
    monkeypatch.setattr(lab, "exact_match", capture_exam)
    lab.run_cell("add", "ste", steps, bs=bs, dim=16, seed=42,
                 held_n=32, curriculum=True)
    expected = ([1]*2 + [2]*2 + [3]*2 + [4]*2 + [5]*2 if steps == 10
                else [1]*3 + [2]*3 + [3]*2 + [4]*3 + [5]*2)
    assert batches == [None] + expected
    assert all(carries.values())
    assert exams == [lab.held_set("add", n=32)]
    print(f"{steps} steps: {batches[1:]}; {steps * bs} examples checked")


@pytest.mark.parametrize("task", ["sub", "mul", "logic", "copyrev"])
def test_curriculum_rejects_other_tasks(task):
    with pytest.raises(ValueError, match="only supported for task='add'"):
        lab.run_cell(task, "ste", 1, curriculum=True)
