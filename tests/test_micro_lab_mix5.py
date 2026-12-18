"""Mixed-task benchmark contract, with short runs only (not efficacy tests)."""
from collections import Counter
import json
import random
import sys

import pytest
import torch

from training.experiments import micro_lab as lab


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_stratified_shuffled_fresh_batches():
    rng = random.Random(52)
    inverse = {ord(marker): task for task, marker in lab.MIX_MARKERS.items()}
    previous = None
    for _ in range(5):
        x, y = lab.make_batch("mix5", rng, 256)
        tasks = [inverse[int(marker)] for marker in x[:, 0]]
        assert Counter(tasks) == {"mul": 77, "add": 56, "sub": 56,
                                  "copyrev": 41, "logic": 26}
        assert sum(a != b for a, b in zip(tasks, tasks[1:])) > 100
        assert previous is None or not torch.equal(previous, x)
        previous = x
        for row, target in zip(x.tolist(), y.tolist()):
            eq = row.index(ord("="))
            assert all(t == -100 for t in target[:eq])
            answer_targets = [t for t in target[eq:] if t != -100]
            assert answer_targets[-1] == lab.NL
            assert row[eq + 1:eq + len(answer_targets)] == answer_targets[:-1]
            assert sum(t in inverse for t in row) == 1
            assert not any(t in inverse for t in target)
    with pytest.raises(ValueError, match="256"):
        lab.make_batch("mix5", rng, 255)


@pytest.mark.parametrize("task", lab.TASKS)
def test_marker_and_neutral_separator_reuse_generator(task):
    rng = random.Random(123)
    for _ in range(100):
        p, a = lab.gen_example(task, rng)
        marked = lab.mix_prompt(task, p)
        assert marked[0] == lab.MIX_MARKERS[task]
        assert not any(marker in p + a for marker in lab.MIX_MARKERS.values())
        if task in lab.MIX_OPERATORS:
            assert marked[1:] == p.replace(lab.MIX_OPERATORS[task], "|")
            assert marked.count("|") == 1
            assert not any(op in marked for op in "+-*")
        else:
            assert marked[1:] == p
    assert len(set(lab.MIX_MARKERS.values())) == 5
    assert all(0 < ord(m) < lab.VOCAB and ord(m) != lab.NL
               for m in lab.MIX_MARKERS.values())


def test_mixed_held_exam_and_probe_prompts():
    held = lab.mix_held_set()
    assert held == lab.mix_held_set()
    for task, rows in held.items():
        assert len(rows) == len(set(rows)) == 2048
        assert rows == [(lab.mix_prompt(task, p), a)
                        for p, a in lab.held_set(task, 2048, seed=777000)]
    pairs = lab.marker_probe_pairs()
    assert len(pairs) == len(set(pairs)) == 1000
    assert all(0 <= b <= a <= 99 for a, b in pairs)
    probe = lab.marker_probe_examples(pairs)
    for i, (a, b) in enumerate(pairs):
        assert {probe[t][i][0][1:] for t in probe} == {f"{a}|{b}"}
        assert [probe[t][i][1] for t in ("add", "sub", "mul")] == [
            str(a + b), str(a - b), str(a * b)]
        assert [probe[t][i][0][0] for t in probe] == [
            lab.MIX_MARKERS[t] for t in probe]


def test_per_example_answer_loss():
    logits = torch.zeros(2, 4, lab.VOCAB, requires_grad=True)
    y = torch.tensor([[-100, -100, -100, 1], [-100, 1, 2, 3]])
    with torch.no_grad():
        logits[0, 3, 1] = 8
    expected = (torch.nn.functional.cross_entropy(logits[0], y[0]) +
                torch.nn.functional.cross_entropy(logits[1], y[1])) / 2
    loss = lab._answer_loss(logits, y)
    assert torch.allclose(loss, expected)
    assert not torch.allclose(loss, torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), y.flatten()))
    loss.backward()
    assert torch.count_nonzero(logits.grad[y == -100]) == 0
    assert torch.allclose(logits.grad[1, 1], logits.grad[1, 2].roll(-1))


def test_marker_obedience_conditional():
    assert lab.marker_obedience([(False, False, False), (True, False, False),
                                 (True, True, False), (True, True, True)]) == {
        "accuracy": 6 / 9, "eligible_pairs": 3, "total_pairs": 4,
        "correct_presentations": 6}
    assert lab.marker_obedience([(False, False, False)]) == {
        "accuracy": None, "eligible_pairs": 0, "total_pairs": 1,
        "correct_presentations": 0}


def test_mix_evaluate_greedy_and_macro():
    # The fake model emits only the addition answer, regardless of marker.
    # Include a coincident-answer pair: it is correct for both ADD and SUB.
    pairs = [(3, 2), (5, 0)]
    probe = lab.marker_probe_examples(pairs)
    class AlwaysAdd(torch.nn.Module):
        def forward(self, x):
            logits = torch.zeros(*x.shape, lab.VOCAB)
            for i, row in enumerate(x.tolist()):
                prompt, generated = bytes(row[1:]).decode("ascii").split("=", 1)
                a, b = map(int, prompt.split("|"))
                answer = str(a + b) + chr(lab.NL)
                token = ord(answer[min(len(generated), len(answer) - 1)])
                logits[i, -1, token] = 1
            return logits
    macro, scores, obedience = lab.mix_evaluate(AlwaysAdd(), probe, probe)
    assert scores == {"add": 1.0, "sub": .5, "mul": 0.0}
    assert macro == .5
    assert obedience == {"accuracy": .5, "eligible_pairs": 2, "total_pairs": 2,
                         "correct_presentations": 3}


def test_mix_digest_pairing_and_resume(monkeypatch, tmp_path):
    # Small exams and model for deterministic unit tests, full-size batches.
    pairs = lab.marker_probe_pairs(8)
    monkeypatch.setattr(lab, "marker_probe_pairs", lambda: pairs)
    init, batches = [], []
    original = lab.make_batch
    class Capture(lab.BiVote):
        def __init__(self, model, **kwargs):
            super().__init__(model, **kwargs)
            init.append(tuple(p.detach().numpy().tobytes() for p in model.parameters()))
    def capture_batch(*args):
        batch = original(*args)
        batches.append(tuple(t.numpy().tobytes() for t in batch))
        return batch
    monkeypatch.setattr(lab, "BiVote", Capture)
    monkeypatch.setattr(lab, "make_batch", capture_batch)
    kw = dict(task="mix5", trainer="bin-muonbivote", steps=4, dim=8, seed=13,
              held_n=8, eval_every=2, state_digest=True)
    off = lab.run_cell(**kw)
    stream = batches.copy()
    batches.clear()
    on = lab.run_cell(**kw, raw_grad_gate=True)
    assert init[0] == init[1]
    assert stream == batches
    assert [r["step"] for r in off["task_curve"]] == [2, 4]
    assert off["macro_em"] == sum(off["per_task_em"].values()) / 5
    assert on["raw_grad_gate"]["candidates"] >= on["raw_grad_gate"]["vetoes"]
    assert on["raw_grad_gate"]["candidates"] - on["raw_grad_gate"]["vetoes"] == on["total_flip_count"]
    assert lab.run_cell(**kw)["state_digest"] == off["state_digest"]
    assert lab.run_cell(**kw, raw_grad_gate=True)["state_digest"] == on["state_digest"]
    path = tmp_path / "mix.pt"
    lab.run_cell(**kw, raw_grad_gate=True, checkpoint_path=path, checkpoint_step=2,
                 stop_at_checkpoint=True)
    resumed = lab.run_cell(**kw, raw_grad_gate=True, resume_from=path)
    assert {k: v for k, v in resumed.items() if k != "wall_s"} == {
        k: v for k, v in on.items() if k != "wall_s"}


@pytest.mark.parametrize("final_n,seed", [(17, None), (1003, 888123)])
def test_mix_final_exam(monkeypatch, tmp_path, final_n, seed):
    pairs = lab.marker_probe_pairs(8)
    monkeypatch.setattr(lab, "marker_probe_pairs", lambda: pairs)
    calls = []

    def flags(model, panel):
        calls.append(panel)
        # Deterministic nonuniform scores, distinct for each task.
        hits = ord(panel[0][0][0])
        return [i < hits for i in range(len(panel))]

    monkeypatch.setattr(lab, "_mix_exact_match_flags", flags)
    kw = dict(task="mix5", trainer="bin-muonbivote", steps=2, dim=8, seed=13,
              held_n=8, eval_every=1, state_digest=True, raw_grad_gate=True)
    off = lab.run_cell(**kw)
    curve_calls = calls.copy()
    assert len(curve_calls) == 16
    assert "per_task_em_final" not in off and "macro_em_final" not in off
    calls.clear()
    final_kw = {"final_held_n": final_n}
    if seed is not None:
        final_kw["final_held_seed"] = seed
    on = lab.run_cell(**kw, **final_kw)
    assert calls[:len(curve_calls)] == curve_calls
    assert len(calls) == len(curve_calls) + len(lab.TASKS)
    expected_scores = {}
    for task, panel in zip(lab.TASKS, calls[len(curve_calls):]):
        n = min(final_n, 1000) if task == "mul" else final_n
        expected = [(lab.mix_prompt(task, p), a)
                    for p, a in lab.held_set(task, n, seed=888000 if seed is None else seed)]
        assert panel == expected
        assert panel != [(lab.mix_prompt(task, p), a)
                         for p, a in lab.held_set(task, n, seed=lab.MIX_HELD_SEED)]
        expected_scores[task] = ord(lab.MIX_MARKERS[task]) / n
    assert on["per_task_em_final"] == expected_scores
    assert on["macro_em_final"] == sum(expected_scores.values()) / 5
    assert {k: v for k, v in on.items() if k not in
            ("wall_s", "per_task_em_final", "macro_em_final")} == {
        k: v for k, v in off.items() if k != "wall_s"}

    # A partial checkpoint is not a completed schedule; only the resumed run
    # should receive the final-only metrics.
    path = tmp_path / "partial.pt"
    partial = lab.run_cell(**kw, **final_kw, checkpoint_path=path,
                           checkpoint_step=1, stop_at_checkpoint=True)
    assert "per_task_em_final" not in partial and "macro_em_final" not in partial
    resumed = lab.run_cell(**kw, **final_kw, resume_from=path)
    assert {k: v for k, v in resumed.items() if k != "wall_s"} == {
        k: v for k, v in on.items() if k != "wall_s"}


@pytest.mark.parametrize("raw_gate", [False, True])
@pytest.mark.parametrize("final_args", [[], ["--final-held-n", "17"],
                                         ["--final-held-n", "17", "--final-held-seed", "888123"]])
def test_mix_cli_opt_in(monkeypatch, tmp_path, raw_gate, final_args):
    monkeypatch.setattr(lab, "HERE", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["micro_lab", "--steps", "1",
                                    "--only", "mix5/bin-muonbivote"] +
                        (["--raw-grad-gate"] if raw_gate else []) + final_args)
    calls = []
    def fake_cell(task, tn, steps, **kw):
        calls.append((task, tn, steps, kw))
        return dict(exact_match=0, steps_to_90=None, final_train_loss=0, flips=0,
                    swaps=0, swap_flips=0, bit_balance=0, wall_s=0)
    monkeypatch.setattr(lab, "run_cell", fake_cell)
    lab.main()
    assert len(json.loads((tmp_path / "results.json").read_text())) == 1
    assert len(calls) == 1
    assert calls[0][:3] == ("mix5", "bin-muonbivote", 1)
    assert calls[0][3]["gamma"] == .98
    assert calls[0][3].get("raw_grad_gate", False) is raw_gate
    if final_args:
        assert calls[0][3]["final_held_n"] == 17
        assert calls[0][3]["final_held_seed"] == (888123 if len(final_args) == 4 else 888000)
    else:
        assert "final_held_n" not in calls[0][3]
        assert "final_held_seed" not in calls[0][3]


# Measured before the edit at rawgate 3f9dfa4 (Torch 2.15.0+cpu).
@pytest.mark.parametrize("task,raw_gate,expected", [
    ("add", False, "3dc6e7a27b21bbb9721d7c1ec4f43590064b59cc3f48ea3d4f207aa087d469ba"),
    ("add", True, "d2c001a90b3da7a8f893adf14eee9fa242625cf20f926b0218b2ef60d9a6a78e"),
    ("sub", False, "bd9f7eb1055be4c6dda98479a9176041253f24b15a2d2188c5d79248d7152df6"),
    ("sub", True, "208762247b9012e94d609e9d6ffd14f6525249c03d2e82ef9d6974375996b24c"),
    ("mul", False, "a1e186ccdc7f9af8cad380b538724792b09b613c4be839932a52164d3579a1a8"),
    ("mul", True, "5d52bae07448175490dfc21a685c62bb50502766cdb41954148f77515465f843"),
    ("logic", False, "d01e26f740d7512ee637364a5db1185c019b6f185e2923a18a6eec4401c88aa3"),
    ("logic", True, "f4405d14e059b99656743be5bd720a5b30dc9fd51f56fc418aa2b3719c64e650"),
    ("copyrev", False, "49d07dd75952196cfc294e1bda262db9f5689234c2aaad681c8aeae443ebe54d"),
    ("copyrev", True, "eadd51ba1b5cf2d36aaf4f18732b55e2ebc28188414a1030abfa3b560bfb4e81"),
])
def test_single_task_rawgate_parent_digest(task, raw_gate, expected):
    result = lab.run_cell(task, "bin-muonbivote", 8, dim=16, bs=8, gamma=.98,
                          seed=101, held_n=8, eval_every=4, raw_grad_gate=raw_gate,
                          state_digest=True)
    assert result["state_digest"] == expected
