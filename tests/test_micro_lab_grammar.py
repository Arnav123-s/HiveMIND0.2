"""Grammar generation, evaluation and same-environment base regression checks."""
from collections import defaultdict
from pathlib import Path
import random
import subprocess
import sys
import types

import pytest
import torch

from training.experiments import micro_grammar as grammar
from training.experiments import micro_lab as lab


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_seeded_diversity_and_audit():
    def sample(seed):
        rng = random.Random(seed)
        return [grammar.generate(rng) for _ in range(500)]
    rows = sample(777002)
    assert rows == sample(777002) != sample(777003)
    audit = grammar.audit()
    assert 110 <= audit["vocabulary_size"] <= 130
    assert audit["unique_sentences"] == audit["unique_pairs"] == 500
    assert audit["unique_prompts"] == 500
    assert audit["prompt_answer_copy_collisions"] == 0
    assert audit["conflicting_prompt_count"] == audit["critical_conflicting_prompt_count"] == 0
    assert set(audit["pattern_counts"]) == set(grammar.PATTERNS)
    assert set(audit["position_type_counts"]) == {"copula", "adjective", "adverb", "preposition"}
    assert .25 < audit["agreement_critical_share"] < .75


def test_agreement_pluralisation_tense_and_prefix_contract():
    # Read the realized words rather than trusting number/tense metadata.
    nouns = {w: i for pair in grammar.NOUNS for i, w in enumerate(pair)}
    dets = {0: {"a", "the", "this", "that"}, 1: {"the", "these", "those", "two"}}
    verbs = {w: i for triple in grammar.VERBS for i, w in enumerate(triple)}
    rng = random.Random(12345)
    coverage, critical_answers = set(), defaultdict(set)
    all_answers = defaultdict(set)
    for _ in range(20000):
        row = grammar.generate(rng)
        words = row.sentence
        main = {"agreement": 0, "pp_agreement": 0, "tense": 1,
                "subordinate": 3, "action": 1}[row.pattern]
        number = nouns[words[main + 2]]
        assert words[main] in dets[number]
        assert words[main + 1] in grammar.ADJECTIVES
        tense = 0
        if row.pattern == "subordinate":
            assert words[:1] == ("when",)
            assert words[1] in grammar.NAMES
            verb_form = verbs[words[2].rstrip(",")]
            assert verb_form in (1, 2)  # singular name, never plural present
            tense = int(verb_form == 2)
        elif row.pattern == "tense":
            tense = grammar.TIME_WORDS.index(words[0])
        if row.pattern == "action":
            i = main + 3
            assert verbs[words[i]] == 1 - number
            assert not row.agreement_critical
        else:
            i = main + {"agreement": 4, "tense": 4, "pp_agreement": 6,
                        "subordinate": 3}[row.pattern]
            assert words[i] == grammar.COPULAS[tense][number]
            assert row.agreement_critical == (row.target_index == i)
            assert row.target_index in (i, i + 1)
            if row.pattern == "pp_agreement":
                distractor = nouns[words[main + 5]]
                assert words[main + 4] in dets[distractor]
                coverage.add(("attractor", number, distractor))
        coverage.add((row.pattern, number, tense))
        # PP suffix independently obeys determiner/noun number.
        assert words[-3] in grammar.PREPOSITIONS
        assert words[-2] in dets[nouns[words[-1]]]
        assert row.prompt.split() == list(words[:row.target_index])
        assert row.answer == words[row.target_index]
        assert row.answer not in {w.rstrip(",") for w in row.prompt.split()}
        assert set(w.rstrip(",") for w in words) <= grammar.VOCABULARY
        assert len(row.prompt + "=" + row.answer) <= lab.CTX
        assert len(row.prompt) + 14 <= lab.CTX
        all_answers[row.prompt].add(row.answer)
        if row.agreement_critical:
            critical_answers[row.prompt].add(row.answer)
    assert all(len(all_answers[p]) == 1 for p in critical_answers)
    assert {("attractor", n, 1-n) for n in (0, 1)} <= coverage
    assert all((p, n, t) in coverage for p in ("subordinate", "tense")
               for n in (0, 1) for t in (0, 1))
    assert all((p, n, 0) in coverage for p in ("agreement", "pp_agreement", "action")
               for n in (0, 1))


def test_held_and_batch_encoding():
    rows = grammar.held_examples()
    assert rows == grammar.held_examples(4096, 777000)
    assert rows != grammar.held_examples(4096, 777001)
    assert len({r.pair for r in rows}) == 4096
    assert lab.held_set("grammar", 4096, seed=777000) == [r.pair for r in rows]
    rng = random.Random(33)
    x, y = lab.make_batch("grammar", rng, 256)
    expected_rng = random.Random(33)
    for input_ids, targets in zip(x.tolist(), y.tolist()):
        row = grammar.generate(expected_rng)
        eq = input_ids.index(ord("="))
        assert bytes(input_ids[:eq]).decode("ascii") == row.prompt
        assert all(t == -100 for t in targets[:eq])
        assert [t for t in targets[eq:] if t != -100] == lab.enc(row.answer) + [lab.NL]
    assert rng.getstate() == expected_rng.getstate()


def test_frequency_modes_and_subset_scores():
    def row(word, kind, critical):
        return grammar.Example(("prefix", word), 1, "fake", kind, critical)
    rows = [row("are", "copula", True), row("is", "copula", True),
            row("are", "copula", True), row("red", "adjective", False),
            row("blue", "adjective", False)]
    modes = grammar.frequency_modes(rows)
    assert modes == {"copula": "are", "adjective": "blue"}  # deterministic tie
    scores = grammar.scores(rows, [True, False, False, True, True], modes)
    assert scores["overall_em"] == 3/5
    assert scores["agreement_critical_em"] == 1/3
    assert scores["frequency_baseline"] == 3/5
    assert scores["agreement_critical_n"] == 3
    assert grammar.scores(rows[-2:], [True, False], modes)["agreement_critical_em"] is None


def test_run_cell_and_resume(tmp_path, capsys):
    kw = dict(task="grammar", trainer="bin-muonbivote", steps=4, dim=8,
              bs=8, seed=0, held_n=32, eval_every=2, state_digest=True)
    full = lab.run_cell(**kw)
    assert full["gamma"] == .98 and full["tau"] == 64
    assert full["held_seed"] == 777000 and full["held_n"] == 32
    assert [row["step"] for row in full["grammar_curve"]] == [2, 4]
    assert full["exact_match"] == round(full["overall_em"], 4)
    assert all(key in full for key in ("overall_em", "agreement_critical_em", "frequency_baseline"))
    assert "GRAMMAR EVAL" in capsys.readouterr().out
    path = tmp_path / "grammar.pt"
    lab.run_cell(**kw, checkpoint_path=path, checkpoint_step=2, stop_at_checkpoint=True)
    resumed = lab.run_cell(**kw, resume_from=path)
    assert {k: v for k, v in resumed.items() if k != "wall_s"} == {
        k: v for k, v in full.items() if k != "wall_s"}


def test_grammar_cli_opt_in(monkeypatch, tmp_path):
    monkeypatch.setattr(lab, "HERE", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["micro_lab", "--steps", "1", "--only", "grammar/bin-muonbivote"])
    calls = []
    def fake_cell(task, trainer, steps, **kw):
        calls.append((task, trainer, steps, kw))
        return dict(exact_match=0, steps_to_90=None, final_train_loss=0, flips=0,
                    swaps=0, swap_flips=0, bit_balance=0, wall_s=0)
    monkeypatch.setattr(lab, "run_cell", fake_cell)
    lab.main()
    assert calls == [("grammar", "bin-muonbivote", 1, {"gamma": .98})]


@pytest.fixture(scope="module")
def exact_base():
    # Compare the requested parent on this same CPU/Torch build; literal
    # golden digests from another CPU can differ even without a code change.
    source = subprocess.run(
        ["git", "show", "2e5a78565b13a59db72059176d8708e872ce11e9:training/experiments/micro_lab.py"],
        cwd=Path(lab.__file__).resolve().parents[2], capture_output=True, text=True)
    if source.returncode:
        pytest.skip("exact base commit unavailable in this checkout")
    base = types.ModuleType("micro_lab_2e5a785")
    base.__file__ = lab.__file__
    exec(compile(source.stdout, base.__file__, "exec"), base.__dict__)
    return base


@pytest.mark.parametrize("gate", [False, True])
@pytest.mark.parametrize("task", [*lab.TASKS, "mix5"])
def test_base_state_digest(exact_base, monkeypatch, task, gate):
    if task == "mix5":
        pairs = exact_base.marker_probe_pairs(8)
        monkeypatch.setattr(exact_base, "marker_probe_pairs", lambda: pairs)
        monkeypatch.setattr(lab, "marker_probe_pairs", lambda: pairs)
        kw = dict(steps=4, dim=8, seed=13, held_n=8, eval_every=2)
    else:
        kw = dict(steps=8, dim=16, bs=8, gamma=.98, seed=101, held_n=8, eval_every=4)
    kw.update(task=task, trainer="bin-muonbivote", raw_grad_gate=gate, state_digest=True)
    base = exact_base.run_cell(**kw)["state_digest"]
    actual = lab.run_cell(**kw)["state_digest"]
    print(f"{task} rawgate={gate}: base={base} current={actual}")
    assert actual == base
