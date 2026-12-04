"""Data controls, held-out recovery probes and opt-in checkpoint regression."""
from collections import Counter
import random
import re

import pytest
import torch

from training.experiments import micro_lab as lab
from training.experiments import micro_lab_data as data


def test_generator_audit():
    n = 100_000
    streams = {arm: random.Random(101) for arm in data.DATA_MIXES}
    mix = {arm: random.Random(101 ^ 0x4D4958) for arm in data.DATA_MIXES}
    counts = {arm: data.exposure() for arm in data.DATA_MIXES}
    families = {arm: Counter() for arm in ("active", "passive")}
    carries = {arm: Counter() for arm in ("active", "passive")}
    answer_tokens = Counter()
    worked = 0
    batch_counts = Counter()
    batch_worked = 0
    for i in range(n):
        problem, answer = lab.gen_example("add", streams["plain"])
        counts["plain"]["ordinary_examples"] += 1
        counts["plain"]["ordinary_target_tokens"] += len(answer) + 1
        a, b = map(int, problem.split("+"))
        width = max(len(str(a)), len(str(b)))
        # Independent calculation of each correct output digit and carry.
        expected = [(int(answer[-1-j]) if j < len(answer) else 0,
                     int(a % 10**(j+1) + b % 10**(j+1) >= 10**(j+1)))
                    for j in range(width)]
        pattern = tuple(c for _, c in expected)
        assert pattern != data.HELD_CARRY
        targets = {}
        for arm in ("active", "passive"):
            assert lab.gen_example("add", streams[arm]) == (problem, answer)
            p, target = data.mixed_example(problem, answer, mix[arm], arm, counts[arm])
            assert p == problem
            targets[arm] = target
        active, passive = targets["active"], targets["passive"]
        assert (active == answer) == (passive == answer)
        if active != answer:
            worked += 1
            batch_worked += 1
            assert len(active) == len(passive)
            assert active.endswith("=" + answer) and passive.endswith("=" + answer)
            attempt, repair = active.split("!")
            loc, digit, carry = map(int, re.fullmatch(r"([0-2]):([0-9])([01]);=" + answer, repair).groups())
            assert (digit, carry) == expected[loc]
            parsed = [(int(k), int(d), int(c)) for k, d, c in
                      re.findall(r"([0-2]):([0-9])([01]);", attempt)]
            assert [k for k, _, _ in parsed] == list(range(width))
            assert [k for k, d, c in parsed if (d, c) != expected[k]] == [loc]
            assert parsed[loc][1] == (digit + 1) % 10
            assert parsed[loc][1] != (digit - 1) % 10  # held-out template
            clean = "".join(f"{j}:{d}{c};" for j, (d, c) in enumerate(expected))
            assert passive == clean + "c:" + "".join(map(str, pattern)).ljust(3, "0") + ";=" + answer
            assert "!" not in passive
            for arm, target in targets.items():
                families[arm][(len(str(a)), len(str(b)))] += 1
                carries[arm][pattern] += 1
                answer_tokens[arm] += len(target.rsplit("=", 1)[1])
        if (i + 1) % 100 == 0:
            batch_counts[batch_worked] += 1
            batch_worked = 0
    assert 0.145 < worked / n < 0.155
    assert len(batch_counts) > 10  # not a fixed per-batch quota
    assert families["active"] == families["passive"]
    assert carries["active"] == carries["passive"]
    assert answer_tokens["active"] == answer_tokens["passive"]
    assert counts["active"]["retry_target_tokens"] == counts["passive"]["clean_worked_target_tokens"]
    assert counts["plain"]["ordinary_target_tokens"] == (
        counts["active"]["ordinary_target_tokens"] + counts["active"]["displaced_ordinary_target_tokens"])
    for key in ("worked_examples", "ordinary_examples", "ordinary_target_tokens",
                "displaced_ordinary_target_tokens"):
        assert counts["active"][key] == counts["passive"][key]
    print(f"audit: {n} candidate items per arm; {worked} worked per mixed arm; "
          f"families={len(families['active'])} matched; carry patterns={len(carries['active'])} matched; "
          f"answer digit tokens={dict(answer_tokens)}; batch worked range={min(batch_counts)}..{max(batch_counts)}; "
          f"one-error failures=0; held-out hits=0; exposure={counts}")


def test_batches_and_probe_pairs():
    counts = {arm: data.exposure() for arm in data.DATA_MIXES}
    batches = {arm: lab.make_batch("add", random.Random(101), 512, data_mix=arm,
                                   counts=counts[arm], mix_rng=random.Random(15))
               for arm in data.DATA_MIXES}
    for arm, (x, y) in batches.items():
        total = sum(counts[arm][k] for k in ("ordinary_target_tokens", "retry_target_tokens",
                                             "clean_worked_target_tokens"))
        assert int((y != -100).sum()) == total
        assert x.shape[1] <= lab.CTX
    assert torch.equal((batches["active"][1] != -100), (batches["passive"][1] != -100))
    for split, (one, two) in data.probe_pairs(20):
        assert (one.a, one.b, one.answer) == (two.a, two.b, two.answer)
        assert one.location != two.location
        for item in (one, two):
            assert (item.carry == data.HELD_CARRY) == ("held_carry" in split or "and_carry" in split)
            assert (item.template == data.HELD_TEMPLATE) == ("held_template" in split)
            assert len(item.problem + "=" + item.target("active")) <= lab.CTX
            assert all(data.score_continuation(item, item.fix + "=" + item.answer, True).values())
            score = data.score_continuation(item, f"!{item.location}:?", False)
            assert score == dict(first_wrong_column=True, corrected_local_step=False, final_exact_match=False)
            assert not data.score_continuation(item, item.fix + "=" + item.answer, False)["final_exact_match"]


@pytest.mark.parametrize("arm", ["active", "passive"])
def test_mix_checkpoint(arm, tmp_path):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        args = dict(task="add", trainer="bin-bivote", steps=8, bs=8, dim=16,
                    seed=101, held_n=8, eval_every=4, data_mix=arm, state_digest=True)
        full = lab.run_cell(**args)
        path = tmp_path / "mix.pt"
        lab.run_cell(**args, checkpoint_path=path, checkpoint_step=4, stop_at_checkpoint=True)
        resumed = lab.run_cell(**args, resume_from=path)
        assert full["state_digest"] == resumed["state_digest"]
        assert full["data_exposure"] == resumed["data_exposure"]
        with pytest.raises(ValueError, match="configuration"):
            lab.run_cell(**{**args, "data_mix": "plain"}, resume_from=path)
        model = lab.Tiny(d=16)
        assert model.training
        result = lab.recovery_probe(model, n=2)
        assert model.training
        assert len(result) == 4 and all(row["items"] == 4 and row["pairs"] == 2 for row in result.values())
    finally:
        torch.set_num_threads(previous)


def test_explicit_plain_preserves_legacy_result():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        args = dict(task="add", trainer="bin-bivote", steps=3, bs=8,
                    dim=16, seed=101, held_n=8, state_digest=True)
        legacy = lab.run_cell(**args)
        plain = lab.run_cell(**args, data_mix="plain")
        assert plain.pop("data_mix") == "plain"
        counts = plain.pop("data_exposure")
        assert counts["ordinary_examples"] == 24
        assert counts["retry_target_tokens"] == counts["displaced_ordinary_target_tokens"] == 0
        assert {k: v for k, v in legacy.items() if k != "wall_s"} == {
            k: v for k, v in plain.items() if k != "wall_s"}
    finally:
        torch.set_num_threads(previous)
