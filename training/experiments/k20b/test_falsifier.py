from copy import deepcopy

import pytest
import torch

from training.experiments.k20b import decision, falsifier, pilot
from training.experiments.k20b.model import start, update
from training.experiments.k20b.test_decision import fake


def test_only_head_bits_frozen():
    # Independent reference discards head proposals after every ordinary step.
    m, tr = start(pilot.PILOT_SEED, True)
    ref, other = start(pilot.PILOT_SEED, True)
    bits = tr.bits[-1].clone()
    rows = [p.detach().clone() for p in (tr.alpha[-1], tr.beta[-1])]
    body = [b.clone() for b in tr.bits[:-1]]
    pilot.freeze_head(m, tr)
    proposals = flips = 0
    for i, w in enumerate(torch.randint(256, (8, 2, 65))):
        assert update(m, tr, w, i) == update(ref, other, w, i)
        proposals += int((other.bits[-1] != bits).sum())
        other.bits[-1] = bits.clone()
        other.install()
        assert torch.equal(tr.bits[-1], bits)
        flips += sum(int((a != b).sum()) for a, b in zip(body, tr.bits[:-1], strict=True))
        body = tr.bits[:-1]
        for a, b in zip(m.parameters(), ref.parameters(), strict=True):
            assert torch.equal(a, b)
        for rng in ("rng", "extra_rng"):
            assert torch.equal(getattr(tr, rng).get_state(), getattr(other, rng).get_state())
    assert proposals > 0 and tr.flips == flips > 0
    for initial, actual in zip(rows, (tr.alpha[-1], tr.beta[-1]), strict=True):
        assert (initial != actual).any()
    with pytest.raises(ValueError):
        pilot.freeze_head(m, tr)


def test_falsifier_is_pilot_only():
    with pytest.raises(ValueError, match="pilot-only"):
        pilot.worker(pilot.PILOT_SEED, False, None, dict(falsifier=True, pilot=False))
    with pytest.raises(ValueError, match="pilot-only"):
        pilot.worker(pilot.PILOT_SEED + 1, False, None, dict(falsifier=True, pilot=True))


def test_falsifier_checks_and_signs():
    pair = fake(0)
    trained = pair["treatment"]
    frozen = pair["control"]
    frozen.update(deepcopy({k: trained[k] for k in ("capacity", "reach", "ablation")}))
    for arm, a in (("trained", trained), ("frozen", frozen)):
        a.update(arm=arm, pilot=True, seed=977, panels=decision.PANELS[True], targets=8192,
                 initial_head="a"*64, extra_rng="b"*64, initial_head_bits="c"*64,
                 final_head_bits=("d" if a is trained else "c")*64,
                 head_changes_by_step=[2 if a is trained else 0]*256, alpha_changed=128,
                 beta_changed=128)
        a["a_after_a"], a["a_after_b"], a["b_c"] = [3.]*16, [3.]*16, a["b_c"][:32]
        for key, values in a["ablation"].items():
            a["ablation"][key] = values[:32]
    d = frozen["ablation"]
    d.update(changes=[0, 0], trained=frozen["b_c"], trained_near=d["reset_near"],
             trained_far_shuffle=d["reset_far_shuffle"])
    result = falsifier.summarize(pair, [0, 1])
    assert result["trained_gain"] == pytest.approx(.04)
    assert result["trained_minus_frozen_loss"] == pytest.approx(-.04)
    assert result["bpb"]["trained"]["shuffle_cost"] == pytest.approx(.07)
    assert result["bpb"]["frozen"]["shuffle_cost"] == pytest.approx(.02)
    assert result["gain_met"] and result["shuffle_met"]
    with pytest.raises(ValueError, match="capacity"):
        decision.validate(pair, [0, 1], 0, pilot=True)
    frozen["head_changes_by_step"][12] = 1
    with pytest.raises(ValueError, match="moved"):
        falsifier.summarize(pair, [0, 1])
