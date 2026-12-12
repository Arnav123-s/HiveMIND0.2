from unittest.mock import patch

import torch

from training.experiments.k20b.attribution import FarShuffle, far_permutation, reach
from training.experiments.k20b.model import start
from training.experiments.k20b.pilot import intervene, score


def test_far_only_preserves_attention_set_and_causality():
    m, _ = start(18, True)
    pos = torch.arange(512)
    index = far_permutation(512)
    assert torch.equal(index.sort(dim=1).values, pos.expand_as(index))
    changed = index != pos
    assert not changed[:, 0].any() and changed.sum() > 70_000
    assert (pos[:, None] - pos)[changed].min() >= 128
    x = torch.randint(256, (2, 512))
    with torch.no_grad():
        shuffled = FarShuffle(m)(x)
        torch.testing.assert_close(shuffled[:, :130], m(x)[:, :130], atol=2e-5, rtol=1e-5)
        with patch("training.experiments.k20b.attribution.far_permutation",
                   return_value=pos.expand_as(index)):
            torch.testing.assert_close(FarShuffle(m)(x), m(x), atol=2e-5, rtol=1e-5)


def test_intervention_restores_every_tensor():
    m, t = start(23, True)
    w = torch.randint(256, (2, 513))
    state = [p.detach().clone() for p in m.parameters()]
    r = reach(m, w)
    assert all(row["changed"] > 0 for row in r)
    intact = score(m, w)
    d = intervene(m, t, 1 - t.bits[-1], w, intact)
    assert d["trained"] == score(m, w) and d["reset"] != d["trained"]
    assert m.span is None and all(torch.equal(a, b) for a, b in zip(state, m.parameters(), strict=True))


@torch.no_grad()
def test_cached_interventions_match_every_uncached_score():
    m, tr = start(81, True)
    rows = torch.randint(256, (4, 513))
    trained = tr.bits[-1]
    reset = 1 - trained
    result = intervene(m, tr, reset, rows, score(m, rows))
    for name, state in (("trained", trained), ("reset", reset), ("rotated", trained.roll(1, dims=1))):
        tr.bits[-1] = state
        tr.install()
        m.span = None
        assert result[name] == score(m, rows)
        if name != "rotated":
            assert result[name + "_far_shuffle"] == score(FarShuffle(m), rows)
        m.span = 128
        assert result[name + "_near"] == score(m, rows)
        m.span = 0
        assert result["off"] == score(m, rows)
