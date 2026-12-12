"""Negative controls for collapse, paired timing and threshold edge cases."""

import hashlib

import pytest

torch = pytest.importorskip("torch")
from training.experiments.w20 import analyze, data, screen
from training.experiments.w20.diagnostics import _residual_ms, diagnose
from training.experiments.w20.model import Hourglass


def test_interleaving_projects_to_both_matched_triplets():
    for i in range(16):
        seq = screen.order(i)
        assert sorted(seq) == sorted(screen.ARMS)
        for stride in screen.STRIDES:
            triple = "".join(a[0] for a in seq if a == "S" or int(a[1:]) == stride)
            assert triple == screen.ORDERS[i % 6]


def test_wall_budget_requires_a_completed_step():
    assert [screen.last_step([10, 30, 2], t) for t in (9, 10, 39, 40, 41, 42)] == [0, 1, 1, 2, 2, 3]
    with pytest.raises(RuntimeError, match="incomplete"):
        analyze.validate([], dict(base=screen.BASE, archive=data.ARCHIVE_SHA,
                                  books=list(data.PREFIXES.values()), deterministic=True,
                                  threads=1, affinity=[0]), {}, {})


def test_t_bounds_and_strict_margins():
    stats = analyze.interval(range(16))
    assert stats["mean"] == 7.5
    assert stats["lower95"] == pytest.approx(7.5 - 1.7530503557 * (68 / 3) ** .5 / 4)
    assert sum(stats["ci95"]) == pytest.approx(15)
    for samples in ([1] * 15, [1] * 15 + [float("nan")]):
        with pytest.raises(RuntimeError):
            analyze.interval(samples)
    assert not analyze.performance(1.5, 0, .010)
    assert not analyze.performance(1.6, -.015, .009)
    assert analyze.performance(1.51, -.0149, .009)
    assert analyze.performance(1, -.1, .01001)


def test_verified_source_rejects_corrupt_cache(tmp_path):
    archive = tmp_path / "bad.zip"
    archive.write_bytes(bytes(data.ARCHIVE_BYTES))
    assert hashlib.sha256(archive.read_bytes()).hexdigest() != data.ARCHIVE_SHA
    with pytest.raises(ValueError, match="SHA-256"):
        data.load_books(archive)


def test_scaled_group_bias_fails_residual_check():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        offset = torch.randn(32, dtype=torch.float64)
        base = torch.randn(2, 16, 32, dtype=torch.float64)
        bias = torch.randn(2, 2, 32, dtype=torch.float64).repeat_interleave(8, dim=1)
        scale = torch.randn(2, 16, 1, dtype=torch.float64)
        effect = scale * base + (scale + 1) * bias
        effect -= effect.mean(-1, keepdim=True)
        assert _residual_ms(base + offset, effect, offset).sqrt().max() < analyze.FLOOR


@pytest.mark.parametrize("stride", [8, 16])
def test_diagnostic_separates_nonlinear_path_from_hostile(stride):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(101)
        panel = torch.randint(256, (4, 65))
        model = Hourglass(stride)
        clean = diagnose(model, panel)
        hostile = Hourglass(stride, hostile=True)
        torch.nn.init.normal_(hostile.bias_head.weight, std=.1)
        bias = diagnose(hostile, panel)
        assert clean["residual_min_row_rms"] > analyze.FLOOR > bias["residual_rms"]
        assert clean["swap_effect_rms"] > analyze.FLOOR
        # A projection that varies across groups can still be constant within each.
        assert bias["delta_min_row_rms"] > analyze.FLOOR > bias["effect_rms"]
        for p in model.blocks[1].parameters():
            p.detach().zero_()
        flat = diagnose(model, panel)
        assert flat["delta_rms"] == flat["residual_rms"] == flat["swap_effect_rms"] == 0
