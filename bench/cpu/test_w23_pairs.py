"""Quiet pairs, exact logits and high-water memory checks without the private export."""
import pytest

from cpu_steal import elapsed
from w23_pairs import run_case


def sample(seconds, steal=0, rss=100, digest="a"):
    timing = elapsed((0, 0), (100, steal)) if steal is not None else elapsed(None)
    return dict(seconds=seconds, peak_rss_kib=rss, sha256=digest * 64, **timing)


def test_paired_ratios_reverse_order_and_exclude_warmup_and_both_halves_of_noise():
    history = []

    def arm(label, rows):
        def measure(length, repeats):
            history.append((label, length, repeats))
            return rows.pop(0)
        return measure

    workers = {"base": arm("B", [sample(.2), sample(2), sample(1), sample(7), sample(8)]),
               "candidate": arm("C", [sample(.1), sample(1), sample(90, 5, 500, "b"),
                                      sample(2), sample(4)])}
    row = run_case(workers, 7, 3, .4)
    assert history == [(a, 7, 1) for a in "BC"] + [(a, 7, 4) for a in "BCCBBCCB"]
    assert [t["quiet"] for t in row["trials"]] == [True, False, True, True]
    assert row["speedup"] == 2 and row["latency_ratio"] == .5
    assert row["rss_ratio"] == 5 and not row["exact"]


def test_missing_or_noisy_arms_never_make_a_pair_across_trials():
    def arm(steals):
        return lambda length, repeats: sample(1, steals.pop(0))

    row = run_case({"base": arm([0, None, 0, 6]), "candidate": arm([0, 0, 5, 0])}, 128, 1, .15)
    assert row["quiet_pairs"] == 0 and row["exact"]
    assert row["speedup"] is row["latency_ratio"] is row["median_ms"] is None


@pytest.mark.parametrize("corrupt", [{"steal_pct": 1}, {"seconds": 0}, {"sha256": ""}])
def test_invalid_worker_observation(corrupt):
    with pytest.raises(ValueError):
        run_case({"base": lambda *_: {**sample(1), **corrupt}}, 128, 1, .15)
