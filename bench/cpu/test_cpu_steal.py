"""Quiet-window eligibility and consecutive four-core pairs, no model needed."""
import pytest

from cpu_steal import elapsed, quiet, snapshot
from device_plan import compare, eligible, paired_order, paired_ratios


def test_steal_excludes_guest_columns_and_ignores_individual_cpus(tmp_path):
    stat = tmp_path / "stat"
    stat.write_text("cpu  40 10 20 20 2 1 1 6 7 4\ncpu0 0 0 0 0 0 0 0 0 0 0\n")
    before = snapshot(stat)
    assert before == (100, 6)
    stat.write_text("cpu  80 20 40 41 4 2 2 11 15 10\n")
    assert elapsed(before, snapshot(stat)) == dict(total_ticks=100, steal_ticks=5,
                                                   steal_pct=5.0, host_noisy=True)
    assert not quiet(elapsed(before, (200, 11)))
    assert quiet(elapsed(before, (201, 11)))


def test_unmeasured_intervals_are_never_quiet(tmp_path):
    path = tmp_path / "stat"
    assert snapshot(path) is None
    for raw in ("", "cpu0 1 2 3 4 5 6 7 8", "cpu 1 2 3 4 5 6 7", "cpu 1 2 3 4 5 6 7 bad"):
        path.write_text(raw)
        assert snapshot(path) is None
    assert elapsed(None)["host_noisy"] is None
    for after in ((100, 1), (90, 0), (101, 3), (110, 0)):
        timing = elapsed((100, 1), after)
        assert timing["steal_pct"] is timing["host_noisy"] is None
        assert not quiet(timing)


def sample(rate, choice, *, trial=1, position=1, steal=0, load=0, decode=0):
    def measure(stolen):
        return elapsed((0, 0), (100, stolen))
    return dict(decode_tok_s=rate, prefill_tok_s=rate, decode_choice=choice, prefill_choice=choice,
                probes=2, trial=trial, position=position, **measure(steal),
                phases=dict(load=measure(load), decode=measure(decode), prefill=measure(0)))


def test_noise_does_not_pollute_fixed_medians_or_excuse_a_quiet_bad_pick():
    fixed = ["avx2/1", "avx2/2"]
    runs = {"avx2/1": [sample(90, "avx2/1"), sample(1000, "avx2/1", steal=5)],
            "avx2/2": [sample(100, "avx2/2")],
            "auto": [sample(95, "avx2/2"), sample(10, "avx2/1", load=5)]}
    result = compare(runs, "decode", "auto", fixed, quiet_only=True)
    assert result["passed"] and result["ratio"] == .95
    assert result["choice_ratios"] == [1]
    runs["auto"].append(sample(110, "avx2/1"))
    assert not compare(runs, "decode", "auto", fixed, quiet_only=True)["passed"]
    runs["avx2/1"].pop(0)
    incomplete = compare(runs, "decode", "auto", fixed, quiet_only=True)
    assert incomplete["passed"] is incomplete["ratio"] is None
    assert incomplete["missing"] == ["avx2/1"]


def test_paired_arms_must_be_adjacent_and_both_quiet_for_that_mode():
    order = paired_order(["avx2/4", "avx2/3"])
    assert order == ["avx2/3", "avx2/4"]
    runs = {"avx2/3": [sample(100, "avx2/3"), sample(50, "avx2/3", trial=2, position=2)],
            "avx2/4": [sample(60, "avx2/4", position=2, decode=5), sample(55, "avx2/4", trial=2)]}
    assert not eligible(runs["avx2/4"][0], "decode")
    pairs = paired_ratios(runs, order)
    decode = pairs["decode avx2/4 vs avx2/3"]
    assert decode["quiet_pairs"] == 1 and decode["quiet_median"] == 1.1
    assert [row["first"] for row in decode["trials"]] == ["avx2/3", "avx2/4"]
    assert pairs["prefill avx2/4 vs avx2/3"]["quiet_median"] == pytest.approx(.85)
    runs["avx2/4"][0]["position"] = 4
    with pytest.raises(ValueError, match="non-adjacent"):
        paired_ratios(runs, order)


def test_four_core_order_preserves_every_setting_and_stability_pairs():
    settings = [f"{isa}/{threads}" for isa in ("avx2", "avx512", "scalar")
                for threads in (1, 2, 3, 4, "auto")] + ["auto"]
    order = paired_order(settings)
    assert sorted(order) == sorted(settings)
    for axis in (("avx2/3", "avx2/4", "auto", "avx512/1"),
                 ("avx512/3", "avx512/4"), ("scalar/2", "scalar/3")):
        assert all(order.index(b) - order.index(a) == 1 for a, b in zip(axis, axis[1:]))


def test_all_noisy_sweep_retains_every_trial_without_a_verdict(monkeypatch):
    import device_plan

    def trial(common, cpus, flag, backend, thread_flag, threads, *args):
        timing = elapsed((0, 0), (100, 5))
        timing["phases"] = {phase: elapsed((0, 0), (100, 0)) for phase in ("load", "decode", "prefill")}
        n = 4 if threads == "auto" else threads
        return dict(physical_cores=4, worker_limit=4, decode_backend="scalar_fallback",
                    prefill_backend="scalar_fallback", threads_used=n, prefill_threads=n,
                    decode_logits_sha256="a" * 64, prefill_logits_sha256="b" * 64,
                    selected_decode_tok_s=100, selected_prefill_tok_s=200, peak_rss_mib=20,
                    autotune_seconds=1, autotune_probes=int(threads == "auto"), timing=timing)

    monkeypatch.setattr(device_plan, "launch", trial)
    result = device_plan.sweep([], [0, 1, 2, 3], 4, 5, 256, ["scalar"], quiet_only=True)
    assert result["passed"] is None
    assert len(result["runs"]) == 6
    assert all(len(rows) == 5 for rows in result["runs"].values())
    assert all(score["passed"] is None for score in result["scores"].values())
    pair = result["paired"]["decode scalar/3 vs scalar/2"]
    assert len(pair["trials"]) == 5 and not pair["quiet_pairs"] and pair["quiet_median"] is None
    for field in ("scores", "paired", "passed", "max_cold_s", "peak_rss_mib", "quiet_only"):
        assert result[field] == device_plan.score_sweep(result["runs"], 4, ["scalar"], 5)[field]
    row = result["runs"]["auto"][0]
    row["host_noisy"] = False
    with pytest.raises(ValueError, match="inconsistent steal"):
        device_plan.score_sweep(result["runs"], 4, ["scalar"], 5)
    row["host_noisy"] = True
    del row["phases"]["prefill"]
    with pytest.raises(ValueError, match="missing phase timing"):
        device_plan.score_sweep(result["runs"], 4, ["scalar"], 5)
