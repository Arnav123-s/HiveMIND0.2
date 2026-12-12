"""Exercise the separate four-core diagnostic without the private export."""
import pytest

from cpu_steal import elapsed
from device_plan import configurations, score_sweep
import paired_stability as paired


def timing(stolen=0):
    phases = {phase: elapsed((0, 0), (100, 0)) for phase in ("load", "decode", "prefill")}
    return dict(phases=phases, **elapsed((0, 0), (100, stolen)))


def startup_receipt(prefill=3, noisy=False):
    start = dict(backends=["scalar"], repeats=5, cpu="test", decode_tokens=256)
    fixed, settings, order = configurations(4, start["backends"])
    runs = {key: [] for key in settings}
    for i in range(start["repeats"]):
        for position, key in enumerate(order if i % 2 == 0 else order[::-1], 1):
            choice = key if key in fixed else "scalar/2"
            # The fastest raw point is ineligible.
            ticks = 5 if noisy or key == "scalar/4" else 0
            decode = {"scalar/2": 90, "scalar/4": 110}.get(choice, 60)
            row = dict(decode_choice=choice, prefill_choice=choice, decode_tok_s=decode,
                       prefill_tok_s=120 if choice == f"scalar/{prefill}" else 100,
                       probes=int(key not in fixed), tune_s=.5, peak_rss_mib=80,
                       trial=i+1, position=position, **timing(ticks))
            runs[key].append(row)
    sweep = dict(cores=4, runs=runs, affinity=[1, 3, 5, 7], decode_sha256="a"*64,
                 prefill_sha256="b"*64, **score_sweep(runs, 4, start["backends"], 5))
    return start, sweep


def launches(monkeypatch, corrupt=False):
    history = []

    def launch(common, cpus, backend_flag, backend, threads_flag, threads, *args):
        assert cpus == [1, 3, 5, 7] and args == ("--bench-selected", "--bench-tokens", 256)
        auto = backend == "auto"
        history.append("auto" if auto else f"{backend}/{threads}")
        n = 2 if auto else int(threads)
        return dict(cpu_model="test", has_avx512_vpopcntdq=False, has_avx2=False, has_neon=False,
                    physical_cores=4, worker_limit=4, autotune_cached=False, autotune_probes=int(auto),
                    autotune_seconds=.4, peak_rss_mib=80, packed_sha256=paired.HASHES["p3b_packed_weights.bin"],
                    timing=timing(5 if len(history) == 2 else 0),
                    decode_backend="scalar_fallback", prefill_backend="scalar_fallback",
                    threads_used=n, prefill_threads=n, selected_decode_tok_s=95 if auto else 100,
                    selected_prefill_tok_s=180 if auto else 200, decode_logits_sha256="a"*64,
                    prefill_logits_sha256=("c" if corrupt else "b")*64)

    monkeypatch.setattr(paired, "launch", launch)
    return history


def test_distinct_quiet_winners_and_alternating_pairs(monkeypatch):
    history = launches(monkeypatch)
    report = paired.follow_up([], *startup_receipt())
    assert history == ["auto", "scalar/2", "auto", "scalar/3",
                       "scalar/2", "auto", "scalar/3", "auto"] * 2
    dec, pre = (report["by_mode"][mode] for mode in paired.MODES)
    assert (dec["fixed"], dec["quiet_pairs"], dec["quiet_median"]) == ("scalar/2", 3, .95)
    assert (pre["fixed"], pre["quiet_pairs"], pre["quiet_median"]) == ("scalar/3", 4, .9)
    assert dec["missing_fixed"] == ["scalar/4"]
    assert dec["trials"][0]["denominator_steal_pct"] == 5 and not dec["trials"][0]["quiet"]


def test_shared_winner_runs_only_four_pairs(monkeypatch):
    history = launches(monkeypatch)
    report = paired.follow_up([], *startup_receipt(prefill=2))
    assert len(history) == 8 and list(report["runs"]) == ["scalar/2"]
    assert all(mode["quiet_pairs"] == 3 for mode in report["by_mode"].values())


def test_no_quiet_fixed_comparator_is_inconclusive(monkeypatch):
    history = launches(monkeypatch)
    report = paired.follow_up([], *startup_receipt(noisy=True))
    assert not history
    for mode in report["by_mode"].values():
        assert mode["fixed"] is mode["quiet_median"] is None and mode["quiet_pairs"] == 0


def test_reject_mismatched_hash_and_altered_winner(monkeypatch):
    history = launches(monkeypatch, corrupt=True)
    start, sweep = startup_receipt()
    with pytest.raises(ValueError, match="logits"):
        paired.follow_up([], start, sweep)
    assert len(history) == 1
    sweep["scores"]["decode"]["best"] = "scalar/1"
    with pytest.raises(ValueError, match="disagrees"):
        paired.follow_up([], start, sweep)
    assert len(history) == 1
