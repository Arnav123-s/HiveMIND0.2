"""Pair unrestricted four-core auto against the fastest quiet fixed medians.

This diagnostic never substitutes for a sweep result. Every pair uses two fresh
processes on the same mask. Reverse their launch order on alternate passes.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import tempfile

from checkpoint_inputs import sha256_file
from device_plan import (ENGINE, check_timing, configurations, eligible, launch,
                         paired_ratios, score_sweep)
from p3b_gate import BACKENDS, HASHES, available, prepare
from portable import available_cpus

MODES = ("decode", "prefill")
PAIRS = 4


def winners(startup, sweep):
    """Select from the original trials before any follow-up measurement."""
    forced = startup["backends"]
    scored = score_sweep(sweep["runs"], 4, forced, startup["repeats"])
    if any(sweep[k] != value for k, value in scored.items()):
        raise ValueError("four-core sweep disagrees with raw trials")
    fixed, _, _ = configurations(4, forced)
    by_mode = {}
    for mode in MODES:
        # Even if all auto trials were noisy, quiet fixed rates still let us
        # identify an independent comparator. Explicitly list any missing arms.
        rates = {}
        for key in fixed:
            values = [r[mode + "_tok_s"] for r in sweep["runs"][key] if eligible(r, mode)]
            if values:
                rates[key] = median(values)
        best = max(rates, key=rates.get, default=None)
        by_mode[mode] = dict(fixed=best, startup_fixed_tok_s=rates.get(best),
                             missing_fixed=sorted(fixed.keys() - rates.keys()),
                             quiet_pairs=0, quiet_median=None, trials=[])
    return by_mode


def observe(common, startup, sweep, key, trial, position):
    backend, threads = ("auto", "auto") if key == "auto" else key.split("/")
    raw = launch(common, sweep["affinity"], "--eval-backend", backend, "--threads", threads,
                 "--bench-selected", "--bench-tokens", startup["decode_tokens"])
    if (raw["cpu_model"] != startup["cpu"] or available(raw) != startup["backends"]
            or raw["worker_limit"] != 4 or raw["physical_cores"] != 4 or raw["autotune_cached"]
            or raw["packed_sha256"] != HASHES["p3b_packed_weights.bin"]):
        raise ValueError("paired machine, dispatch or model mismatch")
    row = dict(trial=trial, position=position, probes=raw["autotune_probes"],
               tune_s=raw["autotune_seconds"], peak_rss_mib=raw["peak_rss_mib"], **raw["timing"])
    check_timing(row)
    for phase in ("load", *MODES):
        check_timing(row["phases"][phase])
    names = {value: name for name, value in BACKENDS.items()}
    for mode, count in zip(MODES, (raw["threads_used"], raw["prefill_threads"])):
        choice = f'{names[raw[mode + "_backend"]]}/{count}'
        rate = raw["selected_" + mode + "_tok_s"]
        digest = raw[mode + "_logits_sha256"]
        if (not math.isfinite(rate) or rate <= 0 or not 1 <= count <= 4
                or digest != sweep[mode + "_sha256"] or len(digest) != 64
                or key != "auto" and (choice != key or row["probes"])):
            raise ValueError("invalid paired throughput, logits or thread choice")
        row[mode + "_tok_s"] = rate
        row[mode + "_choice"] = choice
        row[mode + "_sha256"] = digest
    return row


def follow_up(common, startup, sweep):
    by_mode = winners(startup, sweep)
    # Share measurements if both modes had the same winner.
    runs = {m["fixed"]: {"auto": [], m["fixed"]: []} for m in by_mode.values() if m["fixed"]}
    for i in range(PAIRS):
        for fixed, arms in runs.items():
            order = ("auto", fixed) if i % 2 == 0 else (fixed, "auto")
            for pos, key in enumerate(order, 1):
                arms[key].append(observe(common, startup, sweep, key, i + 1, pos))
            print(i + 1, order, [arms[key][-1]["steal_pct"] for key in order], flush=True)
    for mode, info in by_mode.items():
        fixed = info["fixed"]
        if fixed:
            ratios = paired_ratios(runs[fixed], ("auto", fixed))
            info.update(ratios[f"{mode} auto vs {fixed}"])
    return dict(by_mode=by_mode, runs=runs, pairs_per_setting=PAIRS)


def run(export, receipt):
    startup = json.loads(receipt.read_text())
    sweep, = [row for row in startup["sweeps"] if row["cores"] == 4]
    cpus = sweep["affinity"]
    if (startup["hashes"] != HASHES or startup["repeats"] < 5
            or startup["decode_tokens"] != 256 or startup["prefill_tokens"] != 512
            or len(cpus) != 4 or len(set(cpus)) != 4 or not set(cpus) <= available_cpus()):
        raise ValueError("invalid startup receipt or unavailable four-core mask")
    with tempfile.TemporaryDirectory() as tmp:
        shared = Path(tmp) / "shared.bin"
        prepare(export, shared)
        common = [ENGINE, "--packed", export / "p3b_packed_weights.bin",
                  "--expected-sha256", HASHES["p3b_packed_weights.bin"],
                  "--scales", export / "p3b_scales.json", "--shared", shared,
                  "--held", export / "p3b_eval_slice.bin"]
        return dict(cpu=startup["cpu"], affinity=cpus, startup_sha256=sha256_file(receipt),
                    hashes=HASHES, decode_tokens=256, prefill_tokens=512,
                    **follow_up(common, startup, sweep))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("startup", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run(args.export, args.startup)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["by_mode"], indent=2))
