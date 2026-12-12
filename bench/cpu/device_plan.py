"""Verify Engine B's native device plan on a Linux CPU with the pinned P3b export."""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
import tempfile

from cpu_steal import elapsed, quiet, snapshot
from p3b_gate import HASHES, prepare, BACKENDS, available
from portable import available_cpus, executable_path

ENGINE = executable_path("binary_engine")
MIB = 2**20
GB = 10**9


def launch(common, cpus, *extra, refusal=False):
    """A fresh process per trial. wait4 captures peak RSS even for early refusals."""
    if not sys.platform.startswith("linux") or not hasattr(os, "wait4"):
        raise RuntimeError("Pinned cloud timing needs Linux taskset and wait4. "
                           "Use sr3-laptop.py --check for local qualification.")
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile() as log:
        dest = Path(tmp) / "run.json"
        cmd = ["taskset", "-c", ",".join(map(str, cpus)), *common, *extra, "--json-out", dest]
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_DYNAMIC="FALSE",
                   OMP_MAX_ACTIVE_LEVELS="1")
        actions = [(os.POSIX_SPAWN_DUP2, log.fileno(), fd) for fd in (1, 2)]
        before = snapshot()
        pid = os.posix_spawnp("taskset", list(map(str, cmd)), env, file_actions=actions)
        _, status, usage = os.wait4(pid, 0)
        timing = elapsed(before)
        code = os.waitstatus_to_exitcode(status)
        log.seek(0)
        output = log.read().decode()
        if refusal:
            if (code != 1 or "RAM cap exceeded" not in output or "Loaded packed" in output
                    or dest.exists()):
                raise RuntimeError(f"Expected pre-load RAM refusal, got exit {code}\n{output}")
            return dict(refused=True, exit_code=code, peak_rss_mib=usage.ru_maxrss / 1024, **timing)
        if code:
            raise RuntimeError(f"Engine exit {code}\n{output}")
        row = json.loads(dest.read_text())
        if "--bench-selected" in extra:
            timing["phases"] = {}
            for mode in ("load", "decode", "prefill"):
                a, b = row.pop(f"{mode}_ticks")
                # A missing terminal read cannot be reconstructed after the process exits.
                timing["phases"][mode] = elapsed(a, b) if b is not None else elapsed(None)
        row["timing"] = timing
        row["peak_rss_mib"] = max(row["peak_rss_mib"], usage.ru_maxrss / 1024)
        if (row["peak_rss_mib"] * MIB >= min(2 * GB, row["ram_cap_bytes"]) or
                row["reserved_bytes"] > row["ram_cap_bytes"] or
                not 0 < row["ram_cap_bytes"] <= 9_500_000_000):
            raise RuntimeError("Memory gate failed")
        return row


def check_memory(common, cpus):
    rows = []
    hashes = set()
    for limit in [None, 1 * GB, 2 * GB, 4 * GB, 8 * GB, 12 * GB, 128 * MIB]:
        arg = [] if limit is None else ["--ram-cap-bytes", limit]
        row = launch(common, cpus, "--threads", 1, "--eval-bpb", "--bpb-blocks", 1, *arg)
        if limit is not None and row["ram_cap_bytes"] > limit:
            raise RuntimeError("Ignored user RAM cap")
        hashes.add(row["held_out_logits_sha256"])
        rows.append(dict(request_bytes=limit, effective_bytes=row["ram_cap_bytes"],
                         reserved_bytes=row["reserved_bytes"], peak_rss_mib=row["peak_rss_mib"],
                         refused=False, exit_code=0, **row["timing"]))
    for limit in (1, 32 * MIB, 64 * MIB, 90 * MIB):
        for _ in range(2):
            row = launch(common, cpus, "--threads", 1, "--plan", "--ram-cap-bytes", limit,
                         refusal=True)
            rows.append(dict(request_bytes=limit, **row))
    return dict(passed=len(hashes) == 1 and len(next(iter(hashes))) == 64, cases=rows,
                admitted_logits_sha256=sorted(hashes), over_budget_admissions=0,
                peak_rss_mib=max(r["peak_rss_mib"] for r in rows))


def check_timing(row):
    """Validate even discarded observations against their counter deltas."""
    fields = {"total_ticks", "steal_ticks", "steal_pct", "host_noisy"}
    if not fields <= row.keys():
        raise ValueError("missing steal measurement")
    total, steal = row["total_ticks"], row["steal_ticks"]
    if total is None and steal is None:
        expected = dict.fromkeys(fields)
    elif type(total) is int and type(steal) is int:
        expected = elapsed((0, 0), (total, steal))
    else:
        raise ValueError("invalid steal counters")
    if (row["host_noisy"] is not expected["host_noisy"] or
            row["steal_pct"] != expected["steal_pct"]):
        raise ValueError("inconsistent steal measurement")


def eligible(row, workload):
    # Guard the cold trial (including tuning) and the timed workload itself.
    # A noisy prefill must not disappear inside a longer decode interval.
    return quiet(row) and quiet(row["phases"][workload]) and (
        not row["probes"] or quiet(row["phases"]["load"]))


def compare(runs, workload, automatic, fixed, *, quiet_only=False):
    rate = f"{workload}_tok_s"
    # External timings only. The tuner's internal samples never enter this score.
    if quiet_only:
        runs = {key: [r for r in rows if eligible(r, workload)] for key, rows in runs.items()}
    counts = {k: len(runs[k]) for k in [*fixed, automatic]}
    if not all(counts.values()):
        # Never silently shrink the competing field when an ISA was noisy.
        return dict(counts=counts, passed=None, ratio=None, choice_ratios=[],
                    choices=[r[workload + "_choice"] for r in runs[automatic]],
                    missing=[k for k, count in counts.items() if not count])
    rates = {key: median(row[rate] for row in runs[key]) for key in fixed}
    fastest = max(rates, key=rates.get)
    auto_rate = median(row[rate] for row in runs[automatic])
    choices = [r[workload + "_choice"] for r in runs[automatic]]
    ratio = auto_rate / rates[fastest]
    choice_ratios = [rates[c] / rates[fastest] for c in choices]
    return dict(counts=counts, best=fastest, best_tok_s=rates[fastest], auto_tok_s=auto_rate,
                ratio=ratio, choices=choices, choice_ratios=choice_ratios,
                fixed_tok_s=rates, passed=ratio >= 0.95 and min(choice_ratios) >= 0.95)


def paired_order(settings):
    """Keep W13c's unstable four-core alternatives adjacent in both directions."""
    order = ["scalar/1", "scalar/2", "scalar/3", "scalar/auto", "scalar/4",
             "avx2/1", "avx2/2", "avx2/auto", "avx2/3", "avx2/4",
             "auto", "avx512/1", "avx512/2", "avx512/3", "avx512/4", "avx512/auto"]
    return [k for k in order if k in settings] + [k for k in settings if k not in order]


def paired_ratios(runs, order):
    """Use only adjacent launches in the same pass. Never pair across a noisy arm."""
    pairs = {}
    for left, right in zip(order, order[1:]):
        # Compare within each ISA, or unrestricted auto to a fixed setting.
        if "auto" not in (left, right) and left.split("/")[0] != right.split("/")[0]:
            continue
        num, den = (left, right) if left.endswith("auto") else (right, left)
        if den.endswith("auto"):
            continue
        for mode in ("decode", "prefill"):
            rows = []
            for a, b in zip(runs[num], runs[den], strict=True):
                if a["trial"] != b["trial"] or abs(a["position"] - b["position"]) != 1:
                    raise ValueError("non-adjacent timing pair")
                valid = eligible(a, mode) and eligible(b, mode)
                rows.append(dict(trial=a["trial"], first=num if a["position"] < b["position"] else den,
                                 numerator_steal_pct=a["steal_pct"], denominator_steal_pct=b["steal_pct"],
                                 quiet=valid, ratio=a[mode + "_tok_s"] / b[mode + "_tok_s"]))
            ratios = [r["ratio"] for r in rows if r["quiet"]]
            pairs[f"{mode} {num} vs {den}"] = dict(quiet_pairs=len(ratios), trials=rows,
                                                   quiet_median=median(ratios) if ratios else None)
    return pairs


def configurations(cores, forced):
    fixed = {f"{b}/{n}": (b, n) for b in forced for n in range(1, cores + 1)}
    settings = {**fixed, "auto": ("auto", "auto")}
    # Grade thread tuning within each ISA as well as unrestricted dispatch.
    for backend in forced:
        settings[f"{backend}/auto"] = (backend, "auto")
    order = paired_order(settings) if cores == 4 else list(settings)
    return fixed, settings, order


def score_sweep(runs, cores, forced, repeats, *, quiet_only=True):
    """Rebuild choice, rate and paired comparisons from raw observations."""
    fixed, settings, order = configurations(cores, forced)
    if set(runs) != set(settings) or any(len(rows) != repeats for rows in runs.values()):
        raise ValueError("incomplete sweep")
    for key, rows in runs.items():
        backend, threads = settings[key]
        for i, row in enumerate(rows):
            sequence = order[::-1] if i % 2 else order
            if row["trial"] != i + 1 or row["position"] != sequence.index(key) + 1:
                raise ValueError("out-of-order sweep")
            if quiet_only:
                check_timing(row)
                phases = row.get("phases", {})
                if set(phases) != {"load", "decode", "prefill"}:
                    raise ValueError("missing phase timing")
                for phase in phases.values():
                    check_timing(phase)
            for mode in ("decode", "prefill"):
                rate, choice = row[mode + "_tok_s"], row[mode + "_choice"]
                if (not math.isfinite(rate) or rate <= 0 or choice not in fixed
                        or backend != "auto" and fixed[choice][0] != backend
                        or threads != "auto" and (key != choice or row["probes"])):
                    raise ValueError("invalid rate or dispatch")
    scores = {w: compare(runs, w, "auto", fixed, quiet_only=quiet_only) for w in ("decode", "prefill")}
    for backend in forced:
        same_isa = [key for key, (b, _) in fixed.items() if b == backend]
        for mode in ("decode", "prefill"):
            scores[f"{backend}_{mode}"] = compare(runs, mode, f"{backend}/auto", same_isa, quiet_only=quiet_only)
    peak = max(row["peak_rss_mib"] for series in runs.values() for row in series)
    cold = max(row["tune_s"] for series in runs.values() for row in series)
    complete = all(s["passed"] is not None for s in scores.values())
    passed = (cold <= 2 and all(s["passed"] for s in scores.values())) if complete else None
    pairs = paired_ratios(runs, order) if cores == 4 and quiet_only else {}
    return dict(peak_rss_mib=peak, max_cold_s=cold, paired=pairs, passed=passed,
                quiet_only=quiet_only, scores=scores)


def sweep(common, cpu_ids, cores, repeats, tokens, forced, *, quiet_only=False):
    cpus = cpu_ids[:cores]
    if len(cpus) != cores:
        raise ValueError(f"Need {cores} distinct CPUs for this sweep")
    _, settings, order = configurations(cores, forced)
    runs = {key: [] for key in settings}
    hashes = set()
    for i in range(repeats):
        # Reverse the order on alternating passes to balance drift.
        for pos, key in enumerate(order[::(-1 if i % 2 else 1)], 1):
            backend, threads = settings[key]
            r = launch(common, cpus, "--eval-backend", backend, "--threads", threads,
                       "--bench-selected", "--bench-tokens", tokens)
            if r["physical_cores"] != cores or r["worker_limit"] != cores:
                raise RuntimeError("Requested affinity exceeds the actual physical/worker limit")
            if backend in BACKENDS and any(r[w + "_backend"] != BACKENDS[backend]
                                           for w in ("decode", "prefill")):
                raise RuntimeError("Forced ISA mismatch")
            counts = r["threads_used"], r["prefill_threads"]
            if threads != "auto" and (counts != (threads, threads) or r["autotune_probes"]):
                raise RuntimeError("Fixed-count override failed")
            if not all(1 <= n <= cores for n in counts):
                raise RuntimeError("Invalid thread count")
            hashes.add((r["decode_logits_sha256"], r["prefill_logits_sha256"]))
            names = {value: name for name, value in BACKENDS.items()}
            runs[key].append(dict(
                decode_choice=f'{names[r["decode_backend"]]}/{counts[0]}',
                prefill_choice=f'{names[r["prefill_backend"]]}/{counts[1]}',
                decode_tok_s=r["selected_decode_tok_s"], prefill_tok_s=r["selected_prefill_tok_s"],
                tune_s=r["autotune_seconds"], probes=r["autotune_probes"],
                peak_rss_mib=r["peak_rss_mib"], position=pos, trial=i + 1, **r.get("timing", {})))
            print(cores, i + 1, key, runs[key][-1], flush=True)
    decode, prefill = next(iter(hashes))
    if len(hashes) != 1 or len(decode) != 64 or len(prefill) != 64:
        raise RuntimeError("Benchmark logit hash mismatch")
    return dict(cores=cores, affinity=cpus, decode_sha256=decode, prefill_sha256=prefill,
                runs=runs, **score_sweep(runs, cores, forced, repeats, quiet_only=quiet_only))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--suite", choices=["threads", "ram"], required=True)
    parser.add_argument("--cpus", type=int, nargs="+", default=sorted(available_cpus()))
    parser.add_argument("--cores", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--tokens", type=int, default=256)
    args = parser.parse_args()
    if (len(set(args.cpus)) != len(args.cpus) or not set(args.cpus) <= available_cpus()
            or min(args.cores) < 1 or args.repeats < 1):
        parser.error("invalid CPU selection or repeat count")
    with tempfile.TemporaryDirectory() as tmp:
        shared = Path(tmp) / "shared.bin"
        prepare(args.export, shared)
        common = [ENGINE, "--packed", args.export / "p3b_packed_weights.bin",
                  "--expected-sha256", HASHES["p3b_packed_weights.bin"],
                  "--scales", args.export / "p3b_scales.json", "--shared", shared,
                  "--held", args.export / "p3b_eval_slice.bin"]
        host = launch(common, args.cpus, "--threads", 1, "--plan")
        report = dict(cpu=host["cpu_model"], suite=args.suite, hashes=HASHES,
                      avx512=host["has_avx512_vpopcntdq"], cpu_ids=args.cpus, plan_trial=host["timing"])
        if args.suite == "ram":
            report.update(check_memory(common, args.cpus))
        else:
            results = [sweep(common, args.cpus, n, args.repeats, args.tokens, available(host), quiet_only=True)
                       for n in args.cores]
            exact = len({(r["decode_sha256"], r["prefill_sha256"]) for r in results}) == 1
            report.update(sweeps=results, passed=exact and all(r["passed"] for r in results),
                          decode_tokens=args.tokens, prefill_tokens=512, repeats=args.repeats,
                          peak_rss_mib=max(r["peak_rss_mib"] for r in results),
                          max_cold_s=max(r["max_cold_s"] for r in results), bit_exact=exact)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not report["passed"]:
        raise SystemExit("Device gate failed")


if __name__ == "__main__":
    main()
