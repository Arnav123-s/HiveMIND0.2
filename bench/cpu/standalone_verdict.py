"""Recompute the fourteen standalone gates and strict blueprint checks from raw receipts."""
import argparse
import json
import math
from pathlib import Path

from benchmark_p3 import write_json
from checkpoint_inputs import sha256_file
from p3b_gate import HASHES, REFERENCE, BACKENDS
from compare_suites import summarize as compare_suites
from persistence_streams import MANIFEST
from standalone_loop import assess
from cpu_steal import quiet
from device_plan import check_timing, score_sweep


def cycle_result(rows):
    """Preserve noisy rows for audit, but only grade cycles with measured quiet ticks."""
    for row in rows:
        check_timing(row)
        if not math.isfinite(row["wall_s"]) or row["wall_s"] <= 0:
            raise ValueError("invalid learning cycle")
    eligible = [r for r in rows if quiet(r)]
    worst = max(eligible, key=lambda r: r["wall_s"], default=None)
    return dict(quiet_sessions=len(eligible), noisy_sessions=sum(r["host_noisy"] is True for r in rows),
                slowest_quiet_session=worst["session"] if worst else None,
                max_quiet_wall_s=worst["wall_s"] if worst else None,
                worst_quiet_steal_pct=worst["steal_pct"] if worst else None,
                passed=worst["wall_s"] <= 1.5 if worst else None)


def throughput_result(start):
    scores = []
    for sweep in start["sweeps"]:
        scored = score_sweep(sweep["runs"], sweep["cores"], start["backends"], start["repeats"])
        if any(sweep[key] != value for key, value in scored.items()):
            raise ValueError("sweep disagrees with timing trials")
        scores.extend(scored["scores"].values())
    if any(s["passed"] is None for s in scores):
        return None
    if (start["min_auto_ratio"] != min(s["ratio"] for s in scores) or
            start["min_choice_ratio"] != min(min(s["choice_ratios"]) for s in scores)):
        raise ValueError("throughput disagrees with sweep scores")
    return all(s["passed"] for s in scores)


def default_gates(root):
    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    start, p3b, loop = read("startup"), read("p3b"), assess(read("loop")["arms"])
    run, rows, parity = read("verification"), read("sessions"), read("parity")
    paths = p3b["paths"]
    for row in rows:
        if not all(math.isfinite(value) for value in (
                row["after"]["held_bpb"], row["local_before_bpb"], row["local_after_bpb"])):
            raise ValueError("invalid session score")
    if any(not math.isfinite(p["bpb"]) for p in paths.values()):
        raise ValueError("invalid P3b score")
    tests = compare_suites(root)
    if (read("tests") != tests or tests["revision"] != run["revision"] or
            set(paths) != set(start["backends"]) | {"auto"} or "scalar" not in paths):
        raise ValueError("wrong test revision or missing inference backends")
    reports = list(paths.values())
    if (not run["standalone"] or run["sessions"] != 100 or
            [r["session"] for r in rows] != list(range(1, 101)) or
            len(parity["reloads"]) != 101 or
            not {0, 1, 12, 50} <= {r["session"] for r in parity["rollbacks"]} or
            len(start["ram"]["cases"]) != 15 or len(start["starts"]) != 3 or
            start["repeats"] < 5 or start["decode_tokens"] != 256 or start["prefill_tokens"] != 512 or
            sha256_file(root / "streams.json") != MANIFEST or
            read("streams") != [r["source"] for r in rows] or
            any(p["targets"] != 130816 or len(p["shards"]) != 32 for p in reports) or
            start["hashes"] != HASHES or p3b["hashes"] != HASHES or
            [r["cores"] for r in start["sweeps"]] != [1, 2, 4]):
        raise ValueError("incomplete or mismatched evidence")
    for report in reports:
        if len(report["trials"]) != 32:
            raise ValueError("missing shard timing")
        for trial in report["trials"]:
            check_timing(trial)
    for trial in start["starts"] + start["ram"]["cases"]:
        check_timing(trial)
    peak = max(run["peak_rss_bytes"], loop["peak_rss_bytes"],
               int(max(r["peak_rss_mib"] for r in [start, *reports]) * 2**20))
    worst = max(rows, key=lambda r: r["wall_s"])
    cycles = cycle_result(rows)
    drift = max(r["after"]["held_bpb"] - parity["base"]["held_bpb"] for r in rows)
    gain = rows[-1]["local_before_bpb"] - rows[-1]["local_after_bpb"]
    if any(r["disk"]["allocated_bytes"] is None for r in rows):
        raise ValueError("standalone release evidence requires filesystem allocation counts")
    size = max(max(r["disk"]["bytes"], r["disk"]["allocated_bytes"]) for r in rows)
    errors = [abs(r["bpb"] - REFERENCE) for r in reports]
    final = rows[-1]["after"]["held_bpb"] - parity["base"]["held_bpb"]
    checks = run["gates"]
    cold = max(start["max_cold_s"], *(r["max_autotune_s"] for r in reports))
    reloads = parity["reloads"]
    restored = [r[key] for r in parity["rollbacks"] for key in ("swap", "restart")]
    exact = all(r["exact"] and r["absolute_bpb_gap"] == 0 for r in reloads + restored)
    gates = dict(
        startup=cold <= 2 and start["max_load_including_tune_s"] < 2,
        throughput=throughput_result(start),
        p3b=checks["p3b"] and max(errors) <= .0005,
        isa=p3b["baseline_exact"] and p3b["bit_exact"] and p3b["forced_dispatch"]
            and all(paths[b]["backend"] == BACKENDS[b] for b in start["backends"])
            and all(p["shards"] == paths["scalar"]["shards"] for p in reports)
            and start["gates"]["isa_exact"] and loop["gates"]["isa_exact"],
        loop=all(v for k, v in loop["gates"].items() if k != "rss")
             and checks["step_four"] and checks["simd"] and tests["uint64_exact"],
        recovery=exact and all(
            r["restored"]["publication"] == r["reopened"]["publication"]
            and r["restored"]["publication"]["restored_from"] == r["restored"]["key"]
            and r["restored"]["publication"]["head"] not in (
                r["restored"]["key"], r["restored"]["publication"]["parent"])
            for r in parity["rollbacks"]) and checks["reload"] and checks["rollback"]
                 and run["reload_max_bpb_gap"] == run["rollback_max_bpb_gap"] == 0,
        cap=checks["cap"] and start["ram"]["passed"] and not start["ram"]["over_budget_admissions"]
            and all(r["workspace_aligned"] and r["workspace_alignment"] == 512 * 2**20
                    and r["reserved_bytes"] <= 512_116_535 for r in start["starts"]),
        rss=peak <= 600 * 2**20,
        drift=drift <= .015 and final <= .015,
        plasticity=gain >= .001,
        cycle=cycles["passed"],
        disk=size <= 50_000_000,
        new_tests=bool(tests["new_tests"]) and not tests["new_not_passed"] and all(tests["native"].values()),
        regressions=not any(tests[k] for k in ("new_failures", "new_lean_failures", "newly_skipped", "missing")))
    verdict = "KILL" if False in gates.values() else "KEEP" if all(gates.values()) else "INCONCLUSIVE"
    return dict(revision=run["revision"], verdict=verdict, timing=cycles,
                gates=gates, max_p3b_error_bpb=max(errors), max_drift_bpb=drift, final_drift_bpb=final,
                session_100_gain_bpb=gain, peak_rss_bytes=peak, store_peak_bytes=size,
                slowest_session=worst["session"], max_wall_s=worst["wall_s"],
                min_auto_ratio=start["min_auto_ratio"], min_choice_ratio=start["min_choice_ratio"],
                max_autotune_s=cold,
                reload_max_bpb_gap=run["reload_max_bpb_gap"],
                rollback_max_bpb_gap=run["rollback_max_bpb_gap"])


def summarize(root):
    """Blueprint-v2 also requires paired replay, full cold CLI and all-cycle evidence."""
    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    run, rows, parity = read("verification"), read("sessions"), read("parity")
    paired, cli = run.get("paired_replay", {}), run.get("cold_cli_seconds", {})
    baseline = parity["base"]["held_bpb"]
    gates = dict(
        paired_replay=all(paired.get(corpus, {}).get(budget) is True
                          for corpus in ("prose", "code", "technical")
                          for budget in ("100_sessions", "74752_targets")),
        cold_cli=all(len(cli.get(action, [])) == 5 and
                     all(0 < t < 4 and math.isfinite(t) for t in cli[action])
                     for action in ("infer", "learn")),
        trajectory=len(rows) == 100 and all(
            math.isfinite(row["after"]["held_bpb"]) and row["after"]["held_bpb"] - baseline <= .015
            for row in rows) and rows[-1]["local_before_bpb"] - rows[-1]["local_after_bpb"] >= .001,
        disk=len(rows) == 100 and all(
            type(row["disk"].get(k)) is int and 0 <= row["disk"][k] <= 50_000_000
            for row in rows for k in ("bytes", "allocated_bytes")),
        cycle=len(rows) == 100 and all(0 < r["wall_s"] < 1.5 for r in rows))
    try:
        default = default_gates(root)
        gates["default"] = default["verdict"] == "KEEP"
    except (OSError, KeyError, ValueError, TypeError, IndexError) as exc:
        gates["default"] = False
        default = {"error": str(exc)}
    return dict(revision=run["revision"], verdict="KEEP" if all(gates.values()) else "KILL",
                gates=gates, default=default)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--default", action="store_true", help="report only the 14 S-W13 laptop gates")
    args = parser.parse_args()
    report = default_gates(args.directory) if args.default else summarize(args.directory)
    write_json(args.directory / ("verdict.json" if args.default else "blueprint.json"), report)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["verdict"] == "KEEP" else 1)
