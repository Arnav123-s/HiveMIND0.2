"""Require all fourteen W13b gates in one evidence directory, including the worst session."""
import argparse
import json
from pathlib import Path

from benchmark_p3 import write_json
from checkpoint_inputs import sha256_file
from p3b_gate import HASHES, REFERENCE, BACKENDS
from compare_suites import summarize as compare_suites
from persistence_streams import MANIFEST
from standalone_loop import assess


def summarize(root):
    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    start, p3b, loop = read("startup"), read("p3b"), assess(read("loop")["arms"])
    run, rows, parity = read("verification"), read("sessions"), read("parity")
    paths = p3b["paths"]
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
    peak = max(run["peak_rss_bytes"], loop["peak_rss_bytes"],
               int(max(r["peak_rss_mib"] for r in [start, *reports]) * 2**20))
    worst = max(rows, key=lambda r: r["wall_s"])
    drift = max(r["after"]["held_bpb"] - parity["base"]["held_bpb"] for r in rows)
    gain = rows[-1]["local_before_bpb"] - rows[-1]["local_after_bpb"]
    size = max(max(r["disk"]["bytes"], r["disk"]["allocated_bytes"]) for r in rows)
    errors = [abs(r["bpb"] - REFERENCE) for r in reports]
    final = rows[-1]["after"]["held_bpb"] - parity["base"]["held_bpb"]
    checks = run["gates"]
    cold = max(start["max_cold_s"], *(r["max_autotune_s"] for r in reports))
    reloads = parity["reloads"]
    restored = [r[key] for r in parity["rollbacks"] for key in ("swap", "restart")]
    exact = all(r["exact"] and r["absolute_bpb_gap"] == 0 for r in reloads + restored)
    gates = dict(
        startup=cold < 2 and start["max_load_including_tune_s"] < 2,
        throughput=start["gates"]["throughput"] and start["min_auto_ratio"] >= .95
                   and start["min_choice_ratio"] >= .95,
        p3b=checks["p3b"] and max(errors) <= .0005,
        isa=p3b["baseline_exact"] and p3b["bit_exact"] and p3b["forced_dispatch"]
            and all(paths[b]["backend"] == BACKENDS[b] for b in start["backends"])
            and all(p["shards"] == paths["scalar"]["shards"] for p in reports)
            and start["gates"]["isa_exact"] and loop["gates"]["isa_exact"],
        loop=all(v for k, v in loop["gates"].items() if k != "rss")
             and checks["step_four"] and checks["simd"],
        recovery=exact and checks["reload"] and checks["rollback"]
                 and run["reload_max_bpb_gap"] == run["rollback_max_bpb_gap"] == 0,
        cap=checks["cap"] and start["ram"]["passed"] and not start["ram"]["over_budget_admissions"]
            and all(r["workspace_aligned"] and r["workspace_alignment"] == 512 * 2**20
                    and r["reserved_bytes"] <= 512_116_535 for r in start["starts"]),
        rss=peak <= 600 * 2**20,
        drift=drift <= .015 and final <= .015,
        plasticity=gain >= .001,
        cycle=worst["wall_s"] <= 1.5,
        disk=size <= 1_000_000_000,
        new_tests=bool(tests["new_tests"]) and not tests["new_not_passed"] and all(tests["native"].values()),
        regressions=not any(tests[k] for k in ("new_failures", "new_lean_failures", "newly_skipped", "missing")))
    return dict(revision=run["revision"], verdict="KEEP" if all(gates.values()) else "KILL",
                gates=gates, max_p3b_error_bpb=max(errors), max_drift_bpb=drift, final_drift_bpb=final,
                session_100_gain_bpb=gain, peak_rss_bytes=peak, store_peak_bytes=size,
                slowest_session=worst["session"], max_wall_s=worst["wall_s"],
                min_auto_ratio=start["min_auto_ratio"], min_choice_ratio=start["min_choice_ratio"],
                max_autotune_s=cold,
                reload_max_bpb_gap=run["reload_max_bpb_gap"],
                rollback_max_bpb_gap=run["rollback_max_bpb_gap"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    report = summarize(directory)
    write_json(directory / "verdict.json", report)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["verdict"] == "KEEP" else 1)
