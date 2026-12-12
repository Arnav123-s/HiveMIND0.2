"""Require all W13 gates in one evidence directory, including the worst session."""
import argparse
import json
import math
from pathlib import Path

from benchmark_p3 import write_json
from checkpoint_inputs import sha256_file
from p3b_gate import HASHES, REFERENCE
from persistence_streams import MANIFEST
from standalone_loop import assess


def summarize(root):
    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    start, p3b, loop = read("startup"), read("p3b"), assess(read("loop")["arms"])
    run, rows, parity = read("verification"), read("sessions"), read("parity")
    paths = p3b["paths"]
    reports = [paths[k] for k in ("scalar", "avx512", "auto")]
    if (not run["standalone"] or run["sessions"] != 100 or
            [r["session"] for r in rows] != list(range(1, 101)) or
            len(parity["reloads"]) != 101 or not parity["rollbacks"] or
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
    gates = dict(startup=start["passed"], engine_p3b=p3b["passed"] and max(errors) <= 0.0005,
                 isa=p3b["baseline_exact"] and p3b["bit_exact"] and start["bit_exact"]
                     and loop["gates"]["isa_exact"],
                 loop=loop["passed"], **run["gates"])
    # Unpaired W13 evidence cannot qualify a blueprint-v2 release. These
    # are additional required receipts from the independent release review.
    paired = run.get("paired_replay", {})
    cli = run.get("cold_cli_seconds", {})
    gates.update(paired_replay=all(paired.get(corpus, {}).get(budget) is True
                                    for corpus in ("prose", "code", "technical")
                                    for budget in ("100_sessions", "74752_targets")),
                 cold_cli=all(len(cli.get(action, [])) == 5 and
                              all(0 < t < 4 and math.isfinite(t) for t in cli[action])
                              for action in ("infer", "learn")),
                 trajectory=drift <= 0.015 and gain >= 0.001,
                 rss=peak < 2_000_000_000, disk=size <= 50_000_000,
                 cycle=all(0 < row["wall_s"] < 1.5 for row in rows))
    return dict(revision=run["revision"], verdict="KEEP" if all(gates.values()) else "KILL",
                gates=gates, max_p3b_error_bpb=max(errors), max_drift_bpb=drift,
                session_100_gain_bpb=gain, peak_rss_bytes=peak, store_peak_bytes=size,
                slowest_session=worst["session"], max_wall_s=worst["wall_s"],
                min_auto_ratio=start["min_auto_ratio"], min_choice_ratio=start["min_choice_ratio"],
                max_autotune_s=max(start["max_cold_s"], *(r["max_autotune_s"] for r in reports)),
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
