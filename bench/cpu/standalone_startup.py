"""Run the W11 startup, fixed-thread and RAM gates together on the P3b export."""
import argparse
import json
from pathlib import Path
import tempfile

from device_plan import ENGINE, check_memory, launch, sweep
from p3b_gate import HASHES, prepare, available
from portable import available_cpus

CORES = (1, 2, 4)


def run(export, cpus, repeats=5, tokens=256):
    """Time cold starts and compare every decision with independent fixed medians."""
    if (len(cpus) < max(CORES) or len(set(cpus)) != len(cpus)
            or not set(cpus) <= available_cpus()):
        raise ValueError("Need at least four distinct permitted CPUs")
    if repeats < 3 or not 1 <= tokens <= 512:
        raise ValueError("Use at least three trials and 1..512 decode tokens")
    starts = []
    with tempfile.TemporaryDirectory() as tmp:
        shared = Path(tmp) / "shared.bin"
        prepare(export, shared)
        common = [ENGINE, "--packed", export / "p3b_packed_weights.bin",
                  "--expected-sha256", HASHES["p3b_packed_weights.bin"],
                  "--scales", export / "p3b_scales.json", "--shared", shared,
                  "--held", export / "p3b_eval_slice.bin"]
        for n in CORES:
            info = launch(common, cpus[:n], "--plan")
            if (info["physical_cores"] != n or info["worker_limit"] != n
                    or info["autotune_cached"]):
                raise RuntimeError(f"Expected cold Engine B startup on {n} cores")
            start = {k: info[k] for k in (
                "worker_limit", "decode_backend", "threads_used", "prefill_backend",
                "prefill_threads", "autotune_seconds", "autotune_probes",
                "load_seconds_including_tune", "ram_cap_bytes", "reserved_bytes",
                "workspace_bytes", "workspace_alignment", "workspace_aligned",
                "decode_subset_sum", "peak_rss_mib")}
            starts.append({**start, **info["timing"]})
        vector = info["has_avx512_vpopcntdq"]
        ram = check_memory(common, cpus[:max(CORES)])
        sweeps = [sweep(common, cpus, n, repeats, tokens, available(info), quiet_only=True) for n in CORES]

    # Include the separate cold starts and the tuner's independent timed trials.
    cold = max(*(s["autotune_seconds"] for s in starts), *(r["max_cold_s"] for r in sweeps))
    load = max(s["load_seconds_including_tune"] for s in starts)
    peak = max(r["peak_rss_mib"] for r in [*starts, ram, *sweeps])
    exact = len({(r["decode_sha256"], r["prefill_sha256"]) for r in sweeps}) == 1
    scores = [score for r in sweeps for score in r["scores"].values()]
    complete = all(s["passed"] is not None for s in scores)
    throughput = all(s["passed"] for s in scores) if complete else None
    gates = dict(isa_exact=len(available(info)) > 1 and exact, autotune=cold <= 2 and load < 2,
                 throughput=throughput, ram=ram["passed"],
                 peak_rss=peak <= 600)
    return dict(cpu=info["cpu_model"], backends=available(info), hashes=HASHES, avx512=vector, starts=starts,
                decode_tokens=tokens, prefill_tokens=512, repeats=repeats, sweeps=sweeps,
                min_auto_ratio=min(s["ratio"] for s in scores) if complete else None,
                min_choice_ratio=min(min(s["choice_ratios"]) for s in scores) if complete else None,
                max_cold_s=cold, max_load_including_tune_s=load, ram=ram,
                peak_rss_mib=peak, bit_exact=exact, gates=gates, passed=all(gates.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpus", type=int, nargs="+", default=sorted(available_cpus()))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--tokens", type=int, default=256)
    args = parser.parse_args()
    report = run(args.export, args.cpus, args.repeats, args.tokens)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if report["gates"]["throughput"] is None:
        raise SystemExit("Insufficient quiet trials. See individual gate results.")
    if not report["passed"]:
        raise SystemExit("Standalone startup gate failed")


if __name__ == "__main__":
    main()
