"""Pair S-W10 with a clean S-W8b worktree. All phases use the same P3b export.

Run 'export baseline_root output --threads 4' or select one phase at a time.
Only timing is on the clock. Replay and prefix may run in either order before
validation. Keep output/scratch for validation, then discard it.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import tempfile
from time import perf_counter

BASE = "a0e8d33e27abd3dc8cb83aa2d0dbadfad508563b"
ARMS = ("w8b", "w10")


def summarize(pairs):
    """Report both ratios of arm medians and medians of paired ratios."""
    fields = ("wall_s", "updates_s", "load_s", "save_s", "process_wall_s")
    med = {arm: {f: median(p[arm][f] for p in pairs) for f in fields} for arm in ARMS}
    peak = {arm: max(p[arm]["peak_rss_bytes"] for p in pairs) for arm in ARMS}
    speedup = med["w8b"]["wall_s"] / med["w10"]["wall_s"]
    return dict(medians=med, peak_rss_bytes=peak, speedup=speedup, wall_passed=speedup >= 2,
                under_5s_by_arm={arm: med[arm]["wall_s"] < 5 for arm in ARMS},
                update_speedup=med["w8b"]["updates_s"] / med["w10"]["updates_s"],
                median_pair_speedup=median(p["w8b"]["wall_s"] / p["w10"]["wall_s"]
                                           for p in pairs))


def timing(args, bench, config):
    results, all_pairs = {}, []
    for seed, offset in bench.WINDOWS:
        pairs, expected = [], None
        for i in range(5):
            pair = {}
            for arm in ARMS if len(all_pairs) % 2 == 0 else reversed(ARMS):
                root = args.baseline_root if arm == "w8b" else bench.ROOT
                path = args.scratch / f"{seed}-{i}-{arm}.npz"
                cmd = [sys.executable, str(root / "training/experiments/ondevice.py"),
                       str(args.export), str(args.baseline_root / "README.md"), str(path),
                       "--seed", str(seed), "--offset", str(offset), "--threads", str(args.threads),
                       "--rescue"]
                if arm == "w10":
                    cmd.extend(["--simd", config["backend"]])
                start = perf_counter()
                row = json.loads(subprocess.check_output(cmd, cwd=root))
                row["process_wall_s"] = perf_counter() - start
                row["overlay_sha256"] = bench.sha256_file(path)
                signature = (row["overlay_sha256"], row["losses"])
                expected = expected or signature
                if (signature != expected or row["steps"] != 8 or row["flips"] or
                        row["control"] or not row["rescue"]):
                    raise ValueError(f"seed {seed} pair {i+1}: update mismatch")
                if arm == "w10" and row["backend"] != config["backend"]:
                    raise ValueError("unexpected update backend")
                pair[arm] = row
            pairs.append(pair)
            all_pairs.append(pair)
            print(f"seed {seed} pair {i+1} {pair['w8b']['wall_s']:.3f}s / "
                  f"{pair['w10']['wall_s']:.3f}s", flush=True)
        results[str(seed)] = dict(offset=offset, pairs=pairs, **summarize(pairs))
        report = dict(config=config, seeds=results, overall=summarize(all_pairs))
        bench.write_json(args.output / "timings.json", report)


def replay_worker(args):
    # Import the original modules only in a fresh interpreter. Both arms
    # exercise their own adaptation code, frozen-weight checks and save path.
    baseline = args.worker in ("w8b", "bivote")
    root = args.baseline_root if baseline else Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "training/experiments"))
    import ondevice  # loads that revision's trainer and checkpoint reader
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import bench_device as bench  # common observer, including raw gradient digests
    import torch

    if bench.device is not ondevice or any(
            not Path(mod.__file__).resolve().is_relative_to(root)
            for mod in (ondevice, ondevice.train, sys.modules["p3_engine"])):
        raise RuntimeError("wrong update implementation loaded")

    torch.set_num_threads(args.threads)
    options = {} if baseline else dict(simd=args.worker)
    with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
        proofs = {}
        for seed, offset in bench.WINDOWS:
            torch.manual_seed(seed)
            _, proofs[seed] = bench.replay(args.export, seed, offset, args.worker == "bivote",
                                           Path(tmp), rescue=True, **options)
    print(json.dumps(dict(seeds=proofs, peak_rss_bytes=bench.peak_bytes()), allow_nan=False))


def replay(args, bench, config):
    # Directly verify the two pinned scale decoders too. A small difference
    # could otherwise disappear in a rounded installed weight.
    from p3_engine import load_p3b
    scales = []
    for simd in (False, True):
        layers, _, _ = load_p3b(args.export, simd=simd)
        scales.append(bench.digest(t for _, a, b in layers for t in (a, b)))
    if scales[0] != scales[1]:
        raise ValueError("SIMD scale decoding changed the FP32 values")
    reference, peaks = None, {}
    for arm in dict.fromkeys(("w8b", "bivote", "scalar", config["backend"])):
        cmd = [sys.executable, __file__, str(args.export), str(args.baseline_root), str(args.output),
               "--threads", str(args.threads), "--worker", arm]
        result = json.loads(subprocess.check_output(cmd))
        peaks[arm] = result["peak_rss_bytes"]
        reference = reference or result["seeds"]
        if reference != result["seeds"]:
            raise ValueError(f"{arm} differs from a0e8d33 in step digests, losses or overlay")
        print(f"{arm} 24 steps exact", flush=True)
    report = dict(config=config, matched_arms=list(peaks), peak_rss_bytes=peaks,
                  scales_sha256=scales[0], seeds=reference)
    bench.write_json(args.output / "replay.json", report)


def validation(args, bench, config):
    import torch

    started = perf_counter()
    timings = json.loads((args.output / "timings.json").read_text())
    proof = json.loads((args.output / "replay.json").read_text())
    prefix = json.loads((args.scratch / "w2-prefix.json").read_text())
    files, manifest, data, info = bench.inputs(args.export)
    info["file"] = files["heldout"].name
    if (timings["config"] != config or proof["config"] != config or
            set(timings["seeds"]) != {str(s) for s, _ in bench.WINDOWS} or
            prefix["held_sha256"] != info["held_slice_sha256"] or
            prefix["packed_sha256"] != manifest["packed_sha256"] or
            prefix["backend"] != config["backend"] or prefix["threads"] != args.threads or
            prefix["sha256"] != bench.sha256_file(args.scratch / "w2-prefix.f32")):
        raise ValueError("timings, replay or packed prefix do not match this configuration")
    # hm_cpu.cpp itself supplies one of the format probes. Always score the
    # same bytes as S-W8b, regardless of changes in the candidate checkout.
    extra, sources = bench.domains(files["heldout"], root=args.baseline_root)
    snapshots = []
    with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
        for seed, offset in bench.WINDOWS:
            torch.manual_seed(seed)
            states, digest = bench.replay(args.export, seed, offset, False, Path(tmp),
                                          rescue=True, simd=config["backend"])
            pair = timings["seeds"][str(seed)]["pairs"][0]["w10"]
            if (digest != proof["seeds"][str(seed)] or digest["losses"] != pair["losses"] or
                    digest["overlay_sha256"] != pair["overlay_sha256"] or
                    digest["overlay_sha256"] != bench.sha256_file(args.scratch / f"{seed}-0-w10.npz")):
                raise ValueError(f"seed {seed} timed and replayed updates differ")
            snapshots.extend(states)

    model, u, _ = bench.device.load(args.export, rescue=True)
    base = {k: v.detach().clone() for k, v in bench.device.overlay(u).items()}
    scores = bench.dense_curve(model, u, snapshots, torch.cat([data, extra]), args.scratch)
    results, checks = {}, {}
    readme = (args.baseline_root / "README.md").read_bytes()
    for i, (seed, offset) in enumerate(bench.WINDOWS):
        rows = scores[[0, *range(1+8*i, 9+8*i)]]
        bench.restore(u, base)
        before = bench.local_bpb(model, readme, offset)
        bench.restore(u, snapshots[8*i+7])
        after = bench.local_bpb(model, readme, offset)
        results[seed] = dict(seed=seed, offset=offset, local_before_bpb=before, local_after_bpb=after,
                             local_gain=before-after, **bench.drift_report(rows, list(sources)))
        results[seed]["gates"]["wall"] = timings["seeds"][str(seed)]["wall_passed"]
        bench.write_json(args.output / f"seed-{seed}.json", results[seed])
    domain = bench.domain_summary(results)
    bench.write_json(args.output / "domain-drift.json", domain)
    for i, seed in enumerate([None, *results]):
        bench.restore(u, base if seed is None else snapshots[8*i-1])
        path = None if seed is None else args.scratch / f"{seed}-0-w10.npz"
        with bench.packed(files, manifest, args.threads, last_block_path=path) as engine:
            reference = manifest["held_bpb_final"] if seed is None else None
            check = bench.parity(engine, model, data, args.scratch, scores[8*i, 0], reference)
            prompt = data[:1, :256]
            logits = engine(prompt)
        with bench.packed(files, manifest, args.threads, backend="scalar",
                          last_block_path=path) as scalar:
            check["scalar_prompt_bit_equal"] = scalar(prompt).tobytes() == logits.tobytes()
        checks["base" if seed is None else str(seed)] = check
        bench.write_json(args.output / "parity.json", checks)

    peaks = dict(**timings["overall"]["peak_rss_bytes"], replay=max(proof["peak_rss_bytes"].values()),
                 prefix=prefix["peak_rss_bytes"], validation=bench.peak_bytes())
    peak = max(peaks.values())
    memory = dict(method="Linux ru_maxrss (KiB) * 1024", phases=peaks, peak_rss_bytes=peak)
    bench.write_json(args.output / "peak-rss.json", memory)
    summary = domain["across_45_comparisons"]
    by_seed = {str(s): r["gates"]["wall"] for s, r in results.items()}
    gates = dict(wall=timings["overall"]["wall_passed"] and all(by_seed.values()),
                 parity=all(c["passed"] and c["scalar_prompt_bit_equal"] for c in checks.values()),
                 domain=summary["above_limit"] == 0,
                 cold=all(r["gates"]["cold"] and r["gates"]["domain_cold"] for r in results.values()),
                 rss=peak < bench.RSS_LIMIT)
    report = dict(config=config, verdict="KEEP" if all(gates.values()) else "KILL", gates=gates,
                  timing=timings["overall"], peak_rss_bytes=peak, matched_arms=proof["matched_arms"],
                  wall_passed_by_seed=by_seed, mean_local_gain=mean(r["local_gain"] for r in results.values()),
                  drift=summary, domains=sources, held_out=info, packed_prefix=prefix,
                  validation_s=perf_counter() - started + prefix["seconds"])
    bench.write_json(args.output / "verification.json", report)
    print(report["verdict"], gates)
    return 0 if all(gates.values()) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("export", "baseline_root", "output"):
        parser.add_argument(name, type=lambda s: Path(s).resolve())
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--phase", choices=("all", "timing", "replay", "prefix", "validation"),
                        default="all")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.scratch = args.output / "scratch"
    args.scratch.mkdir(parents=True, exist_ok=True)
    if args.worker:
        return replay_worker(args)

    import bench_device as bench
    from p3_engine import resolve_backend
    import torch

    git = ["git", "-C", str(args.baseline_root)]
    if (subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != BASE or
            subprocess.check_output([*git, "status", "--porcelain", "-uno"]) or
            any(bench.sha256_file(root / "README.md") != bench.README_SHA
                for root in (bench.ROOT, args.baseline_root))):
        raise ValueError("expected clean a0e8d33 baseline and pinned README")
    torch.set_num_threads(args.threads)
    try:
        import orjson
    except ImportError:
        orjson = None
    config = dict(baseline=BASE, candidate=bench.git_rev(), threads=args.threads, hardware=bench.hardware(),
                  backend=resolve_backend(), python=sys.version.split()[0],
                  orjson=orjson.__version__ if orjson is not None else None,
                  environment={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                               "OPENBLAS_NUM_THREADS", "OMP_PLACES", "OMP_PROC_BIND", "HM_CPU_DISABLE")},
                  torch=torch.__version__, readme_sha256=bench.README_SHA,
                  p3b_hash_list_sha256=bench.device.P3B_HASHES)
    print(f"{BASE} vs {config['candidate']} ({config['backend']})", flush=True)
    if args.phase in ("all", "timing"):
        timing(args, bench, config)
    if args.phase in ("all", "replay"):
        replay(args, bench, config)
    if args.phase in ("all", "prefix"):
        bench.prepare_packed(args.export, args.threads, args.scratch)
    if args.phase in ("all", "validation"):
        return validation(args, bench, config)


if __name__ == "__main__":
    raise SystemExit(main())
