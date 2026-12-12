"""Pair S-W15 and the clean S-W10 checkout on the same CPU and P3b inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter


BASE = "41b4df0788460634acba4faeab896b0828fe1f76"
ROOT = Path(__file__).resolve().parents[2]
LIMIT = 512 * 1024**2


def read(path):
    return json.loads(path.read_text())


def worker(root, export, dest, threads, backend, phase):
    # Each arm runs its own training, inference, and observers in a fresh
    # interpreter. In particular, never import the candidate trainer in W10.
    sys.path.insert(0, str(root / "bench/cpu"))
    from benchmark_p3 import write_json
    import bench_device as b
    import torch

    for mod in (b, b.device, b.device.train, sys.modules["p3_engine"]):
        if not Path(mod.__file__).resolve().is_relative_to(root):
            raise RuntimeError(f"wrong checkout for {mod.__file__}")
    torch.set_num_threads(threads)
    scratch = dest / phase
    scratch.mkdir(parents=True, exist_ok=True)
    if phase == "prefix":
        b.prepare_packed(export, threads, scratch)
        return
    start = perf_counter()
    options = {"low_ram": True} if root == ROOT else {}
    records, states, peaks = {}, [], {"imports": b.peak_bytes()}
    control = phase == "bivote"
    simd = None if control else ("scalar" if phase == "scalar" else backend)
    for seed, offset in b.WINDOWS:
        torch.manual_seed(seed)
        snapshots, proof = b.replay(export, seed, offset, control, scratch, rescue=True,
                                    simd=simd, **options)
        records[str(seed)] = proof
        if phase == "validation":
            states.extend(snapshots)
        peaks[f"seed_{seed}"] = b.peak_bytes()
    result = dict(commit=b.git_rev(), seeds=records, high_water_bytes=peaks)
    if phase == "validation":
        result.update(score(b, export, dest, threads, backend, states, peaks, options))
    result.update(peak_rss_bytes=b.peak_bytes(), seconds=perf_counter()-start)
    write_json(dest / f"{phase}.json", result)


def score(b, export, dest, threads, backend, states, peaks, options):
    """Score every state on the holdout and 15 domains, plus all four rollouts."""
    import torch
    from checkpoint_inputs import sha256_file

    files, manifest, data, info = b.inputs(export)
    extra, sources = b.domains(files["heldout"], root=b.ROOT)
    readme = (b.ROOT / "README.md").read_bytes()
    model, u, _ = b.device.load(export, rescue=True, **options)
    base = {k: v.detach().clone() for k, v in b.device.overlay(u).items()}
    peaks["oracle_load"] = b.peak_bytes()
    scores = b.dense_curve(model, u, states, torch.cat([data, extra]), dest)
    peaks["dense_curve"] = b.peak_bytes()
    results = {}
    for i, (seed, offset) in enumerate(b.WINDOWS):
        rows = scores[[0, *range(1+8*i, 9+8*i)]]
        b.restore(u, base)
        before = b.local_bpb(model, readme, offset)
        b.restore(u, states[8*i+7])
        after = b.local_bpb(model, readme, offset)
        results[seed] = dict(local_gain=before-after, **b.drift_report(rows, list(sources)))
    peaks["local"] = b.peak_bytes()
    scratch = dest / "prefix"
    prefix = read(scratch / "w2-prefix.json")
    if (prefix["held_sha256"] != info["held_slice_sha256"] or
            prefix["packed_sha256"] != manifest["packed_sha256"] or
            prefix["backend"] != backend or prefix["threads"] != threads or
            prefix["sha256"] != sha256_file(scratch / "w2-prefix.f32")):
        raise ValueError("packed prefix mismatch")
    checks = {}
    for i, seed in enumerate([None, *results]):
        b.restore(u, base if seed is None else states[8*i-1])
        path = None if seed is None else dest / "validation" / f"{seed}-proof-False.npz"
        with b.packed(files, manifest, threads, backend=backend, last_block_path=path) as engine:
            reference = manifest["held_bpb_final"] if seed is None else None
            check = b.parity(engine, model, data, scratch, scores[8*i, 0], reference)
            prompt = data[:1, :256]
            logits = engine(prompt)
        with b.packed(files, manifest, threads, backend="scalar", last_block_path=path) as scalar:
            check["scalar_prompt_bit_equal"] = scalar(prompt).tobytes() == logits.tobytes()
        label = "base" if seed is None else str(seed)
        checks[label] = check
        peaks[f"parity_{label}"] = b.peak_bytes()
        print(label, check["w2_bpb"], check["passed"], flush=True)
    return dict(parity=checks, drift=b.domain_summary(results), curves=results, domains=sources,
                held_sha256=info["held_slice_sha256"])


def compare(dest, timing, config):
    """Bind the offline scores to the timed overlays and the full voting control."""
    from benchmark_p3 import write_json
    from checkpoint_inputs import sha256_file

    phases, validation, proofs = {}, {}, {}
    for arm in ("w10", "w15"):
        folder = dest / arm
        prefix = read(folder / "prefix/w2-prefix.json")
        if prefix["backend"] != config["backend"] or prefix["threads"] != config["threads"]:
            raise ValueError(f"{arm} prefix configuration mismatch")
        peaks = dict(training=timing["overall"]["peak_rss_bytes"][arm],
                     packed_prefix=prefix["peak_rss_bytes"])
        samples = {}
        for phase in ("bivote", "scalar", "validation"):
            result = read(folder / f"{phase}.json")
            if result["commit"] != config[arm]:
                raise ValueError(f"wrong commit for {arm} {phase}")
            peaks[phase] = result["peak_rss_bytes"]
            samples[phase] = result["high_water_bytes"]
            proofs[f"{arm}_{phase}"] = result.pop("seeds")
            if phase == "validation":
                validation[arm] = dict(**result, prefix=prefix)
        phases[arm] = dict(peaks=peaks, high_water_bytes=samples, peak_rss_bytes=max(peaks.values()))

    baseline, candidate = validation["w10"], validation["w15"]
    seeds = set(timing["seeds"])
    if (len(seeds) != 3 or any(len(r["pairs"]) != 5 for r in timing["seeds"].values())
            or any(set(records) != seeds for records in proofs.values())
            or any(set(v["parity"]) != seeds | {"base"} or len(v["domains"]) != 15
                   or set(v["curves"]) != seeds for v in validation.values())):
        raise ValueError("incomplete timing, replay or validation")
    if (any(baseline[k] != candidate[k] for k in ("domains", "held_sha256")) or
            baseline["prefix"]["sha256"] != candidate["prefix"]["sha256"]):
        raise ValueError("scoring inputs differ")
    reference = proofs["w10_validation"]
    exact = 0
    for seed, runs in timing["seeds"].items():
        ref = reference[seed]
        for arm, records in proofs.items():
            proof = records[seed]
            if len(proof["steps"]) != 8 or len(proof["losses"]) != 8:
                raise ValueError(f"incomplete replay for {seed} {arm}")
        for i, step in enumerate(ref["steps"]):
            exact += int(step["step"] == i+1 and not step["flips"] and all(
                records[seed]["steps"][i] == step and records[seed]["losses"][i] == ref["losses"][i]
                for records in proofs.values()))
        for arm in ("w10", "w15"):
            overlay = dest / arm / "validation" / f"{seed}-proof-False.npz"
            if (sha256_file(overlay) != ref["overlay_sha256"] or
                    any(pair[arm]["overlay_sha256"] != ref["overlay_sha256"] or
                        pair[arm]["losses"] != ref["losses"] for pair in runs["pairs"])):
                raise ValueError(f"timed and scored {arm} seed {seed} differ")

    rss = phases["w15"]["peak_rss_bytes"]
    memory = dict(config=config, method="Linux ru_maxrss KiB x 1024, maximum across processes",
                  limit_bytes=LIMIT, arms=phases, passed=rss <= LIMIT)
    drift = candidate["drift"]["across_45_comparisons"]
    parity = candidate["parity"]
    gates = dict(peak_rss=rss <= LIMIT, wall=timing["wall_passed"],
                 parity=all(c["passed"] and c["scalar_prompt_bit_equal"] for c in parity.values()),
                 domains=drift["above_limit"] == 0,
                 exact=exact == 24 and all(r == reference for r in proofs.values()))
    summary = dict(config=config, verdict="KEEP" if all(gates.values()) else "KILL", gates=gates,
                   peak_rss_bytes=rss, timing=timing["overall"], exact_steps=exact, drift=drift,
                   parity=parity, same_dense_curves=baseline["curves"] == candidate["curves"])
    write_json(dest / "peak-rss.json", memory)
    write_json(dest / "validation.json", dict(config=config, arms=validation))
    write_json(dest / "exactness.json", dict(config=config, exact_steps=exact,
               compared=list(proofs), reference=reference,
               mismatches={k: v for k, v in proofs.items() if v != reference}))
    write_json(dest / "verification.json", summary)
    print(summary["verdict"], gates, flush=True)
    return 0 if all(gates.values()) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("export", "baseline", "output"):
        parser.add_argument(name, type=lambda s: Path(s).resolve())
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--backend", default="avx512")
    parser.add_argument("--phase", choices=("all", "timing", "offline", "summary"), default="all")
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    roots = {"w10": args.baseline, "w15": ROOT}
    if args.worker:
        arm, phase = args.worker
        return worker(roots[arm], args.export, args.output / arm, args.threads, args.backend, phase)

    import os
    import bench_device as b
    from benchmark_p3 import hardware, write_json
    from checkpoint_inputs import P3B_HASHES, sha256_file
    from paired_timing import timing
    from p3_engine import resolve_backend

    commits = {}
    for arm, root in roots.items():
        git = ["git", "-C", str(root)]
        commits[arm] = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        if (subprocess.check_output([*git, "status", "--porcelain", "-uno"]) or
                sha256_file(root / "README.md") != b.README_SHA):
            raise ValueError(f"need clean {arm} and pinned README")
    if commits["w10"] != BASE or resolve_backend(args.backend) != args.backend:
        raise ValueError("wrong S-W10 commit or unavailable backend")
    try:
        import orjson
    except ImportError:
        orjson = None
    config = dict(**commits, hardware=hardware(), threads=args.threads, backend=args.backend,
                  python=sys.version.split()[0], torch=b.torch.__version__,
                  orjson=orjson.__version__ if orjson else None, readme_sha256=b.README_SHA,
                  p3b_hash_list_sha256=P3B_HASHES, environment={k: os.getenv(k) for k in
                  ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "HM_CPU_DISABLE")})
    dest = args.output
    if args.phase in ("all", "timing"):
        runs = timing(args.baseline, ROOT, args.export, dest / "timed", args.threads,
                      args.backend, b.WINDOWS)
        write_json(dest / "timings.json", dict(config=config, **runs))
    if args.phase in ("all", "offline"):
        for arm in roots:
            for phase in ("prefix", "validation", "scalar", "bivote"):
                subprocess.run([sys.executable, __file__, *sys.argv[1:], "--worker", arm, phase],
                               check=True)
    if args.phase in ("all", "summary"):
        runs = read(dest / "timings.json")
        if runs["config"] != config or set(runs["seeds"]) != {str(s) for s, _ in b.WINDOWS}:
            raise ValueError("wrong timing configuration")
        return compare(dest, runs, config)


if __name__ == "__main__":
    raise SystemExit(main())
