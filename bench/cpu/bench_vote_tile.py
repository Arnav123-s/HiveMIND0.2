"""S-W18. Run the unmodified full48 cycle in each of two pinned worktrees."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

import torch

from audit_vote_tile import W12
from bench_full48 import bench, config, write_json

ARMS = ("w12", "w18")
CLOCKS = ("voting_s", "wall_s", "process_wall_s", "training_s", "updates_s",
          "load_s", "save_s", "reload_s", "verify_s", "io_s")


def summarize(pairs):
    result = {}
    for arm in ARMS:
        rows = [p[arm] for p in pairs]
        result[arm] = dict(median={k: median(r[k] for r in rows) for k in CLOCKS},
                           peak_rss_bytes=max(r["peak_rss_bytes"] for r in rows))
    old, new = (result[arm] for arm in ARMS)
    speedup = old["median"]["voting_s"] / new["median"]["voting_s"]
    cycle = new["median"]["wall_s"] / old["median"]["wall_s"]
    reduction = 1 - new["peak_rss_bytes"] / old["peak_rss_bytes"]
    return dict(**result, pairs=len(pairs), voting_speedup=speedup, cycle_ratio=cycle,
                peak_rss_reduction=reduction, median_paired_voting_speedup=median(
                    p["w12"]["voting_s"]/p["w18"]["voting_s"] for p in pairs),
                median_paired_cycle_ratio=median(
                    p["w18"]["wall_s"]/p["w12"]["wall_s"] for p in pairs),
                performance_pass=speedup >= 1.3 or reduction >= 0.30,
                cycle_pass=cycle <= 1.02)


def revision(root):
    git = ["git", "-C", root]
    subprocess.run([*git, "diff", "--quiet", "HEAD"], check=True)
    return subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()


def provenance(args, cfg):
    roots = dict(w12=args.baseline_w12.resolve(), w18=bench.ROOT)
    revisions = {arm: revision(root) for arm, root in roots.items()}
    if revisions["w12"] != W12 or revisions["w18"] == W12:
        raise ValueError("need c14316f control and a distinct candidate")
    cfg.update(revisions=revisions, native_sha256={arm: bench.sha256_file(
        root / "bench/cpu/libhm_cpu.so") for arm, root in roots.items()})
    return roots


def validate_pairs(pairs):
    """Reject partial runs and cross-arm or cross-repeat drift."""
    windows = [(seed, off, rep) for seed, off in bench.WINDOWS for rep in range(1, 6)]
    if [(p["seed"], p["offset"], p["repeat"]) for p in pairs] != windows:
        raise ValueError("expected all five pairs per seed")
    expected = {}
    for j, pair in enumerate(pairs):
        if tuple(pair["order"]) != (ARMS if j % 2 == 0 else ARMS[::-1]):
            raise ValueError("incorrect pair order")
        for arm in ARMS:
            row = pair[arm]
            key = (row["train_sha256"], row["state_sha256"], row["checkpoint_sha256"],
                   row["flips"], [(r["loss"], r["flips"], r["margin_scale"]) for r in row["steps"]])
            if (row["seed"] != pair["seed"] or row["offset"] != pair["offset"]
                    or len(row["steps"]) != 8 or expected.setdefault(pair["seed"], key) != key):
                raise ValueError("paired training states or trajectories differ")


def timing(args):
    torch.set_num_threads(args.threads)
    cfg, readme, _, _ = config(args)
    roots = provenance(args, cfg)
    write_json(args.output / "config.json", cfg)
    pairs, expected = [], {}
    for seed, offset in bench.WINDOWS:
        for rep in range(5):
            order = ARMS if len(pairs) % 2 == 0 else ARMS[::-1]
            pair = dict(seed=seed, offset=offset, repeat=rep+1, order=order)
            for arm in order:
                path = args.scratch / f"{seed}-{rep}-{arm}.npz"
                cmd = [sys.executable, "training/experiments/full48.py", args.export,
                       readme, path, "--offset", str(offset), "--seed", str(seed),
                       "--threads", str(args.threads), "--simd", "avx512"]
                start = perf_counter()
                row = json.loads(subprocess.check_output(cmd, cwd=roots[arm]))
                row["process_wall_s"] = perf_counter() - start
                if (row["dense"] or row["backend"] != "avx512" or row["threads"] != args.threads
                        or (row["seed"], row["offset"]) != (seed, offset)
                        or row["base_packed_sha256"] != cfg["packed_sha256"]
                        or [r["gradients"] for r in row["steps"]] != [48] * 8
                        or bench.sha256_file(path) != row["checkpoint_sha256"]):
                    raise ValueError("incomplete or mismatched cycle")
                identity = row["checkpoint_sha256"], row["state_sha256"]
                if expected.setdefault((seed, arm), identity) != identity:
                    raise ValueError("unrepeatable cycle")
                if rep:
                    path.unlink()  # verified duplicate of this arm's first snapshot
                pair[arm] = row
                print(seed, rep+1, arm, row["voting_s"], row["wall_s"], row["flips"], flush=True)
            keys = ("train_sha256", "state_sha256", "checkpoint_sha256", "flips")
            pair["equal"] = {k: pair["w12"][k] == pair["w18"][k] for k in keys}
            pairs.append(pair)
            result = dict(pairs=pairs, revisions=cfg["revisions"], overall=summarize(pairs),
                          by_seed={str(s): summarize([p for p in pairs if p["seed"] == s])
                                   for s, _ in bench.WINDOWS if s <= seed},
                          all_equal=all(all(p["equal"].values()) for p in pairs))
            write_json(args.output / "timings.json", result)
    print(result["overall"], flush=True)
    validate_pairs(pairs)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("export", "baseline", "output", "scratch"):
        parser.add_argument(name, type=lambda s: Path(s).resolve())
    parser.add_argument("--baseline-w12", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    options = parser.parse_args()
    options.scratch.mkdir(exist_ok=True, parents=True)
    raise SystemExit(timing(options))
