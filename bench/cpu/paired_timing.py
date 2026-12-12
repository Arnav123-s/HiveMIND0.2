"""S-W15 versus S-W10. Keep the launcher free of model and tensor allocations."""
import json
import math
from statistics import median
import subprocess
import sys
from time import perf_counter

from checkpoint_inputs import sha256_file


ARMS = ("w10", "w15")


def summarize(pairs):
    """Gate load through save. A ratio above one means a slower candidate."""
    fields = ("wall_s", "updates_s", "load_s", "save_s", "process_wall_s")
    med = {arm: {f: median(p[arm][f] for p in pairs) for f in fields} for arm in ARMS}
    peak = {arm: max(p[arm]["peak_rss_bytes"] for p in pairs) for arm in ARMS}
    ratio = med["w15"]["wall_s"] / med["w10"]["wall_s"]
    return dict(medians=med, peak_rss_bytes=peak, wall_ratio=ratio, wall_passed=ratio <= 1.10,
                median_pair_ratio=median(p["w15"]["wall_s"] / p["w10"]["wall_s"] for p in pairs))


def timing(baseline_root, candidate_root, export, scratch, threads, backend, windows):
    """Run five fresh pairs per window, alternating order across seed boundaries."""
    roots = {"w10": baseline_root.resolve(), "w15": candidate_root.resolve()}
    scratch.mkdir(parents=True, exist_ok=True)
    seeds, pooled = {}, []
    for seed, offset in windows:
        pairs, expected = [], None
        for i in range(5):
            pair = {}
            order = ARMS if len(pooled) % 2 == 0 else ARMS[::-1]
            for position, arm in enumerate(order, 1):
                root = roots[arm]
                path = scratch.resolve() / f"{seed}-{i}-{arm}.npz"
                cmd = [sys.executable, str(root / "training/experiments/ondevice.py"),
                       str(export.resolve()), str(roots["w10"] / "README.md"), str(path),
                       "--seed", str(seed), "--offset", str(offset), "--threads", str(threads),
                       "--rescue", "--simd", backend]
                start = perf_counter()
                output = subprocess.check_output(cmd, cwd=root)
                elapsed = perf_counter() - start
                row = json.loads(output)
                row.update(process_wall_s=elapsed, position=position, overlay_sha256=sha256_file(path))
                signature = (row["overlay_sha256"], row["losses"])
                if expected is None:
                    expected = signature
                if (signature != expected or row["steps"] != 8 or len(row["losses"]) != 8
                        or not all(map(math.isfinite, row["losses"])) or row["flips"]
                        or row["control"] or not row["rescue"] or row["backend"] != backend
                        or row["threads"] != threads or row["seed"] != seed or row["offset"] != offset
                        or not math.isfinite(row["wall_s"]) or row["wall_s"] <= 0
                        or row["peak_rss_bytes"] <= 0):
                    raise ValueError(f"seed {seed} pair {i+1} {arm}: invalid or mismatched update")
                pair[arm] = row
            pairs.append(pair)
            pooled.append(pair)
            print(f"seed {seed} pair {i+1} {pair['w10']['wall_s']:.3f}s / "
                  f"{pair['w15']['wall_s']:.3f}s", flush=True)
        seeds[str(seed)] = dict(offset=offset, pairs=pairs, **summarize(pairs))
    overall = summarize(pooled)
    return dict(seeds=seeds, overall=overall,
                wall_passed=overall["wall_passed"] and all(s["wall_passed"] for s in seeds.values()))
