"""S-W17 paired CPU run. See S-W17.md for the two clean worktrees and native builds."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

import torch

W12 = "c14316f12a42271bcc71d9557eb341ff7dcc33e7"
TIP = Path(__file__).resolve().parents[2]
ARMS = ("w12", "w17")


def summary(pairs):
    result = {}
    for arm in ARMS:
        runs = [p[arm] for p in pairs]
        med = {k: median(r[k] for r in runs) for k in runs[0] if k.endswith("_s")}
        med["totals"] = {k: median(r["totals"][k] for r in runs) for k in runs[0]["totals"]}
        result[arm] = dict(median=med, worst_s=max(r["wall_s"] for r in runs),
                           peak_rss_bytes=max(r["peak_rss_bytes"] for r in runs))
    result["speedup"] = result["w12"]["median"]["wall_s"] / result["w17"]["median"]["wall_s"]
    result["median_pair_ratio"] = median(p["w12"]["wall_s"]/p["w17"]["wall_s"] for p in pairs)
    return result


def identity(row):
    return (row["state_sha256"], row["checkpoint_sha256"], row["train_sha256"],
            row["backend"], row["flips"], row["checkpoint_bytes"],
            [{k: v for k, v in step.items() if not k.endswith("_s")} for step in row["steps"]])


def timing(args, cfg, readme):
    pairs = []
    w12.write_json(args.output / "config.json", cfg)
    for seed, offset in bench.WINDOWS:
        expected = None
        for rep in range(5):
            order = ARMS if len(pairs) % 2 == 0 else ARMS[::-1]
            pair = dict(seed=seed, offset=offset, repeat=rep+1, order=order)
            for arm in order:
                root = args.control if arm == "w12" else TIP
                path = args.scratch / f"{seed}-{rep}-{arm}.npz"
                cmd = [sys.executable, root / "training/experiments/full48.py", args.export, readme,
                       path, "--offset", str(offset), "--seed", str(seed), "--threads", str(args.threads)]
                start = perf_counter()
                row = json.loads(subprocess.check_output(cmd, cwd=root))
                row["process_wall_s"] = perf_counter() - start
                if (len(row["steps"]) != 8 or any(r["gradients"] != 48 for r in row["steps"])
                        or row["dense"] or row["seed"] != seed or row["offset"] != offset
                        or row["threads"] != args.threads or row["base_packed_sha256"] != cfg["packed_sha256"]
                        or row["checkpoint_sha256"] != bench.sha256_file(path)):
                    raise ValueError("incomplete or invalid cycle")
                expected = expected or identity(row)
                if identity(row) != expected:
                    raise ValueError(f"seed {seed}, pair {rep+1}, {arm} differs from the first run")
                pair[arm] = row
                if rep:
                    path.unlink()  # verified duplicate only
                print(seed, rep+1, arm, row["wall_s"], row["peak_rss_bytes"], flush=True)
            pairs.append(pair)
            w12.write_json(args.output / "timings.json", dict(
                pairs=pairs, overall=summary(pairs), by_seed={
                    str(s): summary([p for p in pairs if p["seed"] == s])
                    for s, _ in bench.WINDOWS if s <= seed}))


def trace(args, seed, readme, held):
    """Independent restart. Hash intermediates outside the timed processes."""
    arm = args.worker
    data = w12.full48.read_training(args.export, readme, dict(bench.WINDOWS)[seed])
    update = w12.fresh(args, seed, arm)
    initial = w12.store.fingerprint(update)
    rows = []
    for step in range(1, 9):
        votes = hashlib.sha256()
        original = update._orthogonalize

        def observe(i, gradient):
            result = original(i, gradient)
            votes.update(result.contiguous().numpy())
            return result

        update._orthogonalize = observe
        w12.full48.train_steps(update, data, stop=step)
        del update._orthogonalize, original
        state = w12.store.fingerprint(update)
        rows.append(dict(state=state, votes=votes.hexdigest(),
                         gradients=bench.digest(q.weight.grad for q in update.layers)))
        if step == 4:
            path = args.scratch / f"{seed}-{arm}-mid.npz"
            digest = w12.store.save(path, update, data)
            del update
            update = w12.store.restore(path, digest, w12.fresh(args, seed, arm), data)
            if w12.store.fingerprint(update) != state:
                raise ValueError("step-four restore mismatch")
    pair = w12.first_pair(args, seed)
    if state != pair[arm]["state_sha256"]:
        raise ValueError("restart differs from uninterrupted timing")
    with torch.inference_mode():
        logits = bench.digest([update.model(held[:1, :256])])
    orders = [dict(a=list(key[0]), b=list(key[1]), strides=key[2:4], threads=key[4],
                   ends=ends.tolist()) for key, ends in getattr(update.kernels, "orders", {}).items()]
    report = dict(initial=initial, steps=rows, midpoint_checkpoint=digest, logits=logits,
                  exact_restart=True, orders=orders, commit=w12.git_rev())
    if arm == "w17":
        report["held"] = w12.score(update.model, held)
        report["local"] = bench.local_bpb(update.model, readme.read_bytes(), dict(bench.WINDOWS)[seed])
    report["peak_rss_bytes"] = bench.peak_bytes()
    return report


def audit(args, cfg):
    for seed, _ in bench.WINDOWS:
        reports = {}
        for arm in ARMS:
            cmd = [sys.executable, __file__, args.export, args.baseline, args.control, args.output,
                   args.scratch, "--threads", str(args.threads), "--worker", arm, "--seed", str(seed)]
            reports[arm] = json.loads(subprocess.check_output(cmd))
            print("restart", seed, arm, reports[arm]["steps"][-1]["state"], flush=True)
        for key in ("initial", "steps", "midpoint_checkpoint", "logits"):
            if reports["w12"][key] != reports["w17"][key]:
                raise ValueError(f"{seed} cross-revision mismatch in {key}")
        if reports["w12"]["commit"] != W12 or reports["w17"]["commit"] != cfg["commit"]:
            raise ValueError("wrong revision in restart")
        w12.write_json(args.output / f"restart-{seed}.json", reports)


def validate(args, cfg, readme, held, domains):
    base = w12.load_json(args.output / "p3b.json")
    for k in ("held", "base_sha256", "packed_sha256", "domains", "readme_sha256",
              "reference", "threads", "torch", "hardware"):
        if base["config"][k] != cfg[k]:
            raise ValueError(f"P3b setup differs in {k}")
    rollbacks = {}
    for seed, offset in bench.WINDOWS:
        audit = w12.load_json(args.output / f"restart-{seed}.json")["w17"]
        data = w12.full48.read_training(args.export, readme, offset)
        update = w12.reload_timed(args, seed, "w17", data)
        with torch.inference_mode():
            if bench.digest([update.model(held[:1, :256])]) != audit["logits"]:
                raise ValueError("reload logits differ")
        post = w12.score(update.model, held)
        local = bench.local_bpb(update.model, readme.read_bytes(), offset)
        after = w12.domain_scores(update.model, domains, cfg["domains"])
        drift = {k: v-base["domain_bpb"][k] for k, v in after.items()}
        old = w12.full48.rollback(args.export, update)
        if w12.store.fingerprint(old) != audit["initial"]:
            raise ValueError("rollback state differs")
        layers = w12.coverage(update, old)
        rollback_local = bench.local_bpb(old.model, readme.read_bytes(), offset)
        key = bench.digest(old.model.parameters())
        if key not in rollbacks:
            rollbacks[key] = w12.score(old.model, held)
        before = base["local_bpb"][str(seed)]
        result = dict(seed=seed, offset=offset, local_before=before, local_after=local,
                      local_gain=before-local, held_bpb=post, held_before_reload=audit["held"],
                      local_before_reload=audit["local"], domain_bpb=after, domain_drift=drift,
                      reload_gap=max(abs(post-audit["held"]), abs(local-audit["local"])),
                      rollback_held=rollbacks[key], rollback_local=rollback_local,
                      rollback_gap=max(abs(rollbacks[key]-base["dense_bpb"]), abs(rollback_local-before)),
                      rollback_model_sha256=key, layers=layers, flips=update.flips,
                      peak_rss_bytes=bench.peak_bytes())
        w12.write_json(args.output / f"seed-{seed}.json", result)
        print("scored", seed, post, max(drift.values()), flush=True)
        del old, update


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("export", "baseline", "control", "output", "scratch"):
        parser.add_argument(name, type=lambda s: Path(s).resolve())
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--phase", choices=("p3b", "timing", "audit", "validate"))
    parser.add_argument("--worker", choices=ARMS, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if os.environ.get("HM_FULL48_FAST") == "0":
        raise ValueError("S-W17 disabled")
    root = args.control if args.worker == "w12" else TIP
    sys.path.insert(0, str(root / "bench/cpu"))
    global w12, bench
    import bench_full48 as w12
    bench = w12.bench
    if not all(Path(mod.__file__).resolve().is_relative_to(root)
               for mod in (w12, w12.full48, w12.store, bench.device, bench.device.train)):
        raise ValueError("mixed implementation roots")
    torch.set_num_threads(args.threads)
    args.output.mkdir(exist_ok=True, parents=True)
    args.scratch.mkdir(exist_ok=True, parents=True)
    cfg, readme, held, domains = w12.config(args)
    if args.worker:
        print(json.dumps(trace(args, args.seed, readme, held), allow_nan=False))
        return
    for repo, sha in ((args.control, W12), (TIP, cfg["commit"])):
        if subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip() != sha:
            raise ValueError("wrong control revision")
        subprocess.run(["git", "-C", repo, "diff", "--exit-code", "HEAD", "--", "bench/cpu",
                        "training/experiments"], check=True)
    cfg.update(control=W12, numpy=bench.np.__version__, torch_build=torch.__config__.show())
    if args.phase in (None, "p3b"):
        w12.p3b(args, cfg, readme, held, domains)
    if args.phase in (None, "timing"):
        timing(args, cfg, readme)
    if args.phase in (None, "audit", "validate"):
        if cfg != w12.load_json(args.output / "config.json"):
            raise ValueError("timing configuration changed")
    if args.phase in (None, "audit"):
        audit(args, cfg)
    if args.phase in (None, "validate"):
        validate(args, cfg, readme, held, domains)


if __name__ == "__main__":
    main()
