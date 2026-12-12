"""S-W12. Fresh-process paired timing and separate, full-model offline audits."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import platform
from statistics import mean, median
import subprocess
import sys
from time import perf_counter

import torch

import bench_device as bench
from bench_simd_update import BASE
from benchmark_p3 import git_rev, hardware, write_json
import full48
import update_store as store

device = bench.device
ARMS = ("rx", "dense")
SW8B_GAIN = 0.01086
TOL = 0.0005


def config(args):
    files, manifest, held, info = bench.inputs(args.export)
    baseline = args.baseline
    rev = subprocess.check_output(["git", "-C", baseline, "rev-parse", "HEAD"], text=True).strip()
    paths = ["README.md", *(p for group in bench.FORMATS.values() for p in group)]
    if rev != BASE or subprocess.run(["git", "-C", baseline, "diff", "--quiet", "HEAD", "--", *paths]).returncode:
        raise ValueError("need original S-W8b probe bytes")
    readme = baseline / "README.md"
    if bench.sha256_file(readme) != bench.README_SHA:
        raise ValueError("README changed")
    domains, names = bench.domains(files["heldout"], baseline)
    record = dict(commit=git_rev(), torch=str(torch.__version__), python=platform.python_version(),
                  hardware=hardware(), threads=args.threads, base_sha256=store.P3B_HASHES,
                  packed_sha256=manifest["packed_sha256"], held=info, reference=manifest["held_bpb_final"],
                  readme_sha256=bench.README_SHA, probe_commit=BASE, domains=names)
    return record, readme, held, domains


@torch.inference_mode()
def score(model, tokens):
    losses = [bench.score(model(x), x) for x in tokens.split(1)]
    return sum(losses) / (len(losses)*511*math.log(2))


@torch.inference_mode()
def domain_scores(model, domains, names):
    return {k: score(model, data) for k, data in zip(names, domains.split(8), strict=True)}


@torch.inference_mode()
def p3b(args, cfg, readme, held, domains):
    started = perf_counter()
    files, manifest = bench.p3b_inputs(args.export)
    model, _, _ = device.load(args.export)
    dense = score(model, held)
    print("P3b dense", dense, flush=True)
    before = domain_scores(model, domains, cfg["domains"])
    local = {str(seed): bench.local_bpb(model, readme.read_bytes(), off) for seed, off in bench.WINDOWS}
    dense_end = perf_counter()
    print("P3b local", local, flush=True)
    with bench.packed(files, manifest, args.threads) as engine:
        prompt = held[:1, :256]
        z, ref = torch.from_numpy(engine(prompt)), model(prompt)
        generated = torch.from_numpy(engine.generate(prompt[:, :32], 256))
        decisions = model(torch.cat([prompt[:, :32], generated[:, :-1]], 1))[:, 31:].argmax(-1)
        packed = score(lambda x: torch.from_numpy(engine(x)), held)
        matches = int((z.argmax(-1) == ref.argmax(-1)).sum())
        rollout = int((generated == decisions).sum())
        error = float((ref - z).abs().max())
    reference = manifest["held_bpb_final"]
    gap = max(abs(dense-reference), abs(packed-reference), abs(packed-dense))
    result = dict(config=cfg, dense_bpb=dense, packed_bpb=packed, reference_bpb=reference,
                  max_gap_bpb=gap, backend=engine.actual_backend, domain_bpb=before, local_bpb=local,
                  argmax_matches=matches, rollout_matches=rollout, max_logit_error=error,
                  dense_and_probe_s=dense_end-started, packed_s=perf_counter()-dense_end,
                  seconds=perf_counter()-started, peak_rss_bytes=bench.peak_bytes(),
                  passed=gap <= TOL and matches == rollout == 256 and error <= 0.001)
    write_json(args.output / "p3b.json", result)
    print("P3b packed", packed, "max gap", gap, flush=True)


def summarize(pairs):
    keys = ("wall_s", "process_wall_s", "updates_s", "training_s", "voting_s", "io_s",
            "load_s", "save_s", "reload_s", "verify_s")
    result = {}
    for arm in ARMS:
        rows = [pair[arm] for pair in pairs]
        med = {k: median(r[k] for r in rows) for k in keys}
        med["totals"] = {k: median(r["totals"][k] for r in rows) for k in rows[0]["totals"]}
        result[arm] = dict(median=med, worst_s=max(r["wall_s"] for r in rows),
                           peak_rss_bytes=max(r["peak_rss_bytes"] for r in rows))
    result["speedup"] = result["dense"]["median"]["wall_s"] / result["rx"]["median"]["wall_s"]
    result["median_pair_ratio"] = median(p["dense"]["wall_s"]/p["rx"]["wall_s"] for p in pairs)
    return result


def timing(args, cfg, readme, held, domains):
    """Five fresh, alternating pairs per seed. No offline scoring in this loop."""
    pairs, expected = [], {}
    bench.write_json(args.output / "config.json", cfg)
    for seed, offset in bench.WINDOWS:
        for rep in range(5):
            pair = dict(seed=seed, offset=offset, repeat=rep+1)
            for arm in ARMS if len(pairs) % 2 == 0 else reversed(ARMS):
                path = args.scratch / f"{seed}-{rep}-{arm}.npz"
                cmd = [sys.executable, full48.__file__, args.export, readme, path,
                       "--offset", str(offset), "--seed", str(seed), "--threads", str(args.threads)]
                if arm == "dense":
                    cmd.append("--dense")
                start = perf_counter()
                row = json.loads(subprocess.check_output(cmd))
                row["process_wall_s"] = perf_counter() - start
                if (len(row["steps"]) != 8 or any(r["gradients"] != 48 for r in row["steps"])
                        or row["dense"] != (arm == "dense") or row["seed"] != seed
                        or row["checkpoint_sha256"] != bench.sha256_file(path)):
                    raise ValueError("incomplete training cycle")
                identity = row["state_sha256"], row["checkpoint_sha256"]
                if expected.setdefault((seed, arm), identity) != identity:
                    raise ValueError("repeat differs from the first final state")
                if rep:
                    path.unlink()  # Only discard the verified duplicate.
                pair[arm] = row
                print(f'{seed} pair {rep+1} {arm}: {row["wall_s"]:.3f}s, '
                      f'{row["flips"]} flips, {row["peak_rss_bytes"]/1e9:.3f} GB', flush=True)
            pairs.append(pair)
            bench.write_json(args.output / "timings.json", dict(
                pairs=pairs, overall=summarize(pairs),
                by_seed={str(s): summarize([r for r in pairs if r["seed"] == s])
                         for s, _ in bench.WINDOWS if s <= seed}))


def load_json(path):
    return json.loads(path.read_text())


def first_pair(args, seed):
    pairs = load_json(args.output / "timings.json")["pairs"]
    return next(pair for pair in pairs if pair["seed"] == seed)


class Replay:
    """Re-evaluate each RX decision using the same G, starting counters and draws."""

    def __init__(self):
        self.rows = []

    def wrap(self, update):
        from copy import copy
        original = update._cast_votes
        # One short-lived reference per projection. Discard the reference
        # counters before the next layer and never advance the live RNG twice.
        def checked(i, gv, eta):
            shadow = copy(update)
            shadow.bits = list(update.bits)
            shadow.evid = list(update.evid)
            old = update.bits[i].clone()
            shadow.bits[i] = old
            shadow.rng = update.rng.clone_state()
            g = update.layers[i].weight.grad
            ref = device.train.ns3(g)
            dense_count = int(device.train.BiVote._cast_votes(shadow, i, ref, eta))
            rx_count = int(original(i, gv, eta))
            if not torch.equal(shadow.rng.get_state(), update.rng.get_state()):
                raise ValueError("stochastic draw mismatch")
            diff = int(torch.count_nonzero(update.bits[i] != shadow.bits[i]))
            gap = int((update.evid[i].short() - shadow.evid[i]).abs().max())
            self.rows.append(dict(step=update.step_n, projection=i, bits=old.numel(),
                                  rx=rx_count, dense=dense_count, different=diff, max_gap=gap))
            return rx_count
        update._cast_votes = checked

    def summary(self):
        if [(r["step"], r["projection"]) for r in self.rows] != [
                (s, i) for s in range(1, 9) for i in range(48)]:
            raise ValueError("missing voter replay")
        totals = {k: sum(r[k] for r in self.rows) for k in ("bits", "rx", "dense", "different")}
        agreement = 1 - totals["different"]/totals["bits"]
        union = (totals["rx"] + totals["dense"] + totals["different"]) // 2
        gap = max(r["max_gap"] for r in self.rows)
        return dict(**totals, agreement=agreement, flipped_index_jaccard=(
            1 - totals["different"]/union if union else None), max_counter_gap=gap,
            passed=agreement >= 0.9999 and gap <= 1, steps=[
                dict(step=s, rx=sum(r["rx"] for r in self.rows if r["step"] == s),
                     dense=sum(r["dense"] for r in self.rows if r["step"] == s),
                     different=sum(r["different"] for r in self.rows if r["step"] == s),
                     max_gap=max(r["max_gap"] for r in self.rows if r["step"] == s))
                for s in range(1, 9)])


def fresh(args, seed, arm):
    torch.manual_seed(seed)
    return device.load_full(args.export, seed, dense=arm == "dense")[0]


def reload_timed(args, seed, arm, data):
    row = first_pair(args, seed)[arm]
    path = args.scratch / f"{seed}-0-{arm}.npz"
    u = store.restore(path, row["checkpoint_sha256"], fresh(args, seed, arm), data)
    if store.fingerprint(u) != row["state_sha256"]:
        raise ValueError("timed checkpoint fingerprint mismatch")
    return u


def restart(args, seed, arm, data, held, readme):
    started = perf_counter()
    row = first_pair(args, seed)[arm]
    u = fresh(args, seed, arm)
    initial = bench.digest(u.model.parameters())
    initial_state = store.fingerprint(u)
    replay = Replay() if arm == "rx" else None
    if replay:
        replay.wrap(u)
    full48.train_steps(u, data, stop=2)
    if u.flips or bench.digest(u.model.parameters()) != initial:
        raise ValueError("cold steps changed the model")
    full48.train_steps(u, data, stop=4)
    if replay:
        del u._cast_votes
    mid = store.fingerprint(u)
    path = args.scratch / f"{seed}-{arm}-mid.npz"
    sha = store.save(path, u, data)
    u = store.restore(path, sha, fresh(args, seed, arm), data)
    if store.fingerprint(u) != mid:
        raise ValueError("midpoint restart mismatch")
    if replay:
        replay.wrap(u)
    full48.train_steps(u, data)
    if replay:
        del u._cast_votes
    final = store.fingerprint(u)
    if final != row["state_sha256"]:
        raise ValueError("restart differs from uninterrupted training")
    restored = reload_timed(args, seed, arm, data)
    with torch.inference_mode():
        prompt = held[:1, :256]
        if not torch.equal(restored.model(prompt), u.model(prompt)):
            raise ValueError("reloaded logits differ")
    local = bench.local_bpb(u.model, readme, dict(bench.WINDOWS)[seed])
    report = dict(midpoint=mid, final=final, exact_restart=True, exact_logits=True,
                  initial_model_sha256=initial, initial_state=initial_state, model_sha256=bench.digest(u.model.parameters()),
                  cold_model_unchanged=True, local_before_reload=local, seconds=perf_counter()-started)
    if replay:
        report["replay"] = replay.summary()
        report["held_before_reload"] = score(u.model, held)
    report["seconds"] = perf_counter() - started
    return report


def audit(args, cfg, readme, held, domains):
    for seed, offset in bench.WINDOWS:
        data = full48.read_training(args.export, readme, offset)
        rows = {}
        for arm in ARMS:
            rows[arm] = restart(args, seed, arm, data, held, readme.read_bytes())
            print("restart", seed, arm, rows[arm]["exact_restart"], rows[arm]["seconds"], flush=True)
        rows["peak_rss_bytes"] = bench.peak_bytes()
        write_json(args.output / f"restart-{seed}.json", rows)


@torch.inference_mode()
def coverage(update, origin):
    layers = []
    for i, layer in enumerate(update.layers):
        a, b = update.alpha[i], update.beta[i]
        p0, a0, b0 = update.anchors[i]
        error = (b + update.density[i]*a - (b0+p0*a0)).abs().max().item()
        layers.append(dict(projection=i, block=i//4, changed_scales=int(torch.count_nonzero(a != a0)),
                           changed_bits=int(torch.count_nonzero(update.bits[i] != origin.bits[i])),
                           max_row_mean_error=error, changed=not torch.equal(
                               layer.weight, origin.layers[i].weight)))
    if len(layers) != 48 or any(not r["changed"] or not r["changed_scales"]
                               or r["max_row_mean_error"] > 1e-7 for r in layers):
        raise ValueError("projection coverage or anchor mismatch")
    return layers


def validate_seed(args, seed, offset, cfg, readme, held, domains, base, rollback_scores):
    started = perf_counter()
    restart_log = load_json(args.output / f"restart-{seed}.json")
    rx = restart_log["rx"]
    data = full48.read_training(args.export, readme, offset)
    update = reload_timed(args, seed, "rx", data)
    local = bench.local_bpb(update.model, readme.read_bytes(), offset)
    gain = base["local_bpb"][str(seed)] - local
    post = score(update.model, held)
    print(f"{seed} held {post:.9f}, gain {gain:.9f}", flush=True)
    after = domain_scores(update.model, domains, cfg["domains"])
    drift = {k: v-base["domain_bpb"][k] for k, v in after.items()}
    control = reload_timed(args, seed, "dense", data)
    same = restart_log["dense"]["model_sha256"] == rx["model_sha256"]
    control_bpb = post if same else score(control.model, held)
    del control
    original = full48.rollback(args.export, update)
    if store.fingerprint(original) != rx["initial_state"]:
        raise ValueError("rollback did not restore P3b and fresh optimizer")
    layers = coverage(update, original)
    rollback_local = bench.local_bpb(original.model, readme.read_bytes(), offset)
    # Every seed rolls back separately. Rescore the 130,816 targets once per
    # distinct restored model, and each different local probe unconditionally.
    key = bench.digest(original.model.parameters())
    if key not in rollback_scores:
        rollback_scores[key] = score(original.model, held)
    rollback_held = rollback_scores[key]
    reload_gap = max(abs(local-rx["local_before_reload"]), abs(post-rx["held_before_reload"]))
    rollback_gap = max(abs(rollback_local-base["local_bpb"][str(seed)]),
                       abs(rollback_held-base["dense_bpb"]))
    return dict(seed=seed, offset=offset, local_before=base["local_bpb"][str(seed)], local_after=local,
                local_gain=gain, domain_bpb=after, domain_drift=drift,
                domain_mean=mean(drift.values()), domain_max=max(drift.values()),
                worst_domain=max(drift, key=drift.get), held_bpb=post, held_drift=post-base["dense_bpb"],
                dense_control_bpb=control_bpb, identical_control_model=same,
                excess_vs_control=post-control_bpb, held_before_reload=rx["held_before_reload"],
                local_before_reload=rx["local_before_reload"], reload_gap=reload_gap,
                rollback_held=rollback_held, rollback_local=rollback_local, rollback_gap=rollback_gap,
                rollback_model_sha256=key, layers=layers, flips=update.flips,
                seconds=perf_counter()-started, peak_rss_bytes=bench.peak_bytes())


def validate(args, cfg, readme, held, domains):
    base = load_json(args.output / "p3b.json")
    for field in ("held", "base_sha256", "domains", "readme_sha256", "threads", "torch", "hardware"):
        if base["config"][field] != cfg[field]:
            raise ValueError(f"P3b changed: {field}")
    cache = {}
    for seed, offset in bench.WINDOWS:
        result = validate_seed(args, seed, offset, cfg, readme, held, domains, base, cache)
        write_json(args.output / f"seed-{seed}.json", result)
        print("scored", seed, result["domain_max"], result["seconds"], flush=True)


def verify(args, cfg, readme, held, domains):
    base = load_json(args.output / "p3b.json")
    timings = load_json(args.output / "timings.json")
    if [(p["seed"], p["offset"], p["repeat"]) for p in timings["pairs"]] != [
            (seed, offset, i) for seed, offset in bench.WINDOWS for i in range(1, 6)]:
        raise ValueError("incomplete timing evidence")
    rows = [load_json(args.output / f"seed-{s}.json") for s, _ in bench.WINDOWS]
    audits = [load_json(args.output / f"restart-{s}.json") for s, _ in bench.WINDOWS]
    overall = timings["overall"]
    samples = [p["rx"] for p in timings["pairs"]]
    typical = sorted(samples, key=lambda s: s["wall_s"])[len(samples)//2]
    peak = max(base["peak_rss_bytes"], *(overall[a]["peak_rss_bytes"] for a in ARMS),
               *(r["peak_rss_bytes"] for r in rows+audits))
    drifts = [dict(seed=r["seed"], domain=k, drift=v) for r in rows for k, v in r["domain_drift"].items()]
    if len(drifts) != 45 or any(r["domain_drift"].keys() != cfg["domains"].keys() for r in rows):
        raise ValueError("incomplete domain evidence")
    gains = [r["local_gain"] for r in rows]
    worst = max(drifts, key=lambda r: r["drift"])
    violations = [r for r in drifts if r["drift"] > bench.DOMAIN_LIMIT]
    reload_gap = max(r["reload_gap"] for r in rows)
    rollback_gap = max(r["rollback_gap"] for r in rows)
    gates = dict(cycle=overall["rx"]["worst_s"] < 300, rss=peak < 10_000_000_000,
                 p3b=base["passed"], reload_rollback=max(reload_gap, rollback_gap) <= TOL,
                 drift=not violations, adaptation=min(gains) >= 0.001)
    checks = dict(restart=all(a[k]["exact_restart"] and a[k]["exact_logits"]
                              for a in audits for k in ARMS),
                  replay=all(a["rx"]["replay"]["passed"] for a in audits),
                  held_control=max(r["excess_vs_control"] for r in rows) <= 0.005,
                  plan_wall=overall["rx"]["median"]["wall_s"] <= 120,
                  plan_rss=peak < 6_000_000_000, plan_speedup=overall["speedup"] >= 1.5)
    passed = all(gates.values())
    result = dict(verdict="KEEP" if passed else "KILL", gates=gates, plan_checks=checks,
                  timing=overall, median_cycle=typical, peak_rss_bytes=peak,
                  p3b_gap=base["max_gap_bpb"], max_reload_gap=reload_gap,
                  max_rollback_gap=rollback_gap, gains=gains, mean_gain=mean(gains),
                  sw8b_mean=SW8B_GAIN, difference=mean(gains)-SW8B_GAIN, ratio=mean(gains)/SW8B_GAIN,
                  mean_drift=mean(r["drift"] for r in drifts), worst=worst, violations=violations,
                  comparisons=len(drifts), offline_scoring_and_audit_s=(
                      base["seconds"] + sum(r["seconds"] for r in rows)
                      + sum(a[k]["seconds"] for a in audits for k in ARMS)))
    write_json(args.output / "domain-drift.json", dict(comparisons=drifts, violations=violations))
    write_json(args.output / "verification.json", result)
    print(result["verdict"], gates, checks)
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("export", "baseline", "output", "scratch"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    phases = [p3b, timing, audit, validate, verify]
    parser.add_argument("--phase", choices=[p.__name__ for p in phases])
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.output.mkdir(exist_ok=True, parents=True)
    args.scratch.mkdir(exist_ok=True, parents=True)
    inputs = config(args)
    for phase in phases:
        if args.phase is None or args.phase == phase.__name__:
            status = phase(args, *inputs)
            if status:
                return status


if __name__ == "__main__":
    raise SystemExit(main())
