"""S-W18 offline checks on the S-W12 export, windows and 45 drift probes."""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

import bench_full48 as w12
from bench_full48 import bench, full48, load_json, store, write_json


def restart(args, seed, data, replay):
    """Check every vote on the way through a real step-four save and restart."""
    update = w12.fresh(args, seed, "w18")
    initial = store.fingerprint(update)
    replay.wrap(update)
    full48.train_steps(update, data, stop=4)
    del update._cast_votes
    mid = store.fingerprint(update)
    with TemporaryDirectory(dir=args.scratch) as folder:
        path = Path(folder) / "step4.npz"
        sha = store.save(path, update, data)
        update = store.restore(path, sha, w12.fresh(args, seed, "w18"), data)
    if store.fingerprint(update) != mid:
        raise ValueError("step-four restart mismatch")
    replay.wrap(update)
    full48.train_steps(update, data)
    del update._cast_votes
    final = store.fingerprint(update)
    if final != w12.first_pair(args, seed)["w18"]["state_sha256"]:
        raise ValueError("restart differs from uninterrupted training")
    return update, dict(initial=initial, midpoint=mid, final=final, exact_restart=True)


def audit_seed(args, cfg, readme, held, domains, base, seed, offset, rolled_back):
    from audit_vote_tile import Replay

    started = perf_counter()
    data = full48.read_training(args.export, readme, offset)
    raw = readme.read_bytes()
    replay = Replay(args.baseline_w12)
    update, hashes = restart(args, seed, data, replay)
    summary = replay.summary()
    if summary["candidate_flips"] != update.flips:
        raise ValueError("replayed and cumulative flip counts differ")
    print("restart", seed, "flips", update.flips, "parity", summary["passed"], flush=True)
    before = w12.score(update.model, held)
    local_before = bench.local_bpb(update.model, raw, offset)
    restored = w12.reload_timed(args, seed, "w18", data)
    with torch.inference_mode():
        prompt = held[:1, :256]
        if not torch.equal(update.model(prompt), restored.model(prompt)):
            raise ValueError("reloaded logits differ")
    del update
    post = w12.score(restored.model, held)
    local = bench.local_bpb(restored.model, raw, offset)
    after = w12.domain_scores(restored.model, domains, cfg["domains"])
    drift = {k: v - base["domain_bpb"][k] for k, v in after.items()}
    # The state fingerprint covers installed weights, counters, RNG and Adam.
    # Share a held score across arms only after verifying the timed control.
    control = w12.reload_timed(args, seed, "w12", data)
    same = store.fingerprint(control) == hashes["final"]
    control_bpb = post if same else w12.score(control.model, held)
    del control
    original = full48.rollback(args.export, restored)
    if store.fingerprint(original) != hashes["initial"]:
        raise ValueError("rollback differs from fresh P3b")
    layers = w12.coverage(restored, original)
    key = bench.digest(original.model.parameters())
    # Independently score rollback once per distinct parameter set, as in W12.
    if key not in rolled_back:
        rolled_back[key] = w12.score(original.model, held)
    rollback_local = bench.local_bpb(original.model, raw, offset)
    initial_local = base["local_bpb"][str(seed)]
    result = dict(
        seed=seed, offset=offset, restart=hashes, exact_logits=True, flips=restored.flips,
        projections_changed=sum(r["changed"] for r in layers),
        held_before_reload=before, held_bpb=post, w12_held_bpb=control_bpb,
        same_state_as_w12=same, local_before_reload=local_before, local_bpb=local,
        local_gain=initial_local-local, domain_bpb=after, domain_drift=drift,
        rollback_model_sha256=key, rollback_held=rolled_back[key], rollback_local=rollback_local,
        reload_gap=max(abs(before-post), abs(local_before-local)),
        rollback_gap=max(abs(rolled_back[key]-base["dense_bpb"]), abs(rollback_local-initial_local)),
        seconds=perf_counter()-started, peak_rss_bytes=bench.peak_bytes())
    return result, summary


def audit(args, cfg, readme, held, domains):
    from audit_vote_tile import aggregate
    from bench_vote_tile import provenance, validate_pairs

    provenance(args, cfg)
    timed = load_json(args.output / "timings.json")
    if (cfg != load_json(args.output / "config.json") or timed["revisions"] != cfg["revisions"]):
        raise ValueError("timed revisions, native builds or inputs changed")
    validate_pairs(timed["pairs"])

    base = load_json(args.output / "p3b.json")
    for field in ("held", "base_sha256", "packed_sha256", "reference", "domains",
                  "readme_sha256", "threads", "torch", "hardware"):
        if base["config"][field] != cfg[field]:
            raise ValueError(f"P3b changed: {field}")
    rows, replays, rolled_back = [], {}, {}
    for seed, offset in bench.WINDOWS:
        row, replay = audit_seed(args, cfg, readme, held, domains, base, seed, offset, rolled_back)
        rows.append(row)
        replays[str(seed)] = replay
        print("scored", seed, row["held_bpb"], row["seconds"], flush=True)
    parity = aggregate(list(replays.values()))
    write_json(args.output / "parity.json", dict(overall=parity, seeds=replays))
    drifts = [dict(seed=r["seed"], domain=k, drift=v)
              for r in rows for k, v in r["domain_drift"].items()]
    if len(drifts) != 45 or any(r["domain_drift"].keys() != cfg["domains"].keys() for r in rows):
        raise ValueError("incomplete domain evidence")
    violations = [d for d in drifts if d["drift"] > bench.DOMAIN_LIMIT]
    write_json(args.output / "domain-drift.json", dict(
        limit=bench.DOMAIN_LIMIT, comparisons=drifts, violations=violations))
    reload_gap = max(r["reload_gap"] for r in rows)
    rollback_gap = max(r["rollback_gap"] for r in rows)
    # Rollback must match a fresh W18 session bit for bit. Its independent
    # held rescore therefore also checks W18 against the published P3b value.
    candidate_gap = max(abs(r["rollback_held"] - cfg["reference"]) for r in rows)
    p3b_gap = max(base["max_gap_bpb"], candidate_gap)
    gates = dict(p3b=base["passed"] and p3b_gap <= w12.TOL,
                 reload=reload_gap == 0, rollback=rollback_gap == 0,
                 drift=not violations, replay=parity["passed"],
                 same_state_as_w12=all(r["same_state_as_w12"] for r in rows))
    write_json(args.output / "quality.json", dict(
        config=cfg, gates=gates, passed=all(gates.values()), p3b_replay_commit=base["config"]["commit"],
        p3b_gap=p3b_gap, w18_p3b_gap=candidate_gap, max_reload_gap=reload_gap,
        max_rollback_gap=rollback_gap, comparisons=len(drifts), violations=violations,
        worst=max(drifts, key=lambda d: d["drift"]), seeds=rows,
        peak_rss_bytes=max(base["peak_rss_bytes"], bench.peak_bytes())))
    print(gates, flush=True)
    return 0 if all(gates.values()) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("export", "baseline", "output", "scratch"):
        parser.add_argument(name, type=Path, help="original S-W8b worktree" if name == "baseline" else None)
    parser.add_argument("--baseline-w12", type=Path, help="clean c14316f worktree for vote replay")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--phase", choices=["p3b", "audit"])
    args = parser.parse_args()
    if args.phase != "p3b" and not args.baseline_w12:
        parser.error("--baseline-w12 is required for the audit")
    torch.set_num_threads(args.threads)
    args.output.mkdir(exist_ok=True, parents=True)
    args.scratch.mkdir(exist_ok=True, parents=True)
    inputs = w12.config(args)
    if args.phase != "audit":
        w12.p3b(args, *inputs)
        if args.phase == "p3b":
            return 0 if load_json(args.output / "p3b.json")["passed"] else 1
    return audit(args, *inputs)


if __name__ == "__main__":
    raise SystemExit(main())
