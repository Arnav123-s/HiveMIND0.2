"""Independent readback of S-W12b / S-W12c snapshots and offline scoring on original P3b."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import bench_full48_continual as run
from bench_full48_continual import THREADS, check, read, session_count, stream


def verdict(rows, frozen, peak_rss, *, w12c=False):
    count = session_count(w12c)
    check(len(rows) == count and [r["session"] for r in rows] == list(range(1, count+1)),
          "need a complete ordered trajectory")
    gains = [r["local_gain_bpb"] for r in rows]
    drifts = [r["held_bpb"] - frozen for r in rows]
    times = [r["wall_s"] for r in rows]
    sizes = [r["peak_disk"]["bytes"] for r in rows]
    reload_gap = max(max(r["reload_error_bpb"], r["reopen_error_bpb"]) for r in rows)
    rollback_gap = max(r["rollback_error_bpb"] for r in rows)
    improving = sum(g > 0 for g in gains)
    violations = [i for i, d in enumerate(drifts, 1) if d > .015]
    gates = dict(last_gain=gains[-1] >= .001, median_gain=median(gains) >= .001)
    if w12c:
        # Numerical lines only. KEEP also requires the separate suite comparison.
        gates.update(retention=-drifts[-1] >= -.015, improving=improving >= 80,
                     reload=reload_gap == 0, rollback=rollback_gap == 0,
                     wall=max(times) <= 15., rss=peak_rss <= 3_000_000_000)
    else:
        gates.update(peak_drift=max(drifts) <= .015, reload=reload_gap <= .0005,
                     rollback=rollback_gap <= .0005, wall=max(times) < 300,
                     rss=peak_rss < 10_000_000_000, snapshots=max(sizes) <= 1_000_000_000)
    success = "PASS" if w12c else "KEEP"
    return dict(verdict=success if all(gates.values()) else "FAIL", gates=gates,
                sessions=len(rows), median_gain_bpb=median(gains), mean_gain_bpb=mean(gains),
                last_gain_bpb=gains[-1], improving=improving, improving_fraction=improving/count,
                gains_ge_0_001=sum(g >= .001 for g in gains), max_gain_bpb=max(gains),
                min_gain_bpb=min(gains), max_gain_session=gains.index(max(gains))+1,
                min_gain_session=gains.index(min(gains))+1, peak_drift_bpb=max(drifts),
                peak_session=drifts.index(max(drifts))+1, over_limit_sessions=violations,
                final_drift_bpb=drifts[-1], final_bpb=rows[-1]["held_bpb"], p3b_bpb=frozen,
                reload_max_bpb_gap=reload_gap, rollback_max_bpb_gap=rollback_gap,
                slowest_session=times.index(max(times))+1, max_wall_s=max(times),
                median_wall_s=median(times), mean_wall_s=mean(times),
                max_continuous_wall_including_pre_probe_s=max(r["wall_with_probe_s"] for r in rows),
                max_process_wall_s=max(r["process_wall_s"] for r in rows),
                median_process_wall_s=median(r["process_wall_s"] for r in rows),
                peak_rss_bytes=peak_rss, store=rows[-1]["disk"], store_peak_bytes=max(sizes),
                raw_npz_bytes_written=sum(r["checkpoint_bytes"] for r in rows),
                median_phases_s={k: median(r[k] for r in rows) for k in
                                 ("load_s", "training_s", "voting_s", "save_s",
                                  "reload_verify_s", "archive_s")})


def verify_chain(args):
    count = session_count(args.w12c)
    rows = [read(args.output / f"cycle-{n:02}.json") for n in range(1, count+1)]
    parent = None
    check(len({r["pid"] for r in rows}) == count, "expected fresh workers")
    for n, row in enumerate(rows, 1):
        check(row["session"] == n and row["source"] == stream(args.streams, n, args.w12c)[2] and
              row["parent_sha256"] == parent and row["seed"] == 1200+n, "wrong parent or source")
        if n > 1:
            check(rows[n-2]["model_sha256"] == row["incoming_sha256"], "broken restart")
        check(row["local_before_bpb"] - row["local_after_bpb"] == row["local_gain_bpb"]
              and row["reload_error_bpb"] == abs(row["reload_bpb"] - row["local_after_bpb"])
              and row["rollback_error_bpb"] == abs(row["rollback_bpb"] - row["local_before_bpb"]),
              "inconsistent parity or gain")
        check([s["step"] for s in row["steps"]] == list(range(1, 9)) and
              all(s["gradients"] == 48 for s in row["steps"]) and
              [entry["projection"] for entry in row["layers"] if entry["changed"]] == list(range(48)),
              "incomplete projection coverage")
        parent = row["boundary_sha256"]
    return rows


def score_model(model, held):
    digest = sha256()

    def forward(x):
        logits = model(x)
        digest.update(logits.numpy())
        return logits

    start = perf_counter()
    score = run.w12.score(forward, held)
    return dict(held_bpb=score, logits_sha256=digest.hexdigest(), scoring_s=perf_counter()-start)


def verify(args):
    run.bind(args)
    from benchmark_p3 import hardware, write_json
    run.torch.set_num_threads(THREADS)
    config = read(args.output / "config.json")
    check(config == run.source_info(args), "different benchmark, source or affinity")
    rows = verify_chain(args)
    count = len(rows)
    root = args.output / "store"
    check(run.usage(root) == rows[-1]["disk"], "store size changed")
    _, manifest, held, info = run.bench.inputs(args.export)
    check(tuple(held.shape) == (256, 512), "expected full official slice")
    u = run.create(args.export, rows[0]["seed"], args.guarded)
    check(run.weights(u) == rows[0]["incoming_sha256"], "wrong frozen model")
    base = score_model(u.model, held)
    check(abs(base["held_bpb"] - manifest["held_bpb_final"]) <= .0005, "P3b parity")
    print("frozen", base, flush=True)
    machine = hardware()
    machine.pop("flags")
    config.update(held=info, hardware=machine, torch=run.torch.__version__, numpy=run.np.__version__,
                  frozen=base, export_bpb=manifest["held_bpb_final"],
                  packed_sha256=manifest["packed_sha256"], base=run.store.P3B_HASHES)
    write_json(args.output / "inputs.json", config)
    del u
    for i, row in enumerate(rows, 1):
        u = run.create(args.export, row["seed"], args.guarded)
        meta = run.reopen(root, i, u)
        check(all(row[k] == v for k, v in meta.items()), "boundary identity mismatch")
        raw = stream(args.streams, i, args.w12c)[1]
        local = run.bench.local_bpb(u.model, raw, 0)
        row.update(reopen_bpb=local, reopen_error_bpb=abs(local-row["local_after_bpb"]))
        if i == count:
            # The latest full optimizer checkpoint must reopen independently too.
            fresh = run.create(args.export, row["seed"], args.guarded)
            run.store.restore(root / f"{i:02}.npz", row["checkpoint_sha256"], fresh, raw[:1025])
            check(run.store.fingerprint(fresh) == row["state_sha256"], "final full reopen")
            del fresh
        row.update(score_model(u.model, held))
        row["cumulative_drift_bpb"] = row["held_bpb"] - base["held_bpb"]
        write_json(args.output / "sessions.json", rows[:i])
        print(i, row["local_gain_bpb"], row["cumulative_drift_bpb"], row["scoring_s"], flush=True)
        del u
    check(run.usage(root) == rows[-1]["disk"], "store changed during audit")
    run.bench.p3b_inputs(args.export)
    peak = max(run.bench.peak_bytes(), *(r["peak_rss_bytes"] for r in rows))
    result = verdict(rows, base["held_bpb"], peak, w12c=args.w12c)
    if args.w12c:
        result.update(retention_bpb=-result["final_drift_bpb"],
                      verifier_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    result.update(config=config, audit_peak_rss_bytes=run.bench.peak_bytes(),
                  full_reload_checks=count+1, boundary_reopens=count, rollback_checks=count,
                  sessions_sha256=run.bench.sha256_file(args.output / "sessions.json"))
    write_json(args.output / "verification.json", result)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if all(result["gates"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(verify(run.parser().parse_args()))
