"""S-W9 and S-W9b Linux/cloud CPU verification. Each timed update runs in a new interpreter."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter as now

import numpy as np
import torch
import torch.nn.functional as F

import bench_device as bench
import persistence_streams as long_run
from benchmark_p3 import git_rev, hardware, write_json
from checkpoint_inputs import sha256_file
from cpu_steal import elapsed, quiet, snapshot
from portable import address_space_limit
from update_store import BASE, UpdateStore

device = bench.device
ROOT = bench.ROOT
PARENT = "a0e8d33e27abd3dc8cb83aa2d0dbadfad508563b"
# One contiguous stream per file. SHA-256 determines the order, independent of scores.
SOURCES = (
    "archive/workflows/exam.yml", "docs/KERNELS.md", "team/guard.py",
    "docs/progress/chain.svg", "cells/school.json", "scripts/resume.sh",
    "training/reports/rule_lab/field-work.md", "training/experiments/ternary_dot.cpp",
    "tests/LEAN-DESELECT.tsv", "docs/OVERVIEW.md", "demo/run/TRACE.md",
    "manifests/r1-files.json", "scripts/agents_log.py", "docs/RESEARCH.md",
    "docs/r1/web-rows.tsv", "colab/r1_store_and_audit.ipynb", "docs/KINDS.md",
    "bench/cpu/bench.cpp", "cells/registry.json", "docs/progress/split.svg",
    "training/reports/packing-hive/eval-results.md", "team/engram.py",
    "docs/history/old/SPEC.md", "archive/workflows/nightly.yml", "docs/r1/store-listing-check.tsv",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def streams(heldout, root=ROOT):
    """Exclude even partial overlap with development or earlier streams.

    A common run of 128 bytes would contain at least one aligned 64-byte
    chunk of the new stream, including runs across train/probe boundaries.
    """
    excluded = [heldout.read_bytes(), (root / "README.md").read_bytes()]
    for files in bench.FORMATS.values():
        excluded.append(b"".join((root / f).read_bytes() for f in files))
    rows = []
    if len(set(SOURCES)) != 25:
        raise ValueError("need 25 distinct source files")
    for path in sorted(SOURCES, key=lambda p: sha(p.encode())):
        if "readme" in path.lower() or path in sum(bench.FORMATS.values(), []):
            raise ValueError("development stream")
        raw = (root / path).read_bytes()
        original = subprocess.check_output(["git", "-C", str(root), "show", f"{PARENT}:{path}"])
        if raw != original:
            raise ValueError(f"modified source: {path}")
        for offset in range((len(raw) - 2049) // 2, -1, -64):
            data = raw[offset:offset+2049]
            if not any(data[i:i+64] in old for i in range(0, 2048, 64) for old in excluded):
                break
        else:
            raise ValueError(f"no independent stream: {path}")
        excluded.append(data)
        rows.append(dict(file=path, offset=offset, sha256=sha(data),
                         train_sha256=sha(data[:1025]), probe_sha256=sha(data[1024:])))
    return rows


@torch.inference_mode()
def prepare(directory, scratch, threads, *, standalone=False):
    """One evaluation-only prefix for the 256 official P3b blocks."""
    cpu = snapshot()
    t = now()
    torch.set_num_threads(threads)
    files, manifest, tokens, info = bench.inputs(directory)
    info["file"] = files["heldout"].name
    model, update, _ = device.load(directory, rescue=True, low_ram=True,
                                   simd="auto" if standalone else None)
    rope = device.train.rotary_tables(512, model.d // model.heads, "cpu")
    prefix = scratch / "prefix.f32"
    # The 1,024-row W10 projection keeps full 512-byte attention windows.
    # Validate the first pair against independent, single-window FP32 forwards.
    project = update.kernels.frozen_mm if standalone and update.kernels.fast_prefix else None

    def forward(x, project):
        h = model.tok(x)
        for block in model.blocks[:-1]:
            h = block(h, rope, project=project)
        return h

    with prefix.open("xb") as f:
        for i, x in enumerate(tokens.split(2)):
            h = forward(x, project)
            if i == 0 and project:
                reference = torch.cat([forward(row, None) for row in x.split(1)])
                if not torch.equal(reference.view(torch.int32), h.view(torch.int32)):
                    project = None
                    h = reference
            if not h.isfinite().all():
                raise ValueError("nonfinite frozen prefix")
            h.numpy().tofile(f)
    return dict(heldout=info, reference_bpb=manifest["held_bpb_final"],
                packed_sha256=manifest["packed_sha256"], base=BASE,
                prefix_sha256=sha256_file(prefix), prefix_bytes=prefix.stat().st_size,
                seconds=now()-t, threads=threads, packed_prefix=project is not None,
                peak_rss_bytes=bench.peak_bytes(), **elapsed(cpu))


@torch.inference_mode()
def held_score(model, tokens, scratch, *, update=None):
    """Score every target and hash all logits, including each block's final position."""
    rope = device.train.rotary_tables(512, model.d // model.heads, "cpu")
    digest = hashlib.sha256()
    nats = 0.
    # Repack the live overlay for this call only, including after restore.
    # Packed evaluation uses the same two FP32 levels and reduction order
    # as the dense scorer, with an unsplit check on every evaluated state.
    project = None
    if update is not None and update.kernels is not None and update.kernels.fast_prefix:
        packed = {q: (np.packbits(b.numpy(), axis=1), a, bias) for q, b, a, bias in
                  zip(update.layers, update.bits, update.alpha, update.beta, strict=True)}

        def project(layer, x):
            return update.kernels.packed_mm(x, *packed[layer])

    def score(h):
        return F.linear(model.lnf(model.blocks[-1](h, rope, project=project)), model.tok.weight)

    with (scratch / "prefix.f32").open("rb") as f:
        for i, x in enumerate(tokens.split(2)):
            size = len(x) * 512 * model.d
            h = torch.from_numpy(np.fromfile(f, np.float32, size)).reshape(len(x), 512, model.d)
            logits = score(h)
            if i == 0:
                reference = model(x[:1]).view(torch.int32)
                if project and not torch.equal(reference, logits[:1].view(torch.int32)):
                    project = None
                    logits = score(h)
                if not torch.equal(reference, logits[:1].view(torch.int32)):
                    raise ValueError("frozen prefix differs from full model")
            for z, row in zip(logits.split(1), x.split(1), strict=True):
                nats += bench.score(z, row)
            digest.update(logits.numpy())
    return dict(held_bpb=nats / (256 * 511 * math.log(2)), logits_sha256=digest.hexdigest(),
                packed_score=project is not None)


def identity(store):
    digest = hashlib.sha256()
    for k, v in sorted(store.state().items()):
        digest.update(k.encode())
        digest.update(v.tobytes())
    # The model identity of a rollback is the restored version. Its new
    # publication and sequence are verified independently in checkout().
    return dict(key=store.state_key, step=store.step, byte_cursor=store.cursor,
                state_sha256=digest.hexdigest(),
                installed_sha256=bench.digest(q.weight for q in store.update.layers))


def read_stream(row):
    with (ROOT / row["file"]).open("rb") as f:
        f.seek(row["offset"])
        data = f.read(2049)
    if sha(data) != row["sha256"]:
        raise ValueError("source changed")
    return data


def disk(folder):
    paths = [folder, *folder.iterdir()]
    sizes = [p.stat() for p in paths]
    # Windows stat exposes only logical lengths. Missing allocation data
    # cannot qualify a cloud disk measurement.
    allocated = sum(s.st_blocks * 512 for s in sizes) if hasattr(sizes[0], "st_blocks") else None
    return dict(files=len(paths)-1, snapshots=sum(p.suffix == ".npz" for p in paths),
                bytes=sum(s.st_size for s in sizes[1:]), allocated_bytes=allocated)


def engine_probe(engine, tokens):
    """Exercise the very same live Engine B that was refreshed by the store."""
    probe = tokens[:1, :64]
    actual = torch.from_numpy(engine.forward(probe.byte().numpy().tobytes()))[None]
    return dict(packed_logits_sha256=bench.digest([actual]),
                packed_probe_bpb=bench.score(actual, probe)/(63*math.log(2)))


def session(directory, scratch, threads, row, replay=False, *, machine=None):
    """One continuous load-through-durable-save interval, then offline scoring."""
    cpu = snapshot()
    started = now()
    torch.set_num_threads(threads)
    raw = read_stream(row)
    store = machine.attach() if machine else UpdateStore(directory, scratch / "store")
    before = identity(store)
    incoming = {k: p.detach().clone() for k, p in device.overlay(store.update).items()}
    ready = now()
    # Every row is an independent, pinned file. Only this boundary drops
    # unused input from the previous file, preserving moments and reservoir.
    losses = store.advance(raw[:1025], replay=replay, file_boundary=True)
    trained = now()
    store.save()
    end = now()
    wall = dict(load_s=ready-started, updates_s=trained-ready, save_s=end-trained,
                wall_s=end-started, **elapsed(cpu), cycle_peak_rss_bytes=bench.peak_bytes())

    # The validation prefix is never mapped or opened during load, update or save.
    after = identity(store)
    _, _, tokens, _ = bench.inputs(directory)
    if machine:
        kernels = store.update.kernels
        wall.update(update_backend=kernels.backend, native_prefix=kernels.fast_prefix,
                    engine=machine.engine.plan)
        after.update(engine_probe(machine.engine, tokens))
    after.update(held_score(store.model, tokens, scratch, update=store.update))
    local_after = bench.local_bpb(store.model, raw, 0)
    bench.restore(store.update, incoming)
    if before["installed_sha256"] != bench.digest(q.weight for q in store.update.layers):
        raise ValueError("restored validation weights differ from incoming weights")
    if machine:
        # Reopen the incoming version in memory without moving durable HEAD.
        # The next process independently reloads the published result.
        machine.engine.swap_last_block(None if before["key"] == BASE else incoming)
        before.update(engine_probe(machine.engine, tokens))
    before.update(held_score(store.model, tokens, scratch, update=store.update))
    local_before = bench.local_bpb(store.model, raw, 0)
    return dict(source=row, **wall, losses=losses, flips=store.update.flips,
                before=before, after=after, local_before_bpb=local_before,
                local_after_bpb=local_after, local_gain_bpb=local_before-local_after,
                disk=disk(store.folder), offline_s=now()-end)


def checkout(directory, scratch, threads, target=None, *, machine=None):
    """Exercise both engines on a retained version, then independently reopen HEAD."""
    files, manifest, tokens, _ = bench.inputs(directory)
    def publication(store, prior):
        if target is not None and (store.head in (target, prior[0]) or
                                   store.parent != prior[0] or store.restored_from != target or
                                   store.sequence != prior[1] + 1):
            raise ValueError("rollback did not create a new publication")
        return dict(head=store.head, sequence=store.sequence, parent=store.parent,
                    restored_from=store.restored_from)

    if machine:
        store = machine.attach()
        prior = store.head, store.sequence
        if target is not None:
            engine_probe(machine.engine, tokens)
            machine.rollback(target)
        return dict(**identity(store), publication=publication(store, prior),
                    **held_score(store.model, tokens, scratch, update=store.update),
                    **engine_probe(machine.engine, tokens))
    with bench.packed(files, manifest, threads) as engine:
        store = UpdateStore(directory, scratch / "store", engine=engine)
        probe = tokens[:1]
        prior = store.head, store.sequence
        if target is not None:
            engine(probe)  # warm the old engine before changing versions
            store.rollback(target)
        result = identity(store)
        result["publication"] = publication(store, prior)
        result.update(held_score(store.model, tokens, scratch, update=store.update))
        actual = torch.from_numpy(engine(probe))
        with torch.no_grad():
            dense = store.model(probe)
        result.update(packed_logits_sha256=bench.digest([actual]),
                      packed_probe_bpb=bench.score(actual, probe)/(511*math.log(2)),
                      packed_dense_max_error=float((actual-dense).abs().max()))
    return result


def readme(directory, scratch, threads, arm, offset, stop=8, *, machine=None):
    """Separate legacy comparison, including a step-four continuation."""
    torch.set_num_threads(threads)
    text = (ROOT / "README.md").read_bytes()
    if sha(text) != bench.README_SHA:
        raise ValueError("wrong README")
    store = machine.attach() if machine else UpdateStore(directory, scratch / arm)
    before = bench.local_bpb(store.model, text, offset)
    losses = store.advance(text[offset:offset+1025], replay=arm != "fresh", stop=stop,
                           file_boundary=not store.step % 8)
    store.save()
    scores = [bench.local_bpb(store.model, text, o) for _, o in bench.WINDOWS]
    with torch.no_grad():
        logits = store.model(torch.tensor(list(text[offset:offset+128]))[None])
    return dict(**identity(store), offset=offset, losses=losses, probes=scores,
                logits_sha256=bench.digest([logits]), before_bpb=before, replay=store.replay)


def legacy_comparison(call):
    out = {}
    for arm in ("fresh", "replay"):
        rows = [call("readme", arm, offset) for _, offset in bench.WINDOWS]
        gains = [r["before_bpb"] - r["probes"][i] for i, r in enumerate(rows)]
        forgetting = [rows[-1]["probes"][i] - r["probes"][i] for i, r in enumerate(rows[:-1])]
        out[arm] = dict(rows=rows, local_gains_bpb=gains, forgetting_bpb=forgetting,
                        mean_forgetting_bpb=statistics.mean(forgetting))
    # Interrupt session two, where both warm Adam state and replay matter.
    first, second, _ = (o for _, o in bench.WINDOWS)
    call("readme", "split", first)
    half = call("readme", "split", second, 4)
    resumed = call("readme", "split", second)
    full = out["replay"]["rows"][1]
    checks = {k: resumed[k] == full[k] for k in
              ("step", "state_sha256", "installed_sha256", "logits_sha256", "probes", "byte_cursor")}
    checks["losses"] = half["losses"] + resumed["losses"] == full["losses"]
    improvement = out["fresh"]["mean_forgetting_bpb"] - out["replay"]["mean_forgetting_bpb"]
    out.update(interrupted=half, resumed=resumed, exact_restart=checks,
               forgetting_reduction_bpb=improvement, plan_reduction_met=improvement >= .005)
    return out


def horizon(drifts, gains):
    """Gate every S-W9b publication, retaining the historical S-W9 endpoint gate."""
    n = len(drifts)
    if n not in (25, 100) or len(gains) != n or not all(map(math.isfinite, drifts + gains)):
        raise ValueError("incomplete or nonfinite trajectory")
    peak = max(drifts)
    positive = sum(g > 0 for g in gains)
    summary = dict(max_drift_bpb=peak, peak_session=drifts.index(peak) + 1,
                   final_drift_bpb=drifts[-1], session_25_gain_bpb=gains[24],
                   drift_breaches=[i for i, d in enumerate(drifts, 1) if d > .015],
                   positive_sessions=positive, improving_fraction=positive/n)
    if n == 100:
        summary["session_100_gain_bpb"] = gains[-1]
    gates = dict(cumulative_drift=(peak if n == 100 else drifts[-1]) <= .015,
                 plasticity=gains[-1] >= .001)
    return summary, gates


def cursor(n, replay):
    """Use n=i before reading and n=i+1 after saving, with i zero-based."""
    return 1024 + (n - 1) * 768 if replay and n else n * 1024


def verify(directory, output, scratch, threads, *, prepared=None, sessions=25, standalone=False,
           source_tree=ROOT, replay=False):
    peaks = []
    def call(job, *args):
        cmd = [sys.executable, str(Path(__file__).resolve()), str(directory), str(scratch),
               "--threads", str(threads), "--job", json.dumps([job, *args])]
        if standalone:
            cmd.append("--standalone")
        cpu = snapshot()
        t = now()
        result = json.loads(subprocess.check_output(cmd))
        result["process_wall_s"] = now()-t
        result["process_cpu"] = elapsed(cpu)
        peaks.append(result["peak_rss_bytes"])
        return result

    run_cpu = snapshot()
    start = now()
    files, manifest, _, _ = bench.inputs(directory)
    sources = streams(files["heldout"], source_tree)
    if sessions == 100:
        sources = long_run.select(source_tree, files["heldout"], sources, bench.FORMATS)
    if len(sources) != sessions:
        raise ValueError("unexpected number of sessions")
    write_json(output / "streams.json", sources)
    if prepared is None:
        prefix = call("prepare")
    else:
        # Only reuse the output of prepare() from this run, in a private directory.
        prefix = prepared
        peaks.append(prefix["peak_rss_bytes"])
    if (prefix["threads"] != threads or prefix["base"] != BASE
            or prefix["packed_sha256"] != manifest["packed_sha256"]
            or prefix["heldout"]["file_sha256"] != manifest["eval_slice_sha256"]
            or prefix["prefix_sha256"] != sha256_file(scratch / "prefix.f32")):
        raise ValueError("wrong evaluation prefix")
    write_json(output / "prefix.json", prefix)
    legacy = legacy_comparison(call)
    write_json(output / "replay.json", legacy)
    print("step-four restart", legacy["exact_restart"], flush=True)
    rows, reloads, rollbacks = [], [], []
    base = call("checkout")
    reference = manifest["held_bpb_final"]

    def compare(expected, actual):
        checks = {k: expected[k] == actual[k] for k in
                  ("key", "step", "byte_cursor", "state_sha256", "installed_sha256", "logits_sha256")}
        if standalone:
            for k in ("packed_logits_sha256", "packed_probe_bpb"):
                checks[k] = expected[k] == actual[k]
        return dict(step=expected["step"], exact=all(checks.values()), checks=checks,
                    absolute_bpb_gap=abs(expected["held_bpb"] - actual["held_bpb"]))

    prev = base
    for i, row in enumerate(sources, 1):
        result = call("session", row, replay)
        reloads.append(compare(prev, result["before"]))
        prev = result["after"]
        if (prev["step"] != i * 8 or prev["byte_cursor"] != cursor(i, replay)
                or result["flips"] or len(result["losses"]) != 8):
            raise ValueError("not a continuous eight-update run")
        drift = prev["held_bpb"] - base["held_bpb"]
        result.update(session=i, cumulative_drift_bpb=drift,
                      drift_vs_export_bpb=prev["held_bpb"]-reference)
        rows.append(result)
        write_json(output / "sessions.json", rows)
        print(f"{i:2}: {result['wall_s']:.3f}s, steal {result['steal_pct']}%, "
              f"host_noisy={result['host_noisy']}, gain {result['local_gain_bpb']:+.7f}, "
              f"drift {drift:+.7f}, reload {reloads[-1]['exact']}", flush=True)

    final = call("checkout")
    reloads.append(compare(prev, final))
    targets = {12, 1, 0}
    if sessions == 100:
        # Exercise a long jump and the most displaced version, as well as S-W9's targets.
        peak_session = max(rows, key=lambda r: r["cumulative_drift_bpb"])["session"]
        targets.update((50, peak_session))
        targets.discard(sessions)  # already checked on final reopen
    for index in sorted(targets, reverse=True):
        expected = base if not index else rows[index-1]["after"]
        restored = call("checkout", expected["key"])
        reopened = call("checkout")
        if restored["publication"] != reopened["publication"]:
            raise ValueError("rollback receipt changed on cold restart")
        rollbacks.append(dict(session=index, restored=restored, reopened=reopened,
                              swap=compare(expected, restored), restart=compare(expected, reopened),
                              packed_exact=restored["packed_logits_sha256"] == reopened["packed_logits_sha256"]
                              and (index != 0 or reopened["packed_logits_sha256"] == base["packed_logits_sha256"])))
        print("rollback", index, rollbacks[-1]["restart"]["exact"], flush=True)
    write_json(output / "parity.json", dict(base=base, final=final, reloads=reloads, rollbacks=rollbacks))
    if sha256_file(scratch / "prefix.f32") != prefix["prefix_sha256"]:
        raise ValueError("evaluation prefix changed")
    # Re-verify the immutable exported files after rollback.
    bench.inputs(directory)
    rebound = [r[k] for r in rollbacks for k in ("swap", "restart")]
    times = [r["wall_s"] for r in rows]
    gains = [r["local_gain_bpb"] for r in rows]
    drifts = [r["cumulative_drift_bpb"] for r in rows]
    size = max(max(r["disk"]["bytes"], r["disk"]["allocated_bytes"] or 0) for r in rows)
    allocation_known = all(r["disk"]["allocated_bytes"] is not None for r in rows)
    peak = max(bench.peak_bytes(), *peaks)
    reload_gap = max(r["absolute_bpb_gap"] for r in reloads)
    rollback_gap = max(r["absolute_bpb_gap"] for r in rebound)
    trajectory, learning = horizon(drifts, gains)
    max_error = 0. if standalone else .0005
    eligible = [r for r in rows if quiet(r)]
    within_time = max(times) < 5
    if standalone:
        within_time = max(r["wall_s"] for r in eligible) <= 1.5 if eligible else None
    within_ram = peak <= 600 * 2**20 if standalone else peak < 2_000_000_000
    gates = dict(reload=reload_gap <= max_error and all(r["exact"] for r in reloads),
                 rollback=rollback_gap <= max_error and all(r["exact"] for r in rebound)
                          and all(r["packed_exact"] for r in rollbacks),
                 step_four=all(legacy["exact_restart"].values()),
                 p3b=abs(reference-base["held_bpb"]) <= .0005,
                 **learning,
                 wall=within_time, rss=within_ram, disk=size <= 50_000_000 if allocation_known else None)
    if standalone:
        gates.update(simd=all(r["update_backend"] in ("avx512", "avx2", "neon") for r in rows),
                     cap=all(0 < r["engine"]["cap_bytes"] <= 2_000_000_000 and
                             r["address_space_limit"] is not None and
                             r["address_space_limit"] <= 9_500_000_000 for r in rows))
    machine = hardware()
    machine.pop("flags")
    verdict = "KILL" if False in gates.values() else "KEEP" if all(gates.values()) else "INCONCLUSIVE"
    report = dict(verdict=verdict, gates=gates, process_cpu=elapsed(run_cpu),
                  quiet_sessions=len(eligible), noisy_sessions=sum(r["host_noisy"] is True for r in rows),
                  max_quiet_wall_s=max((r["wall_s"] for r in eligible), default=None),
                  revision=git_rev(), parent=long_run.REVISION if sessions == 100 else PARENT,
                  manifest_sha256=sha256_file(output / "streams.json"), threads=threads, hardware=machine,
                  runtime=dict(torch=torch.__version__, numpy=np.__version__, python=sys.version.split()[0],
                               wait_policy=os.environ.get("OMP_WAIT_POLICY"),
                               mkl_cbwr=os.environ.get("MKL_CBWR")),
                  standalone=standalone, replay=replay, sessions=len(rows), reload_max_bpb_gap=reload_gap, rollback_max_bpb_gap=rollback_gap,
                  p3b_bpb=base["held_bpb"], p3b_export_bpb=reference, final_bpb=final["held_bpb"],
                  **trajectory, slowest_session=times.index(max(times)) + 1,
                  last_ten_strictly_increasing=all(x < y for x,y in zip(drifts[-10:-1], drifts[-9:])),
                  mean_gain_bpb=statistics.mean(gains),
                  max_wall_s=max(times), median_wall_s=statistics.median(times),
                  peak_rss_bytes=peak, cycle_peak_rss_bytes=max(r["cycle_peak_rss_bytes"] for r in rows),
                  store_peak_bytes=size, store=rows[-1]["disk"], total_s=now()-start+(prefix["seconds"] if prepared else 0.),
                  validation_s=sum(r["offline_s"] for r in rows), immutable_export_verified=True)
    write_json(output / "verification.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--sessions", type=int, choices=(25, 100), default=25)
    parser.add_argument("--replay", action="store_true",
                        help="after session one, replace the last two windows with reservoir draws")
    parser.add_argument("--standalone", action="store_true",
                        help="use Engine B with SIMD persistence and the 1.5 s cycle gate")
    parser.add_argument("--source-tree", type=Path, default=ROOT,
                        help="detached 758afd5 checkout for reproducing the pinned stream selection")
    parser.add_argument("--job", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.standalone:
        from standalone import Standalone, limit_process
        limit_process()
    if args.job:
        job, *params = json.loads(args.job)
        fn = dict(prepare=prepare, session=session, checkout=checkout, readme=readme)[job]
        if args.standalone and job != "prepare":
            folder = args.output / (params[0] if job == "readme" else "store")
            # W9b times the full learning cycle separately from inference startup.
            with Standalone(args.export, folder, threads=args.threads) as machine:
                result = fn(args.export, args.output, args.threads, *params, machine=machine)
            result.update(address_space_limit=address_space_limit())
        elif job == "prepare":
            result = prepare(args.export, args.output, args.threads, standalone=args.standalone)
        else:
            result = fn(args.export, args.output, args.threads, *params)
        result.update(pid=os.getpid(), peak_rss_bytes=bench.peak_bytes())
        print(json.dumps(result, allow_nan=False))
        return 0
    args.output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        result = verify(args.export, args.output, Path(tmp), args.threads, sessions=args.sessions,
                        standalone=args.standalone, source_tree=args.source_tree, replay=args.replay)
    print(json.dumps(result, indent=2))
    return 0 if result["verdict"] == "KEEP" else 1


if __name__ == "__main__":
    raise SystemExit(main())
