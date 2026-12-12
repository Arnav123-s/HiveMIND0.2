"""S-W12b / S-W12c. Run each complete S-W12 session in a new interpreter.

The harness can live outside the measured checkout. It never changes that
checkout's scheduler, warmup, optimizer, voting or checkpoint implementation.
Use a new private output directory for each arm.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

from full48_streams import MANIFEST, REVISIONS, W12C_MANIFEST, sha

COUNT = 25
W12C_COUNT = 100
GUARDED_BASE = "1c40544b8681adc867870562e3099a62fc75b064"
THREADS = 4


def check(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_text())


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(path, data):
    """Durably link a private file without replacing an existing snapshot."""
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp, path)
    tmp.unlink()
    sync_dir(path.parent)
    return sha(data)


def usage(root):
    stats = [p.stat() for p in (root, *root.iterdir())]
    logical = sum(s.st_size for s in stats)
    allocated = sum(s.st_blocks * 512 for s in stats)
    return dict(files=len(stats)-1, logical=logical, allocated=allocated,
                bytes=max(logical, allocated))


def session_count(w12c):
    return W12C_COUNT if w12c else COUNT


def manifest_digest(w12c):
    return W12C_MANIFEST if w12c else MANIFEST


def stream(directory, n, w12c=False):
    check(1 <= n <= session_count(w12c), "bad session number")
    raw = (directory / "manifest.json").read_bytes()
    check(sha(raw) == manifest_digest(w12c), "wrong manifest")
    item = json.loads(raw)["streams"][n-1]
    path = directory / f"{n:02}.bin"
    data = path.read_bytes()
    check(item["session"] == n and len(data) == 2049 and sha(data) == item["sha256"]
          and sha(data[:1025]) == item["train_sha256"]
          and sha(data[1024:]) == item["probe_sha256"], "wrong stream")
    return path, data, item


def weights(u):
    return bench.digest(u.model.parameters())


def boundary(u):
    """Exact new-window state. No optimizer work is pending at this boundary."""
    return b"".join(part for bits, a, b in zip(u.bits, u.alpha, u.beta, strict=True)
                    for part in (np.packbits(bits.numpy(), axis=1, bitorder="big").tobytes(),
                                 a.detach().numpy().tobytes(), b.detach().numpy().tobytes()))


def reopen(root, n, u):
    """Install prior bits and FP32 levels on a verified fresh P3b session."""
    check(u.step_n == 0 and not u.records, "need a new window")
    if n == 0:
        return None
    meta = read(root / f"{n:02}.json")
    data = (root / f"{n:02}.bin").read_bytes()
    check(meta["session"] == n and meta["base"] == store.P3B_HASHES and
          sha(data) == meta["boundary_sha256"], "bad boundary snapshot")
    offset = 0
    with torch.no_grad():
        for i, bits in enumerate(u.bits):
            size = bits.numel() // 8
            packed = np.frombuffer(data, np.uint8, count=size, offset=offset)
            bits.copy_(torch.from_numpy(np.unpackbits(packed, bitorder="big")).view_as(bits))
            offset += size
            u.density[i] = bits.float().mean(1)
            for level in (u.alpha[i], u.beta[i]):
                raw = np.frombuffer(data, np.float32, count=level.numel(), offset=offset)
                level.copy_(torch.from_numpy(raw.copy()))
                offset += raw.nbytes
        check(len(data) == offset, "wrong boundary length")
        u.install()
    check(weights(u) == meta["model_sha256"], "installed weights changed")
    return meta


def create(export, seed, guarded=False):
    torch.manual_seed(seed)
    kwargs = {"continual": True} if guarded else {}
    return device.load_full(export, seed, **kwargs)[0]


def run_cycle(args, n):
    """Durable save, fresh-model restore, exact checks, then rotation."""
    start = perf_counter()
    torch.set_num_threads(THREADS)
    root = args.output / "store"
    path, raw, source = stream(args.streams, n, args.w12c)
    data = full48.read_training(args.export, path, 0)
    check(sha(data) == source["train_sha256"], "training bytes changed")
    seed = 1200 + n
    u = create(args.export, seed, args.guarded)
    parent = reopen(root, n-1, u)
    incoming = weights(u)
    ready = perf_counter()
    before = bench.local_bpb(u.model, raw, 0)
    learning = perf_counter()
    full48.train_steps(u, data)
    trained = perf_counter()
    check(len(u.records) == 8 and all(r["gradients"] == 48 for r in u.records),
          "incomplete training")
    path = root / f"{n:02}.npz"
    digest = store.save(path, u, data)
    saved = perf_counter()
    state = store.fingerprint(u)
    installed = weights(u)
    restored = create(args.export, seed, args.guarded)
    store.restore(path, digest, restored, data)
    check(state == store.fingerprint(restored) and installed == weights(restored),
          "full restore mismatch")
    reloaded = perf_counter()
    compact = publish(root / f"{n:02}.bin", boundary(restored))
    meta = dict(session=n, seed=seed, base=store.P3B_HASHES, stream=source["train_sha256"],
                parent_sha256=parent["boundary_sha256"] if parent else None,
                incoming_sha256=incoming, model_sha256=installed, boundary_sha256=compact,
                checkpoint_sha256=digest, state_sha256=state)
    publish(root / f"{n:02}.json", json.dumps(meta, sort_keys=True).encode())
    peak = usage(root)
    if parent:
        # The just-verified full NPZ supersedes only the completed-window
        # optimizer. Every historical model remains independently restorable.
        (root / f"{n-1:02}.npz").unlink()
        sync_dir(root)
    retained = usage(root)
    done = perf_counter()

    # Scores never determine publication, retention or the next update.
    after = bench.local_bpb(u.model, raw, 0)
    reload_score = bench.local_bpb(restored.model, raw, 0)
    rolled = full48.rollback(args.export, restored)
    base_bits = rolled.bits
    hamming = [int((a != b).sum()) for a, b in zip(u.bits, base_bits, strict=True)]
    reopen(root, n-1, rolled)
    check(weights(rolled) == incoming, "rollback changed incoming model")
    rollback_score = bench.local_bpb(rolled.model, raw, 0)
    layers = w12.coverage(u, rolled)
    with torch.no_grad():
        for i, entry in enumerate(layers):
            delta = (u.alpha[i] - u.anchors[i][1]) / u.alpha_0[i]
            entry.update(bits_from_p3b=hamming[i], rms_from_p3b=delta.square().mean().sqrt().item())
            if args.guarded:
                budget = int(u.bits[i].numel() * u.radius**2)
                check(hamming[i] <= budget and entry["rms_from_p3b"] <= u.radius + 1e-7,
                      "P3b displacement budget exceeded")
                entry.update(bit_budget=budget, scale_rms_budget=u.radius)
    vote = sum(r["voting_s"] for r in u.records)
    return dict(**meta, source=source, pid=os.getpid(), backend=u.kernels.backend,
                steps=u.records, flips=u.flips, layers=layers, bits_from_p3b=sum(hamming),
                local_before_bpb=before, local_after_bpb=after, local_gain_bpb=before-after,
                reload_bpb=reload_score, reload_error_bpb=abs(reload_score-after),
                rollback_bpb=rollback_score, rollback_error_bpb=abs(rollback_score-before),
                load_s=ready-start, training_s=trained-learning-vote, voting_s=vote,
                save_s=saved-trained, reload_verify_s=reloaded-saved,
                archive_s=done-reloaded, wall_s=(ready-start)+(done-learning),
                wall_with_probe_s=done-start, checkpoint_bytes=path.stat().st_size,
                peak_disk=peak, disk=retained, peak_rss_bytes=bench.peak_bytes())


def bind(args):
    """Resolve trainer and benchmark imports against the requested checkout."""
    global w12, bench, store, device, full48, torch, np
    sys.path.insert(0, str(args.source.resolve() / "bench/cpu"))
    import bench_full48 as w12
    import torch
    import numpy as np
    bench, store, device, full48 = w12.bench, w12.store, w12.device, w12.full48
    for mod in (w12, bench, store, device, full48, device.train):
        check(Path(mod.__file__).resolve().is_relative_to(args.source.resolve()), "mixed source")


def source_info(args):
    def git(*cmd):
        return subprocess.check_output(["git", "-C", args.source, *cmd], text=True).strip()
    rev = git("rev-parse", "HEAD")
    check(not git("diff", "--name-only", "HEAD", "--", "training/experiments", "bench/cpu"),
          "dirty trainer")
    if args.w12c:
        check(args.guarded, "S-W12c requires --guarded")
        git("merge-base", "--is-ancestor", GUARDED_BASE, rev)
    elif args.guarded:
        git("merge-base", "--is-ancestor", REVISIONS["S-W12"], rev)
    else:
        check(rev == REVISIONS["S-W12"], "need untouched S-W12")
    return dict(revision=rev, guarded=args.guarded, manifest_sha256=manifest_digest(args.w12c),
                driver_sha256=sha(Path(__file__).read_bytes()),
                affinity=sorted(os.sched_getaffinity(0)), threads=THREADS, python=platform.python_version(),
                snapshot_policy="all packed model boundaries plus latest complete S-W12 checkpoint",
                schedule="fresh eight-step window, P3b anchors, seed 1200 + session")


def run(args):
    info = source_info(args)
    args.output.mkdir(mode=0o700)
    (args.output / "store").mkdir()
    publish(args.output / "config.json", json.dumps(info, indent=2).encode())
    for n in range(1, session_count(args.w12c)+1):
        started = perf_counter()
        cmd = [sys.executable, __file__, args.source, args.export, args.streams,
               args.output, "--worker", str(n)]
        if args.guarded:
            cmd.append("--guarded")
        if args.w12c:
            cmd.append("--w12c")
        row = json.loads(subprocess.check_output(cmd))
        row["process_wall_s"] = perf_counter()-started
        publish(args.output / f"cycle-{n:02}.json", json.dumps(row, allow_nan=False).encode())
        print(n, row["wall_s"], row["local_gain_bpb"], row["flips"], row["bits_from_p3b"],
              row["disk"]["bytes"], flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "export", "streams", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--guarded", action="store_true", help="bound P3b displacement on S-W12b")
    p.add_argument("--w12c", action="store_true", help="use the pinned 100-session stress test")
    p.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    check(not args.w12c or args.guarded, "S-W12c requires --guarded")
    if args.worker is None:
        run(args)
    else:
        bind(args)
        print(json.dumps(run_cycle(args, args.worker), allow_nan=False))
