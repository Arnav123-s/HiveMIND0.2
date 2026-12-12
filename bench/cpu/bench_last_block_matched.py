"""Run guarded S-W9b on the exact 25 S-W12b streams. Only scores leave scratch."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import tempfile
from time import perf_counter as now

from bench_full48_continual import COUNT, THREADS, check, publish, stream
from full48_comparison import summarize
from full48_streams import MANIFEST, REVISIONS, git


def worker(args, n):
    root = args.source.resolve()
    sys.path.insert(0, str(root / "bench/cpu"))
    import bench_persistence as sw9
    import update_store
    bench = sw9.bench
    for mod in (sw9, update_store, bench, sw9.device, sw9.device.train):
        check(Path(mod.__file__).resolve().is_relative_to(root), "mixed trainer sources")

    folder = args.scratch / "store"
    if not n:
        prefix = sw9.prepare(args.export, args.scratch, THREADS)
        base = sw9.UpdateStore(args.export, folder)
        tokens = bench.inputs(args.export)[2]
        result = sw9.held_score(base.model, tokens, args.scratch)
        check(abs(result["held_bpb"] - prefix["reference_bpb"]) <= .0005, "bad P3b score")
        return dict(prefix=prefix, state=sw9.identity(base), **result,
                    peak_rss_bytes=bench.peak_bytes(), torch=str(sw9.torch.__version__),
                    numpy=sw9.np.__version__, python=sys.version.split()[0])

    # Match S-W9b's timer through save. Also time a second load and exact verification.
    start = now()
    sw9.torch.set_num_threads(THREADS)
    _, raw, source = stream(args.streams, n)
    store = sw9.UpdateStore(args.export, folder)
    before = sw9.identity(store)
    incoming = {k: p.detach().clone() for k, p in sw9.device.overlay(store.update).items()}
    ready = now()
    losses = store.advance(raw[:1025], replay=False)
    trained = now()
    store.save()
    saved = now()
    save_peak = bench.peak_bytes()
    after = sw9.identity(store)
    restored = sw9.UpdateStore(args.export, folder)
    check(sw9.identity(restored) == after, "state or installed weights changed on reload")
    end = now()
    peak = bench.peak_bytes()
    check(store.step == n * 8 and store.cursor == n * 1024 and len(losses) == 8
          and not store.replay and not store.update.flips, "unexpected update history")

    local_after = bench.local_bpb(store.model, raw, 0)
    reopened = bench.local_bpb(restored.model, raw, 0)
    check(local_after == reopened, "local score changed on reload")
    bench.restore(store.update, incoming)
    check(bench.digest(q.weight for q in store.update.layers) == before["installed_sha256"],
          "incorrect incoming probe model")
    local_before = bench.local_bpb(store.model, raw, 0)
    held = sw9.held_score(restored.model, bench.inputs(args.export)[2], args.scratch)
    return dict(session=n, source=source, before=before, after=after, losses=losses,
                pid=os.getpid(), load_s=ready-start, updates_s=trained-ready,
                save_s=saved-trained, through_save_s=saved-start, reload_verify_s=end-saved,
                wall_s=end-start, through_save_rss_bytes=save_peak, cycle_peak_rss_bytes=peak,
                peak_rss_bytes=bench.peak_bytes(), disk=sw9.disk(folder), **held,
                local_before_bpb=local_before, local_after_bpb=local_after,
                local_gain_bpb=local_before-local_after, reload_error_bpb=abs(local_after-reopened))


def run(args, scratch):
    rev = REVISIONS["S-W9b"]
    check(git(args.source, "rev-parse", "HEAD").decode().strip() == rev and
          not git(args.source, "status", "--porcelain"), "need clean S-W9b worktree")
    check(not args.output.exists(), "use a new output file")

    def call(n):
        cmd = [sys.executable, __file__, args.source, args.export, args.streams, args.output,
               "--scratch", scratch, "--worker", str(n)]
        return json.loads(subprocess.check_output(cmd))

    base = call(0)
    print("S-W9b frozen P3b", base["held_bpb"], flush=True)
    previous = base["state"]
    rows = []
    report = dict(revision=rev, manifest_sha256=MANIFEST, threads=THREADS,
                  affinity=sorted(os.sched_getaffinity(0)), base=base, complete=False,
                  mode="Guarded S-W9b, persistent Adam, fixed bits, no replay.",
                  timing="wall_s includes verified outgoing reload. through_save_s follows "
                         "the historical timer. Both exclude startup and offline scoring.",
                  sessions=rows)

    def save_progress():
        # Fresh scratch lives on the same filesystem as the output.
        pending = scratch / "progress.json"
        publish(pending, (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
        pending.replace(args.output)

    save_progress()
    for n in range(1, COUNT + 1):
        row = call(n)
        check(row["before"] == previous, "broken state chain")
        previous = row["after"]
        row["cumulative_drift_bpb"] = row["held_bpb"] - base["held_bpb"]
        rows.append(row)
        save_progress()
        print(n, row["wall_s"], row["local_gain_bpb"], row["cumulative_drift_bpb"], flush=True)
    with (scratch / "prefix.f32").open("rb") as f:
        check(file_digest(f, "sha256").hexdigest() == base["prefix"]["prefix_sha256"],
              "evaluation prefix changed")
    summary = summarize(rows)
    times = [r["through_save_s"] for r in rows]
    summary.update(median_through_save_s=median(times), mean_through_save_s=mean(times),
                   max_through_save_s=max(times),
                   reload_max_bpb_gap=max(r["reload_error_bpb"] for r in rows),
                   peak_rss_bytes=max(summary["peak_rss_bytes"], base["peak_rss_bytes"]))
    report.update(complete=True, summary=summary)
    save_progress()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "export", "streams", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--scratch", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker", type=int, choices=range(COUNT + 1), help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.worker is None:
        with tempfile.TemporaryDirectory(dir=options.output.parent) as private:
            run(options, Path(private))
    else:
        print(json.dumps(worker(options, options.worker), allow_nan=False))
