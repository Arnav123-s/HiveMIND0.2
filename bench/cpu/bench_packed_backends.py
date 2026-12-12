"""Ancillary P3b inference check. Keep these timings separate from CPU updates."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from bench_device import inputs, packed, peak_bytes
from benchmark_p3 import git_rev, hardware, write_json
from p3_engine import BACKENDS, NativeLibrary


@torch.inference_mode()
def measure(engine, tokens):
    engine(tokens[:, :4])  # initialize thread pools
    start = perf_counter()
    prefill = engine(tokens)
    prefill_s = perf_counter() - start
    # Cache construction and checksums are outside the decode timer. Force
    # the same 128 real input bytes on all backends, regardless of logits.
    _, cache = engine._forward(tokens[:, :384], make_cache=True)
    forced = tokens[:, 384:].split(1, dim=1)
    decoded = []
    start = perf_counter()
    for token in forced:
        logits, cache = engine._forward(token, cache, make_cache=True)
        decoded.append(logits)
    decode_s = perf_counter() - start
    digest = hashlib.sha256(prefill)
    digest.update(torch.cat(decoded, dim=1).numpy())
    return dict(prefill_s=prefill_s, decode_s=decode_s, logits_sha256=digest.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4, help="all-core allowance")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if min(args.threads, args.repeats) < 1:
        parser.error("threads and repeats must be positive")
    files, manifest, data, _ = inputs(args.export)
    tokens = data[:1]
    native = NativeLibrary()
    backends = [k for k, v in BACKENDS.items() if v and native.lib.hm_resolve_backend(v) == v]
    report = dict(commit=git_rev(), hardware=hardware(), packed_sha256=manifest["packed_sha256"],
                  input_sha256=hashlib.sha256(tokens.byte().numpy()).hexdigest(),
                  prefill_bytes=512, cache_bytes=384, forced_steps=128, by_threads={})
    for threads in sorted({1, args.threads}):
        rows = {k: [] for k in backends}
        for i in range(args.repeats):
            for backend in backends if i % 2 == 0 else reversed(backends):
                with packed(files, manifest, threads, backend=backend) as model:
                    run = measure(model, tokens)
                if rows["scalar"] and run["logits_sha256"] != rows["scalar"][0]["logits_sha256"]:
                    raise ValueError(f"bit mismatch at {threads} threads on {backend}")
                rows[backend].append(run)
                print(threads, backend, run, flush=True)
        summary = {}
        for backend, runs in rows.items():
            prefill = median(r["prefill_s"] for r in runs)
            decode = median(r["decode_s"] for r in runs)
            summary[backend] = dict(runs=runs, prefill_bytes_s=512/prefill, decode_bytes_s=128/decode,
                                    prefill_speedup=median(r["prefill_s"] for r in rows["scalar"])/prefill,
                                    decode_speedup=median(r["decode_s"] for r in rows["scalar"])/decode)
        report["by_threads"][threads] = summary
        report["peak_rss_bytes"] = peak_bytes()
        write_json(args.output, report)


if __name__ == "__main__":
    main()
