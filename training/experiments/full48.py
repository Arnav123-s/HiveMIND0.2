"""Run an independent S-W12 CPU cycle, including the durable save and verified reload."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter

import torch

if __package__:
    from . import ondevice as device, update_store
else:
    import ondevice as device
    import update_store


def read_training(directory, stream, offset):
    if offset < 0:
        raise ValueError("negative byte offset")
    with Path(stream).open("rb") as f:
        f.seek(offset)
        data = f.read(device.TARGETS + 1)
    if len(data) != device.TARGETS + 1:
        raise ValueError("short training stream")
    held = (Path(directory) / "p3b_eval_slice.bin").read_bytes()
    if any(data[i:i+device.WIDTH+1] in held for i in range(0, device.TARGETS, device.WIDTH)):
        raise ValueError("cannot train on the P3b evaluation slice")
    return data


def train_steps(update, data, stop=device.STEPS):
    if not update.step_n < stop <= device.STEPS:
        raise ValueError("invalid S-W12 step range")
    x, y = device.windows(data)
    for i in range(update.step_n, stop):
        update.advance(x[i:i+1], y[i:i+1])


def rollback(directory, active):
    """Discard a candidate by rebuilding from the immutable, checked base."""
    torch.manual_seed(active.seed)
    return device.load_full(directory, active.seed, simd=active.kernels.backend,
                            dense=active.project.dense, continual=active.continual)[0]


def cycle(directory, stream, output, *, offset=0, seed=7, threads=4, simd="auto", dense=False):
    start = perf_counter()
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    data = read_training(directory, stream, offset)
    update, manifest = device.load_full(directory, seed, simd=simd, dense=dense)
    ready = perf_counter()
    train_steps(update, data)
    trained = perf_counter()
    digest = update_store.save(output, update, data)
    saved = perf_counter()
    restored, _ = device.load_full(directory, seed, simd=simd, dense=dense)
    update_store.restore(output, digest, restored, data)
    reloaded = perf_counter()
    state = update_store.fingerprint(restored)
    if state != update_store.fingerprint(update):
        raise ValueError("checkpoint reload changed training state")
    end = perf_counter()
    totals = {k: sum(row[k] for row in update.records)
              for k in ("forward_backward_s", "ns3_s", "row_s", "voting_s", "adam_install_s")}
    io = ready-start + reloaded-trained
    vote = totals["voting_s"]
    return dict(seed=seed, offset=offset, threads=threads, dense=dense,
                backend=update.kernels.backend, native_mm_layouts=len(update.kernels.verified),
                native_weight_grad_layouts=sum(key[0][1] == device.WIDTH
                                               for key in update.kernels.verified),
                fallback_layouts=len(update.kernels.disabled), flips=update.flips,
                base_packed_sha256=manifest["packed_sha256"],
                train_sha256=hashlib.sha256(data).hexdigest(), checkpoint_sha256=digest,
                checkpoint_bytes=Path(output).stat().st_size, state_sha256=state,
                steps=update.records, totals=totals, load_s=ready-start,
                updates_s=trained-ready, save_s=saved-trained, reload_s=reloaded-saved,
                verify_s=end-reloaded, training_s=trained-ready-vote, voting_s=vote,
                io_s=io, wall_s=end-start,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("stream", type=Path)
    parser.add_argument("output", type=Path, help="new S-W12 .npz snapshot")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--simd", default="auto", choices=["auto", "avx512", "avx2", "scalar", "neon"])
    parser.add_argument("--dense", action="store_true", help="use the full FP32 NS-3 control")
    print(json.dumps(cycle(**vars(parser.parse_args())), allow_nan=False))
