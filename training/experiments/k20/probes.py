"""Full-width BiVote and real packed-engine probes, run in isolated processes."""
import ctypes
import json
import os
from pathlib import Path
import struct
import threading
import time

import numpy as np
import torch

from model import data, memory, require, start, update
from sources import HERE, sha


def export(m, tr, root):
    """One actual six-update control checkpoint, consumed by both engines."""
    from p3_engine import P3
    with (root / "packed.bin").open("wb") as f:
        for b in tr.bits:
            np.packbits(b.numpy()).tofile(f)
    bits = (root / "packed.bin").read_bytes()
    meta = dict(n_layers=len(tr.bits), n_bits=8*len(bits), packed_bytes=len(bits),
                n_scale_values=2*sum(len(a) for a in tr.alpha), all_scales_finite=True,
                bitorder="big", packed_sha256=sha(bits))
    for i, b in enumerate(tr.bits):
        for k, v in (("shape", list(b.shape)), ("alpha", tr.alpha[i].tolist()),
                     ("beta", tr.beta[i].tolist())):
            meta[f"layer_{i}_{k}"] = v
    (root / "scales.json").write_text(json.dumps(meta, allow_nan=False))
    tensors = {name: m.state_dict()[name].numpy() for name in P3.shared_shapes}
    np.savez(root / "shared.npz", **tensors)
    with (root / "shared.bin").open("wb") as f:
        f.write(struct.pack("<8s5I", b"HMP3SH01", 256, 768, 12, 12, 512))
        for arr in tensors.values():
            arr.tofile(f)
    return meta["packed_sha256"]


class MallInfo(ctypes.Structure):
    _fields_ = [(name, ctypes.c_size_t) for name in
                "arena ordblks smblks hblks hblkhd usmblks fsmblks uordblks fordblks keepcost".split()]


def full(root, treatment):
    train, _ = data()
    m, tr = start(101, treatment, full=True)
    # Sample glibc live heap + mmaps separately from the OS high-water mark.
    info = ctypes.CDLL(None).mallinfo2
    info.restype = MallInfo
    stop = threading.Event()
    peak = 0

    def sample():
        nonlocal peak
        while not stop.is_set():
            a = info()
            peak = max(peak, a.uordblks + a.hblkhd)
            stop.wait(.005)

    observer = threading.Thread(target=sample, daemon=True)
    observer.start()
    print("ready", flush=True)
    train_s, forward_s = [], []
    for i in range(6):  # two warm steps, four balanced timed steps
        w = train["A"].next()
        x, y = w[:, :-1], w[:, 1:]
        require(input() == "step", "out-of-order benchmark")
        before = time.perf_counter()
        update(m, tr, x, y, i / 768)
        train_s.append(time.perf_counter() - before)
        print("done", flush=True)
    # Keep forwards independent of the duration and heat of an adjacent
    # training step. Matched calls use identical training-only input rows.
    with torch.no_grad():
        for _ in range(34):
            tokens = train["A"].next()[:1, :-1]
            require(input() == "forward", "out-of-order forward")
            before = time.perf_counter()
            logit = m(tokens)
            forward_s.append(time.perf_counter() - before)
            require(torch.isfinite(logit).all(), "nonfinite full-width logits")
            print("done", flush=True)
    # Neither export nor teardown may contend with the other arm's final step.
    require(input() == "finish", "missing export barrier")
    stop.set()
    observer.join()
    out = dict(treatment=treatment, train_s=train_s, forward_s=forward_s,
               allocator_sample_peak=peak, **memory())
    if not treatment:
        # The same actual checkpoint through dense, packed A and packed B,
        # both off and on. Include a long-distance repeat in the decode tail.
        from suffix import apply, reference
        tok = x[:1].clone()
        tok[0, 480:] = tok[0, 64:96]
        tok.byte().numpy().tofile(root / "tokens.bin")
        out["checkpoint_sha256"] = export(m, tr, root)
        with torch.no_grad():
            plain = m(tok)
            actual = apply(tok, plain.clone())
            require(torch.equal(actual, reference(tok, plain.clone())), "full width operator")
            require(not torch.equal(actual[:, 480:], plain[:, 480:]), "inactive fixture")
            plain.numpy().tofile(root / "torch0.bin")
            actual.numpy().tofile(root / "torch1.bin")
            future = tok.clone()
            future[:, 496:] ^= 255
            changed = apply(future, m(future))
            require(torch.equal(changed[:, :496], actual[:, :496]), "full width causality")
    return out


if __name__ == "__main__":
    import sys
    root = Path(os.environ["K20_TEMP"])
    print(json.dumps(full(root, bool(int(sys.argv[1]))), allow_nan=False))
