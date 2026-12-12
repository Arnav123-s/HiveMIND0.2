"""Full-width BiVote and real packed-engine probes, run in isolated processes."""
import ctypes
import json
import os
from pathlib import Path
import struct
import subprocess
import threading
import time

import numpy as np
import torch

from model import data, memory, require, rotary_tables, start, update
from sources import HERE, sha


def export(m, tr, root):
    """One actual five-update control checkpoint, consumed by both engines."""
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
    # The scalar engine imports FP32 tables rather than regenerating them
    # with a potentially different libm. These are independent of the weights.
    torch.stack(rotary_tables(512, 64)).numpy().tofile(root / "rope.bin")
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
    seconds = []
    for i in range(5):
        w = train["A"].next()
        x, y = w[:, :-1], w[:, 1:]
        require(input() == "step", "out-of-order benchmark")
        before = time.perf_counter()
        update(m, tr, x, y, i / 768)
        seconds.append(time.perf_counter() - before)
        print("done", flush=True)
    stop.set()
    observer.join()
    out = dict(treatment=treatment, step_seconds=seconds, allocator_sample_peak=peak, **memory())
    if not treatment:
        out["checkpoint_sha256"] = export(m, tr, root)
    return out


def compile_engines(root):
    cpp = root / "cpp"
    cxx = ["g++", "-O3", "-std=c++17", "-fopenmp"]
    subprocess.run(cxx + ["-fPIC", "-shared", "hm_cpu.cpp", "-o", "libhm_cpu.so"],
                   cwd=root / "python", check=True)
    subprocess.run(cxx + ["-mavx512f", "-mavx512vpopcntdq", "-c", "kernel.cpp"],
                   cwd=cpp, check=True)
    subprocess.run(cxx + ["-I.", "engine.cpp", "kernel_scalar.cpp", "kernel.o",
                          HERE / "decode.cpp", "-o", root / "decode"], cwd=cpp, check=True)


def exact(a, b):
    return torch.equal(a.view(torch.int32), b.view(torch.int32))


def cached(net, tok, length):
    prefix, cache = net._forward(tok[:, :length], make_cache=True)
    logits = [prefix]
    for j in range(length, tok.size(1)):
        step, cache = net._forward(tok[:, j:j+1], cache, make_cache=True)
        logits.append(step)
    return torch.cat(logits, 1), cache


@torch.inference_mode()
def python_engine(root, digest):
    from p3_engine import P3Model
    tok = torch.tensor([(37*i+11) % 256 for i in range(64)])[None, :]
    sidecar = (root / "rope.bin").read_bytes()
    tables = torch.from_numpy(np.frombuffer(sidecar, dtype="<f4").copy()).view(2, 512, 32)

    def from_export(length, hd, offset=0):
        require(hd == 64 and offset + length <= 512, "bad rotary slice")
        return tables[:, offset:offset+length].unbind(0)

    # Independently evaluate the registered angular frequencies for all rows.
    phase = torch.arange(512, dtype=torch.float32)[:, None] * (
        2.5 / torch.pow(64., torch.arange(32, dtype=torch.float32) / 32))
    require(exact(tables, torch.stack((phase.cos(), phase.sin()))), "wrong table export")
    for t in range(512):
        require(exact(tables[:, t:t+1], torch.stack(rotary_tables(1, 64, offset=t))),
                "rotary offset differs from full table")

    with P3Model(root / "packed.bin", root / "scales.json", root / "shared.npz",
                 expected_packed_sha256=digest) as net:
        result = dict(backend=net.actual_backend, rope_sha256=sha(sidecar))
        control, _ = net._forward(tok)
        net.rotary_tables = rotary_tables
        ref, _ = net._forward(tok)
        require(torch.isfinite(ref).all() and exact(ref[:, 0], control[:, 0]), "bad first logit")
        require(not exact(ref[:, 1:], control[:, 1:]), "inactive engine A")
        future = tok.clone()
        future[:, 32:] ^= 255
        changed, _ = net._forward(future)
        require(exact(ref[:, :32], changed[:, :32]), "future leaked into prefix")
        for length in (40, 1):
            net.rotary_tables = rotary_tables
            logits, cache = cached(net, tok, length)
            net.rotary_tables = from_export
            replay, restored = cached(net, tok, length)
            require(exact(replay, logits), "export changed cached logits")
            for lhs, rhs in zip(cache, restored, strict=True):
                require(all(exact(a, b) for a, b in zip(lhs, rhs, strict=True)), "KV mismatch")
            # As in K15, the native full and incremental FP32 kernels use
            # different reduction shapes. Keep this diagnostic separate.
            result[f"max_error_L{length}"] = (ref - logits).abs().max().item()
        rebuilt, _ = net._forward(tok, make_cache=True)
        require(exact(rebuilt, ref), "full export parity or reset failed")
        return dict(result, exact_cache=True, causal=True)


if __name__ == "__main__":
    import sys
    root = Path(os.environ["K17_TEMP"])
    if sys.argv[1] == "full":
        result = full(root, bool(int(sys.argv[2])))
    else:
        result = python_engine(root, sys.argv[2])
    print(json.dumps(result, allow_nan=False))
