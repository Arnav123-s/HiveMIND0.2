"""Full-width BiVote and real packed-engine probes, run in isolated processes."""
import ctypes
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time

import numpy as np
import torch

from model import memory, require, start, stock, update, verified_data
from sources import HERE, sha


def export(m, tr, root):
    """Export the actual input embedding and, only for treatment, a separate classifier."""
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
    if hasattr(m, "input_tok"):
        require(not torch.equal(m.input_tok.weight, m.tok.weight), "readout still tied")
        tensors["tok.weight"] = m.input_tok.weight.detach().numpy()
        m.tok.weight.detach().numpy().tofile(root / "head.bin")
    np.savez(root / "shared.npz", **tensors)
    with (root / "shared.bin").open("wb") as f:
        f.write(struct.pack("<8s5I", b"HMP3SH01", 256, 768, 12, 12, 512))
        for arr in tensors.values():
            arr.tofile(f)
    tok = torch.tensor([(37*i+11) % 256 for i in range(512)])[None, :]
    with torch.no_grad():
        m(tok).numpy().tofile(root / "logits.bin")
    return meta["packed_sha256"]


class MallInfo(ctypes.Structure):
    _fields_ = [(name, ctypes.c_size_t) for name in
                "arena ordblks smblks hblks hblkhd usmblks fsmblks uordblks fordblks keepcost".split()]


def full(root, treatment):
    raw = np.frombuffer(verified_data().streams["A"], np.uint8)
    train = stock.SequentialBatches(raw, 408005, 2, 512)
    m, tr = start(977, treatment, full=True)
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
    steps, forwards = [], []
    for i in range(6):
        w = train.next()
        x, y = w[:, :-1], w[:, 1:]
        require(input() == "step", "out-of-order benchmark")
        before = time.perf_counter()
        update(m, tr, x, y, i / 768)
        steps.append(time.perf_counter() - before)
        with torch.no_grad():
            before = time.perf_counter()
            for _ in range(4):
                m(x[:1])
            forwards.append(time.perf_counter() - before)
        print("done", flush=True)
    # Neither worker exports or runs further probes while the other is timed.
    require(input() == "export", "missing export barrier")
    stop.set()
    observer.join()
    with torch.no_grad():
        logits = m(x)
        hidden = m.hidden(x)
        independent = hidden @ m.tok.weight.T
        require(torch.equal(logits, independent) and torch.isfinite(logits).all(),
                "full-width readout")
        changed = x.clone()
        changed[0, 407:] ^= 255
        changed[1] ^= 255
        alt = m(changed)
        require(torch.equal(logits[0, :407], alt[0, :407]) and
                not torch.equal(logits[0, 407:], alt[0, 407:]), "full-width causality")
        if treatment:
            require(not torch.equal(logits, hidden @ m.input_tok.weight.T), "inactive classifier")
    dest = root / str(int(treatment))
    dest.mkdir()
    digest = export(m, tr, dest)
    return dict(treatment=treatment, ctx=x.size(1), batch=x.size(0), warmup=2,
                step_seconds=steps[2:], forward_seconds=forwards[2:],
                checkpoint_sha256=digest, exact_readout=True, causal=True,
                head_sha256=sha(m.tok.weight.detach().numpy().tobytes()),
                allocator_sample_peak=peak, **memory())


def compile_engines(root):
    cpp = root / "cpp"
    cxx = ["g++", "-O3", "-std=c++17", "-fopenmp"]
    subprocess.run(cxx + ["-fPIC", "-shared", "hm_cpu.cpp", "-o", "libhm_cpu.so"],
                   cwd=root / "python", check=True)
    subprocess.run(cxx + ["-mavx512f", "-mavx512vpopcntdq", "-c", "kernel.cpp"],
                   cwd=cpp, check=True)
    subprocess.run(cxx + ["-I.", "engine.cpp", "kernel_scalar.cpp", "kernel.o",
                          HERE / "decode.cpp", "-o", root / "decode"], cwd=cpp, check=True)


if __name__ == "__main__":
    root = Path(os.environ["K18_TEMP"])
    if sys.argv[1] == "compile":
        compile_engines(root)
    else:
        print(json.dumps(full(root, bool(int(sys.argv[1]))), allow_nan=False))
