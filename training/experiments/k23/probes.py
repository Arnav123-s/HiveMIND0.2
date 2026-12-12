"""Full-width BiVote and real packed-engine probes, run in isolated processes."""
import ctypes
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np
import torch

from decision import FULL_STEPS, FULL_WARMUP
from model import PairedDown, memory, require, start, stock, update, verified_data
from sources import HERE, sha


def export(m, tr, root):
    """Keep stock weights and the tied embedding. Tag the mixer in the metadata."""
    from p3_engine import P3
    with (root / "packed.bin").open("wb") as f:
        for b in tr.bits:
            np.packbits(b.numpy()).tofile(f)
    bits = (root / "packed.bin").read_bytes()
    meta = dict(k23=isinstance(m.blocks[-1].fc2, PairedDown), n_layers=len(tr.bits), n_bits=8*len(bits), packed_bytes=len(bits),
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
    # Sample only at step boundaries, outside both timers. The idle worker
    # blocks on input and never polls glibc while its peer is being measured.
    info = ctypes.CDLL(None).mallinfo2
    info.restype = MallInfo
    peak = 0
    print("ready", flush=True)
    steps, forwards = [], []
    for i in range(FULL_WARMUP + FULL_STEPS):
        require(input() == "step", "out-of-order benchmark")
        w = train.next()
        x, y = w[:, :-1], w[:, 1:]
        before = time.perf_counter()
        update(m, tr, x, y, i / 768)
        steps.append(time.perf_counter() - before)
        with torch.no_grad():
            before = time.perf_counter()
            for _ in range(4):
                m(x[:1])
            forwards.append(time.perf_counter() - before)
        a = info()
        peak = max(peak, a.uordblks + a.hblkhd)
        print("done", flush=True)
    # Neither worker exports or runs further probes while the other is timed.
    require(input() == "export", "missing export barrier")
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
        # Re-evaluate the last projection with stock linear and an independent
        # stack-based mixer. Leave all weights, logits and earlier blocks fixed.
        layer = m.blocks[-1].fc2
        z = []
        hook = layer.register_forward_pre_hook(lambda _, args: z.append(args[0]))
        m(x)
        hook.remove()
        a, b = z[0].unflatten(-1, (2, 2*m.d)).unbind(-2)
        rotated = torch.stack((a+b, a-b), -2).flatten(-2) * (2**-0.5)
        direct = torch.nn.functional.linear(z[0], layer.weight)
        paired = torch.nn.functional.linear(rotated, layer.weight)
        require(not torch.equal(paired, direct) and
                torch.equal(layer(z[0]), paired if treatment else direct), "full mixer parity")
    dest = root / str(int(treatment))
    dest.mkdir()
    digest = export(m, tr, dest)
    return dict(treatment=treatment, ctx=x.size(1), batch=x.size(0), warmup=FULL_WARMUP,
                step_seconds=steps[FULL_WARMUP:], forward_seconds=forwards[FULL_WARMUP:],
                checkpoint_sha256=digest, exact_readout=True, exact_mixer=True, causal=True,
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
    root = Path(os.environ["K23_TEMP"])
    if sys.argv[1] == "compile":
        compile_engines(root)
    else:
        print(json.dumps(full(root, bool(int(sys.argv[1]))), allow_nan=False))
