"""Independent packed Engine B check. A temporary build, no v1 runtime edits."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
CPU = HERE.parents[2] / "bench" / "cpu"
ENGINE_SHA = "c99b408f3eacbac24e3c2ee6fef63658b14c88b102b75b8a8f6998e99652bf08"
FILES = ("body.bin", "scales.json", "shared.bin", "head.bin", "row.bin", "dense.bin")


def hashes(root):
    return {f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in FILES}


def export(path, model, trainer, row):
    """Export the same trained 49 projections and one training-only reference."""
    import torch
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if (any(path.iterdir()) or row.shape != (513,) or len(trainer.bits) != 49
            or model.d != 768 or model.span is not None or trainer.model is not model):
        raise ValueError("expected empty directory, full-width treatment and one training row")
    meta = {}
    with (path / "body.bin").open("wb") as body, (path / "head.bin").open("wb") as head:
        for i, bits in enumerate(trainer.bits):
            a, b = trainer.alpha[i].detach().numpy(), trainer.beta[i].detach().numpy()
            np.packbits(bits.numpy(), bitorder="big").tofile(body if i < 48 else head)
            if i == 48:
                a.tofile(head)
                b.tofile(head)
            else:
                meta[f"layer_{i}_shape"] = list(bits.shape)
                meta[f"layer_{i}_alpha"] = a.tolist()
                meta[f"layer_{i}_beta"] = b.tolist()
    meta["packed_sha256"] = hashlib.sha256((path / "body.bin").read_bytes()).hexdigest()
    (path / "scales.json").write_text(json.dumps(meta, allow_nan=False))
    with (path / "shared.bin").open("wb") as fp:
        fp.write(struct.pack("<8s5I", b"HMP3SH01", 256, 768, 12, 12, 512))
        model.tok.weight.detach().numpy().tofile(fp)
        for ln in [ln for block in model.blocks for ln in (block.ln1, block.ln2)] + [model.lnf]:
            ln.weight.detach().numpy().tofile(fp)
            ln.bias.detach().numpy().tofile(fp)
    row.numpy().astype(np.uint8).tofile(path / "row.bin")
    with torch.no_grad():
        model(row[None, :512]).numpy().tofile(path / "dense.bin")
    result = hashes(path)
    (path / "hashes.json").write_text(json.dumps(result))
    return result


def _build(folder):
    # Build against an isolated copy of W13 with a test-only friend for the
    # packed projection, and two hooks before the final block's first LayerNorm.
    source = (CPU / "engine.cpp").read_bytes()
    if hashlib.sha256(source).hexdigest() != ENGINE_SHA:
        raise ValueError("unexpected Engine B source")
    code = source.decode()
    for size, call in (("1", "inject(token, pos, ws_h_.data());"),
                       ("seq_len", "for (std::size_t t=0; t<seq_len; ++t) "
                        "inject(tokens[t], t, ws_h_.data() + t*d);")):
        anchor = f"layernorm_forward(blk.ln1, ws_h_.data(), {size}, ws_ln_.data());"
        if code.count(anchor) != 1:
            raise ValueError("nonunique layer hook")
        code = code.replace(anchor, f"if (l + 1 == cfg_.layers) {{ {call} }}\n        " + anchor)
    (folder / "engine_probe.inc").write_text(code)
    header = (CPU / "engine.h").read_text()
    (folder / "engine.h").write_text(header.replace("friend class LastBlockOverlay;",
                                                   "friend class Probe;"))
    binary = folder / "probe"
    subprocess.run(["g++", "-O3", "-std=c++17", "-ffp-contract=off", "-fno-fast-math",
                    "-fopenmp", "-DHM_SCALAR_ONLY", "-I", folder, "-I", CPU, HERE / "packed.cpp",
                    CPU / "kernel.cpp", CPU / "kernel_scalar.cpp", CPU / "device_plan.cpp",
                    "-o", binary], check=True)
    return binary


def _compare(folder):
    labels = np.fromfile(folder / "row.bin", np.uint8)[1:]
    if len(labels) != 512:
        raise ValueError("expected one 513-byte row")

    def score(name):
        z = np.fromfile(folder / name, "<f4").reshape(512, 256)
        if not np.isfinite(z).all():
            raise FloatingPointError("nonfinite logits")
        # Match the v1 NLL recipe, FP32 differences, FP64 exp and log.
        shifted = (z - z.max(axis=1, keepdims=True)).astype(np.float64)
        log_z = np.log(np.exp(shifted).sum(axis=1))
        return z, float(np.mean(log_z - shifted[np.arange(512), labels]) / np.log(2))

    dense, a = score("dense.bin")
    native, b = score("native.bin")
    err = float(abs(dense - native).max())
    if err > .05 or abs(a - b) > .0005:
        raise ValueError(f"serving vs dense error {err}, bpb gap {abs(a - b)}")
    return dict(max_abs_logit=err, dense_bpb=a, scalar_bpb=b, gap_bpb=abs(a - b),
                argmax_matches=int((dense.argmax(1) == native.argmax(1)).sum()),
                native_sha256=hashlib.sha256((folder / "native.bin").read_bytes()).hexdigest())


def verify(path):
    """Build and execute the independent scalar CPU reader on a local probe export."""
    root = Path(path)
    digests = json.loads((root / "hashes.json").read_text())
    with tempfile.TemporaryDirectory(prefix="k20b-native-") as tmp:
        folder = Path(tmp)
        for name in FILES:
            (folder / name).write_bytes((root / name).read_bytes())
        if hashes(folder) != digests:
            raise ValueError("packed fixture hash mismatch")
        binary = _build(folder)
        result = subprocess.run([binary], cwd=folder, stdout=subprocess.PIPE,
                                check=True, timeout=600)
        stats = json.loads(result.stdout)
        if not 0 < stats["peak_bytes"] < 2_000_000_000 or stats["bit_exact_rows"] != 512:
            raise ValueError("native memory or parity failure")
        return dict(backend="Engine B scalar", bitplanes=16, threads=1, hashes=digests,
                    **stats, **_compare(folder))


if __name__ == "__main__":
    import sys
    print(json.dumps(verify(sys.argv[1]), indent=2, allow_nan=False))
