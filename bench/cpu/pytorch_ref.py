#!/usr/bin/env python3
"""PyTorch reference forward, P3-family weight loader, and end-to-end parity/BPB driver
for the 85M binary model (dim=768, layers=12, heads=12, ctx=512, vocab=256, rotary).

Matches commit cb3909eaee8dd3aee69f972aab0ebeba32c65287 (training/experiments/train.py)
and HiveMIND_P3_5000steps.ipynb (results/speed/p3-run/).
"""
import argparse
import hashlib
import json
import math
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from checkpoint_inputs import (LEGACY_P3_SHA256, checked_sha256, directory_inputs,
                               read_manifest, resolve_packed_sha256, sha256_file)
from portable import ensure_standalone, executable_path

VOCAB = 256
CTX = 512
EXPECTED_P3_SHA256 = LEGACY_P3_SHA256


class QLinear(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(d_out, d_in))
        nn.init.normal_(self.weight, std=d_in ** -0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, None)


def rotary_tables(T: int, head_dim: int, device: torch.device, base: float = 10000.0):
    half = head_dim // 2
    inv = 1.0 / (base ** (torch.arange(half, device=device, dtype=torch.float32) / half))
    ang = torch.arange(T, device=device, dtype=torch.float32)[:, None] * inv[None, :]
    return ang.cos(), ang.sin()


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Block(nn.Module):
    def __init__(self, d: int, heads: int, rotary: bool):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.qkv = QLinear(d, 3 * d)
        self.proj = QLinear(d, d)
        self.fc1 = QLinear(d, 4 * d)
        self.fc2 = QLinear(4 * d, d)
        self.heads, self.d, self.rotary = heads, d, rotary

    def forward(self, x: torch.Tensor, rope=None) -> torch.Tensor:
        B, T, d = x.shape
        hd = d // self.heads
        qkv = self.qkv(self.ln1(x)).view(B, T, 3, self.heads, hd)
        q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
        if self.rotary:
            q, k = apply_rotary(q, *rope), apply_rotary(k, *rope)
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(h.transpose(1, 2).reshape(B, T, d))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class Tiny(nn.Module):
    """Exact cb3909e byte-level decoder architecture (84,934,656 binary linear weights)."""

    def __init__(self, layers: int = 12, dim: int = 768, heads: int | None = None,
                 rotary: bool = True, emb_std: float | None = None):
        super().__init__()
        heads = heads or max(4, dim // 64)
        self.ctx, self.rotary, self.d, self.heads = CTX, rotary, dim, heads
        self.tok = nn.Embedding(VOCAB, dim)
        nn.init.normal_(self.tok.weight, std=dim ** -0.5 if emb_std is None else emb_std)
        self.pos = None if rotary else nn.Embedding(CTX, dim)
        self.blocks = nn.ModuleList(Block(dim, heads, rotary) for _ in range(layers))
        self.lnf = nn.LayerNorm(dim)

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        if T > self.ctx:
            raise ValueError(f"sequence {T} longer than context {self.ctx}")
        h = self.tok(x)
        rope = rotary_tables(T, self.d // self.heads, x.device) if self.rotary else None
        if not self.rotary:
            h = h + self.pos(torch.arange(T, device=x.device)[None, :])
        for b in self.blocks:
            h = b(h, rope)
        return self.lnf(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(self.hidden(x), self.tok.weight)

    next_piece = forward

    def qlinears(self):
        return [m for m in self.modules() if isinstance(m, QLinear)]


def _load_shared_fp32(model: Tiny, path: Path) -> None:
    """Load every trained embedding/LayerNorm tensor without a seeded fallback."""
    names = ["tok.weight", "lnf.weight", "lnf.bias"] + [
        f"blocks.{i}.{ln}.{param}" for i in range(len(model.blocks))
        for ln in ("ln1", "ln2") for param in ("weight", "bias")
    ]
    shapes = model.state_dict()

    def install(state):
        missing = [name for name in names if name not in state]
        if missing:
            raise ValueError("Missing trained shared FP32 tensors: " + ", ".join(missing))
        shared = {}
        for name in names:
            value = state[name]
            if isinstance(value, np.ndarray):
                value = torch.from_numpy(value)
            if (not isinstance(value, torch.Tensor) or value.dtype != torch.float32
                    or value.shape != shapes[name].shape or not bool(value.isfinite().all())):
                raise ValueError(f"Invalid trained FP32 tensor {name}: expected finite {shapes[name].shape}")
            shared[name] = value.detach().cpu()
        # QLinear weights are installed from the packed bits and scales below.
        model.load_state_dict(shared, strict=False)

    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as state:
            install(state)
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if not isinstance(state, dict):
            raise ValueError("Shared checkpoint must be a state_dict mapping")
        install(state)


def load_p3_model(packed_path: Path, scales_path: Path, shared_ckpt: Path | None = None,
                  *, expected_packed_sha256: str = EXPECTED_P3_SHA256) -> Tiny:
    """Load packed projections and exact shared state from a P3-family export.

    Only the historical incomplete P3 export may use the old seeded shared
    state fallback. Regenerated exports such as P3b require the trained NPZ
    or state dict and an externally supplied expected packed digest.
    """
    expected_packed_sha256 = checked_sha256(expected_packed_sha256)

    raw = packed_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != expected_packed_sha256:
        raise ValueError(f"SHA-256 mismatch on {packed_path}: got {sha}, expected {expected_packed_sha256}")

    scales = json.loads(scales_path.read_text())
    if not isinstance(scales, dict) or scales.get("packed_sha256") != sha:
        raise ValueError("Scales packed_sha256 does not match the verified packed weights")
    if shared_ckpt is None and sha != EXPECTED_P3_SHA256:
        raise ValueError("Regenerated export requires trained shared FP32 tensors (.npz or .pt)")
    torch.manual_seed(0)
    model = Tiny(layers=12, dim=768, rotary=True)
    if shared_ckpt is not None:
        _load_shared_fp32(model, shared_ckpt)
    unpacked = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
    if len(unpacked) != scales["n_bits"]:
        raise ValueError(f"Unpacked bit count {len(unpacked)} != {scales['n_bits']}")

    offset = 0
    with torch.no_grad():
        qlinears = model.qlinears()
        if len(qlinears) != scales["n_layers"]:
            raise ValueError(f"QLinear count {len(qlinears)} != {scales['n_layers']}")
        for i, ql in enumerate(qlinears):
            rows, cols = scales[f"layer_{i}_shape"]
            n = rows * cols
            bits = torch.from_numpy(unpacked[offset : offset + n].reshape(rows, cols)).to(torch.float32)
            offset += n
            alpha = torch.tensor(scales[f"layer_{i}_alpha"], dtype=torch.float32)
            beta = torch.tensor(scales[f"layer_{i}_beta"], dtype=torch.float32)
            ql.weight.data.copy_(alpha[:, None] * bits + beta[:, None])
    model.eval()
    return model


def export_shared_fp32(model: Tiny, out_path: Path) -> None:
    with open(out_path, "wb") as f:
        f.write(b"HMP3SH01")
        f.write(struct.pack("<5I", VOCAB, model.d, len(model.blocks), model.heads, model.ctx))
        f.write(model.tok.weight.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())
        for blk in model.blocks:
            f.write(blk.ln1.weight.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())
            f.write(blk.ln1.bias.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())
            f.write(blk.ln2.weight.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())
            f.write(blk.ln2.bias.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())
        f.write(model.lnf.weight.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())
        f.write(model.lnf.bias.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())


def ensure_heldout_bytes(work_dir: Path, data_file: Path | None = None, *,
                         heldout_file: Path | None = None, expected_eval_sha256=None) -> Path:
    # A supplied export must take precedence over any cached/reconstructed data.
    if heldout_file is not None:
        if heldout_file.stat().st_size not in (256 * 512, 2 * 1024 * 1024):
            raise ValueError("Held file must contain 131072 scored bytes or the full 2 MiB eval tail")
        if expected_eval_sha256 is not None and sha256_file(heldout_file) != expected_eval_sha256:
            raise ValueError("Eval slice SHA-256 mismatch")
        return heldout_file

    held_path = work_dir / "held_256x512.u8"
    if expected_eval_sha256 is not None and (data_file is None or not data_file.is_file()):
        raise ValueError("Manifest requires the exact exported eval slice or original data file")
    if data_file is None and held_path.exists() and held_path.stat().st_size == 256 * 512:
        return held_path

    raw_stream_path = data_file if data_file is not None else (work_dir / "bytes.u8")
    if not raw_stream_path.exists():
        from datasets import load_dataset
        print("Streaming FineWeb-Edu sample-10BT (350 MiB, exact P3 GPU eval recipe)...", flush=True)
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        with open(raw_stream_path, "wb") as f:
            for ex in ds:
                f.write((ex["text"] + "\n").encode("utf-8"))
                if f.tell() >= 350 * 1024 * 1024:
                    break
        print(f"Streamed {raw_stream_path.stat().st_size} bytes to {raw_stream_path}", flush=True)

    stream = np.memmap(raw_stream_path, dtype=np.uint8, mode="r")
    train_end = len(stream) - 2 * 1024 * 1024
    if expected_eval_sha256 is not None:
        if train_end < 0 or hashlib.sha256(stream[train_end:].tobytes()).hexdigest() != expected_eval_sha256:
            raise ValueError("Eval slice SHA-256 mismatch in data file")
    held = np.asarray(stream[train_end : train_end + 256 * 512], dtype=np.uint8)
    held_path.write_bytes(held.tobytes())
    return held_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p3-dir", "--export-dir", type=Path, required=True,
                    help="Directory containing the p3/p3b export")
    ap.add_argument("--export-prefix", help="Select an export family if the directory contains several")
    ap.add_argument("--manifest", type=Path, help="Export summary JSON containing packed_sha256")
    ap.add_argument("--expected-packed-sha256", "--expected-sha256",
                    help="Expected packed file digest (defaults to original P3)")
    ap.add_argument("--shared", type=Path, help="Exact trained shared state (.npz or .pt)")
    ap.add_argument("--work-dir", type=Path, default=Path(tempfile.gettempdir()) / "hivemind_w2b_work")
    data = ap.add_mutually_exclusive_group()
    data.add_argument("--data-file", type=Path, default=None,
                      help="Optional pre-downloaded 367014333-byte FineWeb-Edu bytes.u8")
    data.add_argument("--heldout-file", type=Path, help="Exact first 131072 bytes or full 2 MiB eval tail")
    ap.add_argument("--bitplanes", type=int, default=16)
    ap.add_argument("--bpb-blocks", type=int, default=256)
    ap.add_argument("--bench-tokens", type=int, default=256)
    ap.add_argument("--skip-pytorch-bpb", action="store_true",
                    help="Skip full 256-block PyTorch FP32 BPB check (still runs 256-token PyTorch parity)")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    try:
        inputs = directory_inputs(args.p3_dir, args.export_prefix)
        manifest_path = args.manifest or inputs["manifest"]
        manifest = read_manifest(manifest_path)
        expected_sha = resolve_packed_sha256(args.expected_packed_sha256, manifest)
        shared_ckpt = args.shared or inputs["shared"]
        heldout_file = args.heldout_file or (inputs["heldout"] if args.data_file is None else None)
        if expected_sha != EXPECTED_P3_SHA256 and heldout_file is None and args.data_file is None:
            raise ValueError("Regenerated export requires its exact eval slice or original data file")
        if (expected_sha != EXPECTED_P3_SHA256 and args.data_file is not None
                and not args.data_file.is_file()):
            raise ValueError("Regenerated export requires an existing original data file; no reconstruction")
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    args.work_dir.mkdir(parents=True, exist_ok=True)
    packed_path = inputs["packed"]
    scales_path = inputs["scales"]

    model = load_p3_model(packed_path, scales_path, shared_ckpt,
                          expected_packed_sha256=expected_sha)
    shared_path = args.work_dir / f"{inputs['prefix']}_shared_fp32.bin"
    export_shared_fp32(model, shared_path)

    held_path = ensure_heldout_bytes(args.work_dir, args.data_file, heldout_file=heldout_file,
                                    expected_eval_sha256=manifest.get("eval_slice_sha256"))
    held = np.frombuffer(held_path.read_bytes(), dtype=np.uint8)
    if not 1 <= args.bpb_blocks <= len(held) // CTX or len(held) < 256:
        raise ValueError("Held file too short for requested --bpb-blocks")

    # 1. PyTorch 256-token teacher-forced reference
    ref_tf_path = args.work_dir / "ref_256_tf_logits.f32"
    with torch.no_grad():
        seq256 = torch.from_numpy(held[:256].astype(np.int64)).unsqueeze(0)
        tf_logits = model.next_piece(seq256)[0].cpu().numpy().astype(np.float32)
    tf_logits.tofile(ref_tf_path)

    # 2. PyTorch 256-token greedy rollout reference
    ref_gen_logits_path = args.work_dir / "ref_256_gen_logits.f32"
    ref_gen_tokens_path = args.work_dir / "ref_256_gen_tokens.u8"
    tokens = held[:16].astype(np.int64).tolist()
    gen_logits = []
    with torch.no_grad():
        for _ in range(256):
            x = torch.tensor([tokens], dtype=torch.int64)
            row = model.next_piece(x)[0, -1].cpu().numpy().astype(np.float32)
            gen_logits.append(row)
            tokens.append(int(row.argmax()))
    np.stack(gen_logits, axis=0).tofile(ref_gen_logits_path)
    np.array(tokens[16:], dtype=np.uint8).tofile(ref_gen_tokens_path)

    pytorch_bpb = None
    if not args.skip_pytorch_bpb:
        t0 = time.time()
        blks = held[: args.bpb_blocks * 512].reshape(args.bpb_blocks, 512).astype(np.int64)
        tot = 0.0
        with torch.no_grad():
            for s in range(0, args.bpb_blocks, 16):
                x = torch.from_numpy(blks[s : s + 16])
                lg = model.next_piece(x)
                tot += F.cross_entropy(
                    lg[:, :-1].reshape(-1, 256).float(),
                    x[:, 1:].reshape(-1),
                    reduction="sum",
                ).item()
        pytorch_bpb = tot / (args.bpb_blocks * 511 * math.log(2.0))
        print(f"PyTorch reference held-out BPB ({args.bpb_blocks} blocks): {pytorch_bpb:.6f} ({time.time()-t0:.1f}s)",
              flush=True)

    if sys.platform.startswith("linux"):
        subprocess.run(["make", "binary_engine"], cwd=Path(__file__).resolve().parent, check=True)
    else:
        ensure_standalone(Path(__file__).resolve().parents[2], require_engine=True)

    json_out = args.json_out or (args.work_dir / "engine_results.json")
    cmd = [
        str(executable_path("binary_engine")),
        "--self-test",
        "--parity",
        "--eval-bpb",
        "--bpb-blocks", str(args.bpb_blocks),
        "--bench",
        "--bench-tokens", str(args.bench_tokens),
        "--bitplanes", str(args.bitplanes),
        "--packed", str(packed_path),
        "--expected-packed-sha256", expected_sha,
        "--scales", str(scales_path),
        "--shared", str(shared_path),
        "--held", str(held_path),
        "--ref-tf", str(ref_tf_path),
        "--ref-gen-logits", str(ref_gen_logits_path),
        "--ref-gen-tokens", str(ref_gen_tokens_path),
        "--json-out", str(json_out),
    ]
    subprocess.run(cmd, check=True)

    rec = json.loads(json_out.read_text())
    rec["expected_packed_sha256"] = expected_sha
    rec["export_manifest"] = str(manifest_path) if manifest_path is not None else None
    rec["shared_checkpoint"] = str(shared_ckpt) if shared_ckpt is not None else None
    rec["eval_file_sha256"] = sha256_file(held_path)
    rec["gpu_reference_held_out_bpb"] = manifest.get("held_bpb_final")
    if pytorch_bpb is not None:
        rec["pytorch_reference_held_out_bpb"] = pytorch_bpb
        rec["bpb_abs_diff_vs_pytorch"] = abs(rec["held_out_bpb"] - pytorch_bpb)
    json_out.write_text(json.dumps(rec, indent=2) + "\n")


if __name__ == "__main__":
    main()
