#!/usr/bin/env python3
"""PyTorch reference forward, P3 weight loader, and end-to-end parity/BPB driver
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
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 256
CTX = 512
EXPECTED_P3_SHA256 = "a6c84d2aab6c638c1f73d3a850466e259415996d91229e8fcf2391790e4f282f"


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


def load_p3_model(packed_path: Path, scales_path: Path, shared_ckpt: Path | None = None) -> Tiny:
    """Reconstruct PyTorch reference model from p3_packed_weights.bin + p3_scales.json.

    Note on P3 saved artifacts:
    - Per-row beta offsets live inside p3_scales.json under `layer_{0..47}_beta`
      alongside `layer_{0..47}_alpha` (165,888 total values across 48 QLinear layers).
    - P3's export cell saved only the 48 QLinear binary matrices + alpha/beta and did
      not save a separate state_dict for the non-binary shared FP32 parameters
      (`tok.weight` [256, 768] and 25 LayerNorms = 235,008 params). Unless `shared_ckpt`
      is provided, those stay at P3's deterministic `torch.manual_seed(0)` init.
    """
    torch.manual_seed(0)
    model = Tiny(layers=12, dim=768, rotary=True)
    if shared_ckpt is not None:
        sd = torch.load(shared_ckpt, map_location="cpu")
        model.load_state_dict(sd, strict=False)

    raw = packed_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != EXPECTED_P3_SHA256:
        raise ValueError(f"SHA-256 mismatch on {packed_path}: got {sha}, expected {EXPECTED_P3_SHA256}")

    scales = json.loads(scales_path.read_text())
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


def ensure_heldout_bytes(work_dir: Path, data_file: Path | None = None) -> Path:
    held_path = work_dir / "held_256x512.u8"
    if held_path.exists() and held_path.stat().st_size == 256 * 512:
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
    held = np.asarray(stream[train_end : train_end + 256 * 512], dtype=np.uint8)
    held_path.write_bytes(held.tobytes())
    return held_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p3-dir", type=Path, required=True,
                    help="Directory containing p3_packed_weights.bin and p3_scales.json")
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/hivemind_w2b_work"))
    ap.add_argument("--data-file", type=Path, default=None,
                    help="Optional pre-downloaded 367014333-byte FineWeb-Edu bytes.u8")
    ap.add_argument("--bitplanes", type=int, default=16)
    ap.add_argument("--bpb-blocks", type=int, default=256)
    ap.add_argument("--bench-tokens", type=int, default=256)
    ap.add_argument("--skip-pytorch-bpb", action="store_true",
                    help="Skip full 256-block PyTorch FP32 BPB check (still runs 256-token PyTorch parity)")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    packed_path = args.p3_dir / "p3_packed_weights.bin"
    scales_path = args.p3_dir / "p3_scales.json"

    model = load_p3_model(packed_path, scales_path)
    shared_path = args.work_dir / "p3_shared_fp32.bin"
    export_shared_fp32(model, shared_path)

    held_path = ensure_heldout_bytes(args.work_dir, args.data_file)
    held = np.frombuffer(held_path.read_bytes(), dtype=np.uint8)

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

    here = Path(__file__).resolve().parent
    subprocess.run(["make", "binary_engine"], cwd=here, check=True)

    json_out = args.json_out or (args.work_dir / "engine_results.json")
    cmd = [
        str(here / "binary_engine"),
        "--self-test",
        "--parity",
        "--eval-bpb",
        "--bpb-blocks", str(args.bpb_blocks),
        "--bench",
        "--bench-tokens", str(args.bench_tokens),
        "--bitplanes", str(args.bitplanes),
        "--packed", str(packed_path),
        "--scales", str(scales_path),
        "--shared", str(shared_path),
        "--held", str(held_path),
        "--ref-tf", str(ref_tf_path),
        "--ref-gen-logits", str(ref_gen_logits_path),
        "--ref-gen-tokens", str(ref_gen_tokens_path),
        "--json-out", str(json_out),
    ]
    subprocess.run(cmd, check=True)

    if pytorch_bpb is not None:
        rec = json.loads(json_out.read_text())
        rec["pytorch_reference_held_out_bpb"] = pytorch_bpb
        rec["bpb_abs_diff_vs_pytorch"] = abs(rec["held_out_bpb"] - pytorch_bpb)
        json_out.write_text(json.dumps(rec, indent=2) + "\n")


if __name__ == "__main__":
    main()
