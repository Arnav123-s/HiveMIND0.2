"""HMT2 — pre-packed mmap weight file for ternary trunks.

Format
------
  Offset    Size       Field
  0         4          Magic b"HMT2"
  4         4          Version uint32 LE = 1
  8         4          JSON header length uint32 LE (bytes, before padding)
  12        4          Reserved uint32 LE = 0
  16        json_len   UTF-8 JSON index (see below)
  16+json_len  pad     Zero-padding to next 64-byte boundary
  data_start  ...      Tensor data: each tensor's codes then scales,
                       each region starting on a 64-byte boundary

Tensor coding
-------------
  q = w + 1   maps weights {-1, 0, +1} → codes {0, 1, 2}.
  Code 3 is illegal; its presence signals file corruption.
  Four codes packed LSB-first into one uint8 byte:
    byte[j] = code[4j] | (code[4j+1] << 2) | (code[4j+2] << 4) | (code[4j+3] << 6)
  Codes array shape: (out_features, in_features // 4)  dtype uint8
  Scales array shape: (out_features, in_features // 128)  dtype float32

Storage
-------
  128 weights × 2 bits = 32 bytes of codes
  + 1 × 4 bytes of float32 scale = 36 bytes per 128-weight group
  = 36 / 128 = 0.28125 bytes/weight

JSON index (the "tensors" field is an ordered list so load can seek once):
  {
    "v": 1, "group": 128, "scale_dtype": "f32",
    "source_revision": "<sha>",          // empty string if unknown
    "quarantine_manifest_sha256": "<sha>", // empty string if not checked
    "tensors": [
      {"name": "...", "shape": [out, in],
       "codes_offset": <int>, "codes_nbytes": <int>,
       "scales_offset": <int>, "scales_nbytes": <int>}
    ]
  }

Usage
-----
  # convert from a safetensors directory
  from training.hmt2 import convert, Hmt2File, parity_check
  convert(src_dir, "trunk.hmt2", source_revision="71f3b5baad9042e785bca254e0190cbebb7de60f")

  # open and read mmap-backed tensors (no RAM copy)
  with Hmt2File("trunk.hmt2") as f:
      codes, scales = f.tensor("model.layers.0.self_attn.q_proj.weight")

  # parity gate: max relative error across all groups must be < 2e-3
  passed, worst = parity_check(src_dir, "trunk.hmt2")
"""
import hashlib
import json
import mmap
import struct
import time
from pathlib import Path

import numpy as np
import torch

GROUP = 128
MAGIC = b"HMT2"
VERSION = 1
ALIGN = 64
SCALE_DTYPE = np.float32
PARITY_GATE = 2e-3  # R1 gate: max relative error per group

_HEADER_FIXED = 16  # magic + version + json_len + reserved


# ---------------------------------------------------------------------------
# Low-level packing / unpacking
# ---------------------------------------------------------------------------

def pack_int8(codes_int8: torch.Tensor) -> torch.Tensor:
    """int8 codes (-1,0,1) → uint8 packed (4 trits/byte, LSB-first). q = c+1."""
    c = codes_int8.reshape(*codes_int8.shape[:-1], codes_int8.shape[-1] // 4, 4)
    q = c.to(torch.int32) + 1  # → {0,1,2}
    return (q[..., 0] | (q[..., 1] << 2) | (q[..., 2] << 4) | (q[..., 3] << 6)).to(torch.uint8)


def unpack_uint8(codes_uint8: torch.Tensor) -> torch.Tensor:
    """Inverse of pack_int8. Returns int8 (-1,0,1)."""
    out = torch.stack([(codes_uint8 >> shift) & 3 for shift in (0, 2, 4, 6)], dim=-1)
    return out.flatten(-2).to(torch.int32).sub_(1).to(torch.int8)


def pack_float(w: torch.Tensor):
    """Float weights → (uint8 codes, float32 scales, worst_rel_error).

    Quantises w to ternary in groups of GROUP, then packs codes LSB-first.
    Returns:
      codes_uint8  shape (out, in // 4)
      scales_f32   shape (out, in // GROUP)  dtype float32
      worst        float — max |q*s - w| / s over all groups
    """
    out, inp = w.shape
    if inp % GROUP:
        raise ValueError(f"in_features={inp} is not a multiple of GROUP={GROUP}")
    w = w.float()
    g = w.view(out, inp // GROUP, GROUP)
    s = g.abs().amax(-1, keepdim=True).clamp(min=1e-12)
    c = (g / s).round().clamp(-1, 1).to(torch.int8)
    worst = ((c.float() * s - g).abs().amax(-1) / s.squeeze(-1)).max().item()
    codes_packed = pack_int8(c.reshape(out, inp))
    scales_f32 = s.squeeze(-1).squeeze(-1).view(out, inp // GROUP)
    return codes_packed, scales_f32, worst


def codes_from_existing(codes_int8_or_uint8: torch.Tensor, scale_bf16: torch.Tensor):
    """Convert from the in-memory ternary_base format to .hmt2 tensors.

    Returns (codes_uint8, scales_f32) without re-quantising.
    """
    if codes_int8_or_uint8.dtype == torch.int8:
        codes_packed = pack_int8(codes_int8_or_uint8)
    else:
        codes_packed = codes_int8_or_uint8  # already packed uint8
    scales_f32 = scale_bf16.float()
    return codes_packed, scales_f32


# ---------------------------------------------------------------------------
# File writing
# ---------------------------------------------------------------------------

def _align(n: int, boundary: int = ALIGN) -> int:
    return (n + boundary - 1) & ~(boundary - 1)


def write(tensors: list[tuple[str, tuple, torch.Tensor, torch.Tensor]],
          path: str | Path,
          source_revision: str = "",
          quarantine_manifest_sha: str = "") -> None:
    """Write a .hmt2 file.

    Args:
        tensors: list of (name, (out, in), codes_uint8, scales_f32) tuples.
        path:    output file path.
        source_revision: HF commit SHA or empty string.
        quarantine_manifest_sha: SHA256 of the quarantine manifest or empty.
    """
    path = Path(path)

    # First pass: compute all offsets
    index_entries = []
    data_offset = 0
    for name, shape, codes, scales in tensors:
        c_nb = int(codes.numel())   # bytes (uint8)
        s_nb = int(scales.numel() * 4)  # bytes (float32)
        index_entries.append({
            "name": name,
            "shape": list(shape),
            "codes_offset": data_offset,
            "codes_nbytes": c_nb,
            "scales_offset": _align(data_offset + c_nb),
            "scales_nbytes": s_nb,
        })
        data_offset = _align(_align(data_offset + c_nb) + s_nb)

    header_json = json.dumps({
        "v": VERSION,
        "group": GROUP,
        "scale_dtype": "f32",
        "source_revision": source_revision,
        "quarantine_manifest_sha256": quarantine_manifest_sha,
        "tensors": index_entries,
    }, separators=(",", ":")).encode()

    json_len = len(header_json)
    data_start = _align(_HEADER_FIXED + json_len)

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<III", VERSION, json_len, 0))
        f.write(header_json)
        # Pad to data_start
        pad = data_start - (_HEADER_FIXED + json_len)
        f.write(b"\x00" * pad)

        # Data section
        for entry, (_, _, codes, scales) in zip(index_entries, tensors):
            pos = f.tell() - data_start
            assert pos == entry["codes_offset"], f"offset mismatch for {entry['name']}"
            f.write(codes.contiguous().numpy().tobytes())
            # Pad to scales_offset
            cur = f.tell() - data_start
            pad2 = entry["scales_offset"] - cur
            f.write(b"\x00" * pad2)
            f.write(scales.contiguous().float().numpy().tobytes())
            # Pad to next 64-byte boundary
            cur2 = f.tell() - data_start
            next_align = _align(cur2)
            f.write(b"\x00" * (next_align - cur2))


# ---------------------------------------------------------------------------
# mmap loader
# ---------------------------------------------------------------------------

class Hmt2File:
    """Memory-mapped .hmt2 reader.  No full unpack into RAM.

    Usage::

        with Hmt2File("trunk.hmt2") as f:
            codes, scales = f.tensor("model.layers.0.self_attn.q_proj.weight")
            # codes: np.memmap uint8, shape (out, in//4)   — read-only mmap
            # scales: np.memmap float32, shape (out, in//128)

    Each tensor() call returns np.memmap objects that keep their own handle via
    Python refcounting; they remain valid after the Hmt2File context exits.
    The context manager is used only to parse the header; it holds no handle of
    its own after open().
    """

    def __init__(self, path: str | Path):
        self._path = Path(path)
        self._index: dict[str, dict] = {}
        self._data_start: int = 0
        self._meta: dict = {}

    def open(self) -> "Hmt2File":
        self._parse_header()
        return self

    def close(self) -> None:
        pass  # np.memmap objects manage their own handles

    def __enter__(self) -> "Hmt2File":
        return self.open()

    def __exit__(self, *_) -> None:
        self.close()

    def _parse_header(self) -> None:
        raw = self._path.read_bytes()
        if raw[:4] != MAGIC:
            raise ValueError(f"not an .hmt2 file: magic={raw[:4]!r}")
        ver, json_len, _reserved = struct.unpack_from("<III", raw, 4)
        if ver != VERSION:
            raise ValueError(f"unsupported .hmt2 version {ver}")
        json_bytes = raw[_HEADER_FIXED: _HEADER_FIXED + json_len]
        meta = json.loads(json_bytes)
        self._meta = meta
        self._data_start = _align(_HEADER_FIXED + json_len)
        for entry in meta["tensors"]:
            self._index[entry["name"]] = entry

    @property
    def meta(self) -> dict:
        return self._meta

    @property
    def names(self) -> list[str]:
        return [e["name"] for e in self._meta["tensors"]]

    def tensor(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Return (codes_uint8, scales_f32) as np.memmap arrays.

        Each array is a read-only memory-mapped view of the file.
        No data is copied into RAM.
        """
        entry = self._index[name]
        shape = entry["shape"]
        out, inp = shape[0], shape[1]

        codes_off = self._data_start + entry["codes_offset"]
        codes = np.memmap(self._path, dtype=np.uint8, mode="r",
                          offset=codes_off, shape=(out, inp // 4))

        scales_off = self._data_start + entry["scales_offset"]
        scales = np.memmap(self._path, dtype=np.float32, mode="r",
                           offset=scales_off, shape=(out, inp // GROUP))
        return codes, scales

    def tensor_torch(self, name: str, dtype=torch.bfloat16) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (codes_uint8, scales) as PyTorch tensors (copy from mmap)."""
        codes_np, scales_np = self.tensor(name)
        codes_t = torch.from_numpy(np.array(codes_np))
        scales_t = torch.from_numpy(np.array(scales_np)).to(dtype)
        return codes_t, scales_t

    def nbytes(self) -> int:
        return self._path.stat().st_size


# ---------------------------------------------------------------------------
# Converter: safetensors directory → .hmt2
# ---------------------------------------------------------------------------

def _quarantine_sha(quarantine_path: str | Path | None) -> str:
    if quarantine_path is None:
        return ""
    p = Path(quarantine_path)
    if not p.exists():
        return ""
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _tensor_names_from_dir(src: Path) -> tuple[dict, callable]:
    """Return (weight_map, reader_fn) for a safetensors model directory."""
    from safetensors import safe_open  # type: ignore

    index_file = src / "model.safetensors.index.json"
    if index_file.exists():
        weight_map = json.loads(index_file.read_text())["weight_map"]
    else:
        weight_map = None  # single-shard

    _cache: dict = {}

    def get_tensor(name: str) -> torch.Tensor:
        fname = weight_map[name] if weight_map else "model.safetensors"
        if fname not in _cache:
            _cache.clear()  # one shard open at a time
            _cache[fname] = safe_open(str(src / fname), framework="pt", device="cpu")
        return _cache[fname].get_tensor(name)

    def all_names() -> list[str]:
        if weight_map:
            return list(weight_map.keys())
        from safetensors import safe_open as _so
        with _so(str(src / "model.safetensors"), framework="pt", device="cpu") as f:
            return f.keys()

    return all_names, get_tensor


def convert(src: str | Path,
            out: str | Path,
            source_revision: str = "",
            quarantine_path: str | Path | None = None,
            log=print) -> dict:
    """Convert a safetensors model directory to .hmt2.

    Packs every 2-D weight matrix; non-matrix tensors (norms, biases) are
    skipped (they are small and not ternary).

    Returns a dict with keys: tensors_packed, worst_error, bytes_written.
    """
    src = Path(src)
    out = Path(out)

    all_names, get_tensor = _tensor_names_from_dir(src)

    packed: list[tuple[str, tuple, torch.Tensor, torch.Tensor]] = []
    worst = 0.0
    t0 = time.time()

    for name in all_names():
        t = get_tensor(name)
        if t.ndim != 2:
            continue  # skip non-matrix (norms, biases, etc.)
        out_f, inp_f = t.shape
        if inp_f % GROUP:
            continue  # skip anything not group-aligned
        if log:
            log(f"  packing {name} {list(t.shape)} ...", end=" ", flush=True)
        codes, scales, w = pack_float(t.float())
        worst = max(worst, w)
        packed.append((name, (out_f, inp_f), codes, scales))
        if log:
            log(f"worst={w:.5f}", flush=True)

    q_sha = _quarantine_sha(quarantine_path)
    write(packed, out, source_revision=source_revision,
          quarantine_manifest_sha=q_sha)

    nb = out.stat().st_size
    elapsed = time.time() - t0
    result = {
        "tensors_packed": len(packed),
        "worst_error": worst,
        "bytes_written": nb,
        "elapsed_s": round(elapsed, 2),
        "bytes_per_weight": None,
    }
    if log:
        log(f"hmt2: {len(packed)} tensors, worst={worst:.5f}, "
            f"{nb / 2**30:.2f} GiB in {elapsed:.1f}s", flush=True)
    return result


# ---------------------------------------------------------------------------
# Parity check (R1 gate)
# ---------------------------------------------------------------------------

def parity_check(src: str | Path,
                 hmt2_path: str | Path,
                 max_rel_error: float = PARITY_GATE,
                 n_tensors: int | None = None,
                 log=print) -> tuple[bool, float]:
    """Check that .hmt2 round-trips with max relative error < max_rel_error.

    Loads tensors from both the original safetensors and the .hmt2 file,
    computes per-group relative error, and returns (passed, worst_error).

    Fail-closed: if the .hmt2 file cannot be opened, returns (False, inf).

    Args:
        src:            original safetensors directory.
        hmt2_path:      the .hmt2 file to check.
        max_rel_error:  gate threshold (spec: 2e-3).
        n_tensors:      if set, check only the first n_tensors tensors.
        log:            callable for progress messages (None to silence).
    """
    try:
        with Hmt2File(hmt2_path) as f:
            names_to_check = f.names
            if n_tensors is not None:
                names_to_check = names_to_check[:n_tensors]

            _, get_tensor = _tensor_names_from_dir(Path(src))

            worst = 0.0
            for name in names_to_check:
                codes_np, scales_np = f.tensor(name)
                shape = f._index[name]["shape"]
                out_f, inp_f = shape[0], shape[1]

                # Reconstruct from .hmt2
                codes_t = torch.from_numpy(codes_np.copy())  # uint8
                scales_t = torch.from_numpy(scales_np.copy())  # float32
                recon = unpack_uint8(codes_t).float().view(out_f, inp_f // GROUP, GROUP)
                recon = (recon * scales_t.view(out_f, inp_f // GROUP, 1)).view(out_f, inp_f)

                # Original
                orig = get_tensor(name).float()
                g_orig = orig.view(out_f, inp_f // GROUP, GROUP)
                s_orig = g_orig.abs().amax(-1).clamp(min=1e-12)
                rel_err = ((recon - orig).abs().view(out_f, inp_f // GROUP, GROUP).amax(-1) / s_orig).max().item()
                worst = max(worst, rel_err)
                if log:
                    log(f"  parity {name}: rel_err={rel_err:.5f}", flush=True)

            passed = worst <= max_rel_error
            if log:
                log(f"parity gate: worst={worst:.5f} {'PASS' if passed else 'FAIL'} "
                    f"(threshold={max_rel_error})", flush=True)
            return passed, worst

    except Exception as exc:
        if log:
            log(f"parity check failed: {exc}", flush=True)
        return False, float("inf")


# ---------------------------------------------------------------------------
# Bytes-per-weight calculation
# ---------------------------------------------------------------------------

def bytes_per_weight(codes_shape: tuple[int, int], inp: int) -> float:
    """Expected bytes/weight for the given tensor shape."""
    out_f = codes_shape[0]
    # codes: out × (in//4) bytes; scales: out × (in//128) × 4 bytes
    codes_b = out_f * (inp // 4)
    scales_b = out_f * (inp // GROUP) * 4
    return (codes_b + scales_b) / (out_f * inp)
