"""Standalone packed-weight CPU model for the P3 Route-A BiVote chassis.

Architecture is pinned to cb3909eaee8dd3aee69f972aab0ebeba32c65287.
Only QLinear weights are binary. Embedding, normalization, attention and
GELU/residual activations remain floating point, as in the GPU reference.
This module never substitutes seeded/zero tensors for missing trained state.
"""
from __future__ import annotations

import ctypes as C
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from checkpoint_inputs import (LEGACY_P3_SHA256, P3B_HASHES, checked_sha256, p3b_inputs,
                               read_manifest, resolve_packed_sha256)
from p3_reference import Tiny
from portable import library_path

P3_SHA256 = LEGACY_P3_SHA256
REFERENCE_COMMIT = "cb3909eaee8dd3aee69f972aab0ebeba32c65287"
BACKENDS = {"auto": 0, "scalar": 1, "avx512": 2, "avx2": 3, "neon": 4}
BYTE_REVERSE = np.array([int(f"{i:08b}"[::-1], 2) for i in range(256)], dtype=np.uint8)


@dataclass(frozen=True)
class ModelConfig:
    dim: int = 768
    layers: int = 12
    heads: int = 12
    ctx: int = 512
    vocab: int = 256

    def __post_init__(self):
        if (min(self.dim, self.layers, self.heads, self.ctx) <= 0
                or self.vocab != 256 or self.dim % self.heads
                or (self.dim // self.heads) % 2 or self.dim % 8):
            raise ValueError("invalid rotary byte-model dimensions")

    @property
    def shapes(self):
        d = self.dim
        return [(3*d, d), (d, d), (4*d, d), (d, 4*d)] * self.layers

    @property
    def shared_shapes(self):
        out = {"tok.weight": (self.vocab, self.dim)}
        for i in range(self.layers):
            for ln in ("ln1", "ln2"):
                for p in ("weight", "bias"):
                    out[f"blocks.{i}.{ln}.{p}"] = (self.dim,)
        for p in ("weight", "bias"):
            out[f"lnf.{p}"] = (self.dim,)
        return out


P3 = ModelConfig()


class ExportError(ValueError):
    """Incomplete, ambiguous, or corrupt model export."""


def _float_tensor(value, shape, name):
    try:
        # Reject accidental FP16 checkpoint tensors; P3 trained in FP32.
        if isinstance(value, torch.Tensor):
            if value.dtype != torch.float32:
                raise ExportError(f"{name}: checkpoint tensor is not FP32")
            t = value.detach().cpu().contiguous()
        else:
            if isinstance(value, np.ndarray) and value.dtype != np.float32:
                raise ExportError(f"{name}: checkpoint array is not FP32")
            t = torch.as_tensor(value, dtype=torch.float32).contiguous()
    except (TypeError, RuntimeError, OverflowError) as exc:
        raise ExportError(f"{name}: invalid FP32 tensor") from exc
    if tuple(t.shape) != tuple(shape) or not bool(t.isfinite().all()):
        raise ExportError(f"{name}: expected finite shape {shape}, got {tuple(t.shape)}")
    return t


def _read_binary(packed_path, scales_path, config, *, verify_p3=True,
                 expected_packed_sha256=None, decode_scales=None):
    bits = Path(packed_path).read_bytes()
    meta = (json.loads(Path(scales_path).read_text()) if decode_scales is None
            else decode_scales(Path(scales_path).read_bytes()))
    if not isinstance(meta, dict):
        raise ExportError("scale file must be a JSON object")
    expected_bits = sum(n*k for n,k in config.shapes)
    expected_rows = sum(n for n,_ in config.shapes)
    digest = hashlib.sha256(bits).hexdigest()
    default_digest = P3_SHA256 if config == P3 and verify_p3 else meta.get("packed_sha256")
    try:
        expected_digest = checked_sha256(default_digest if expected_packed_sha256 is None
                                         else expected_packed_sha256)
    except ValueError as exc:
        raise ExportError(str(exc)) from exc
    for key, expected in (("n_layers", len(config.shapes)), ("n_bits", expected_bits),
                          ("packed_bytes", expected_bits//8), ("n_scale_values", 2*expected_rows),
                          ("packed_sha256", digest), ("all_scales_finite", True)):
        if meta.get(key) != expected:
            raise ExportError(f"{key}: expected {expected!r}, got {meta.get(key)!r}")
    if digest != expected_digest or len(bits) != expected_bits//8:
        raise ExportError("packed weight byte length or SHA-256 mismatch")
    layers = []
    offset = 0
    for i, (n,k) in enumerate(config.shapes):
        prefix = f"layer_{i}_"
        if meta.get(prefix+"shape") != [n,k]:
            raise ExportError(f"{prefix}shape mismatch; expected {[n,k]}")
        a = _float_tensor(meta.get(prefix+"alpha"), (n,), prefix+"alpha")
        b = _float_tensor(meta.get(prefix+"beta"), (n,), prefix+"beta")
        if bool((a <= 0).any()):
            raise ExportError(f"{prefix}alpha must be positive")
        size = n*k//8
        raw = np.frombuffer(bits, dtype=np.uint8, count=size, offset=offset).reshape(n,k//8)
        layers.append((raw, a, b))
        offset += size
    return meta, layers


def inspect_export(packed_path, scales_path, *, config=P3, expected_packed_sha256=None,
                   shared_state_path=None):
    """Validate the supplied binary artifacts and report what they do not contain."""
    meta, layers = _read_binary(packed_path, scales_path, config,
                                expected_packed_sha256=expected_packed_sha256)
    missing = [name for name in config.shared_shapes if name not in meta]
    report = {
        "reference_commit": REFERENCE_COMMIT,
        "packed_sha256": meta["packed_sha256"],
        "packed_bytes": meta["packed_bytes"],
        "layers": len(layers),
        "alpha_values": sum(a.numel() for _,a,_ in layers),
        "beta_values": sum(b.numel() for _,_,b in layers),
        "shared_keys_in_scales": [name for name in config.shared_shapes if name in meta],
        "missing_shared_keys": missing,
        "missing_shared_values": sum(int(np.prod(config.shared_shapes[name])) for name in missing),
        "bitorder_in_scales": meta.get("bitorder"),
        "verified_bitorder": "big" if config == P3 else meta.get("bitorder"),
    }
    if shared_state_path is not None:
        shared = _load_shared(shared_state_path, meta, config)
        report["validated_shared_tensors"] = len(shared)
        report["validated_shared_values"] = sum(t.numel() for t in shared.values())
    return report


def _load_shared(path, meta, config):
    state = dict(meta)
    if path is not None:
        path = Path(path)
        if not path.is_file():
            raise ExportError(f"trained shared state not found: {path}")
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as f:
                state.update({key: f[key] for key in f.files})
        else:
            obj = torch.load(path, map_location="cpu", weights_only=True)
            if not isinstance(obj, dict):
                raise ExportError("shared checkpoint must be a tensor mapping")
            if "state_dict" in obj:
                obj = obj["state_dict"]
            if not isinstance(obj, dict):
                raise ExportError("state_dict must be a tensor mapping")
            state.update(obj)
    missing = [name for name in config.shared_shapes if name not in state]
    if missing:
        values = sum(int(np.prod(config.shared_shapes[name])) for name in missing)
        raise ExportError(
            f"missing trained shared state: {len(missing)} tensors / {values} FP32 values: "
            + ", ".join(missing)
        )
    return {name: _float_tensor(state[name], shape, name) for name, shape in config.shared_shapes.items()}


def _block_parameters(layers, shared):
    params = {k: v for k, v in shared.items() if k.startswith("blocks.11.ln")}
    for i in range(44, 48):
        _, params[f"alpha_{i}"], params[f"beta_{i}"] = layers[i]
    return params


def _stage_block(overlay, layers, shared, *, metadata=()):
    """Own all tensors and check both rounded levels before changing live state."""
    expected = _block_parameters(layers, shared)
    if set(overlay) != set(expected).union(metadata):
        raise ExportError("wrong or incomplete S-W8 overlay")
    values = {k: _float_tensor(overlay[k], v.shape, k).clone() for k, v in expected.items()}
    rows = []
    for i in range(44, 48):
        a, b = values.pop(f"alpha_{i}"), values.pop(f"beta_{i}")
        if (a <= 0).any() or (b < -2*a).any() or (b > a).any() or not (a+b).isfinite().all():
            raise ExportError("invalid S-W8 row scales")
        rows.append((layers[i][0], a, b))
    return rows, values


def _last_block(path, layers, shared, expected_digest):
    """Validate a W8 overlay before building any native or dense caches."""
    with np.load(path, allow_pickle=False) as data:
        hashes = {"packed_sha256", "base_sha256"}
        if (not hashes.issubset(data.files)
                or data["packed_sha256"].item() != expected_digest
                or data["base_sha256"].item() != P3B_HASHES):
            raise ExportError("wrong or incomplete S-W8 overlay")
        layers[44:48], norms = _stage_block(data, layers, shared, metadata=hashes)
        shared.update(norms)


def load_p3b(directory, *, simd=False):
    """Verified FP32 training inputs, without allocating native inference state."""
    files, manifest = p3b_inputs(directory)
    # Optional accelerated decoding only for the pinned, hash-verified P3b
    # scales. Keep the standard decoder for arbitrary exports and S-W8b.
    decode = None
    if simd:
        try:
            from orjson import loads as decode
        except ImportError:
            pass
    meta, layers = _read_binary(files["packed"], files["scales"], P3,
                                expected_packed_sha256=manifest["packed_sha256"],
                                decode_scales=decode)
    return layers, _load_shared(files["shared"], meta, P3), manifest


class NativeLibrary:
    def __init__(self, path=None):
        self.lib = C.CDLL(str(Path(path or library_path("libhm_cpu")).resolve()))
        self.lib.hm_create.argtypes = (C.c_void_p, C.c_size_t, C.c_size_t)
        self.lib.hm_create.restype = C.c_void_p
        self.lib.hm_destroy.argtypes = (C.c_void_p,)
        self.lib.hm_destroy.restype = None
        self.lib.hm_linear.argtypes = (C.c_void_p, C.c_void_p, C.c_void_p, C.c_size_t, C.c_int, C.c_int)
        self.lib.hm_linear.restype = C.c_int
        self.lib.hm_linear_affine.argtypes = (*self.lib.hm_linear.argtypes, C.c_void_p, C.c_void_p)
        self.lib.hm_linear_affine.restype = C.c_int
        self.lib.hm_resolve_backend.argtypes = (C.c_int,)
        self.lib.hm_resolve_backend.restype = C.c_int

    def backend(self, name):
        if name not in BACKENDS:
            raise ValueError(f"backend must be one of {', '.join(BACKENDS)}")
        actual = self.lib.hm_resolve_backend(BACKENDS[name])
        if actual == -2:
            raise RuntimeError(f"{name} is unavailable or disabled")
        for key, value in BACKENDS.items():
            if actual == value and actual != 0:
                return key
        raise RuntimeError(f"invalid native backend ID {actual}")


def resolve_backend(backend="auto"):
    """Return the native CPU backend selected for this process."""
    return NativeLibrary().backend(backend)


class PackedLinear:
    def __init__(self, native, raw_little, a, b):
        self.native = native
        self.n, kbytes = raw_little.shape
        self.k = kbytes*8
        raw_little = np.ascontiguousarray(raw_little)
        self.handle = native.lib.hm_create(raw_little.ctypes.data, self.n, self.k)
        if not self.handle:
            raise MemoryError("native packed weight allocation failed")
        # Reference installs fp32 W = alpha*B + beta. Use the *rounded*
        # two levels and compute effective difference in fp64.
        self.w0 = b.contiguous()
        self.w1 = (a+b).contiguous()

    def close(self):
        if getattr(self, "handle", None):
            self.native.lib.hm_destroy(self.handle)
            self.handle = None

    def __del__(self):
        self.close()

    def __call__(self, x, threads, backend):
        if not self.handle:
            raise RuntimeError("closed packed projection")
        xx = x.reshape(-1, self.k).contiguous()
        yy = torch.empty((xx.shape[0], self.n), dtype=torch.float32)
        status = self.native.lib.hm_linear_affine(self.handle, xx.data_ptr(), yy.data_ptr(),
                                                  xx.shape[0], threads, BACKENDS[backend],
                                                  self.w1.data_ptr(), self.w0.data_ptr())
        if status != 0:
            raise RuntimeError(f"native hm_linear returned {status}")
        return yy.reshape(*x.shape[:-1], self.n)


def _rotary_tables(t, hd, offset=0):
    half = hd//2
    inv = 1.0 / (10000.0 ** (torch.arange(half, dtype=torch.float32)/half))
    angle = torch.arange(offset, offset+t, dtype=torch.float32)[:, None]*inv[None, :]
    return angle.cos(), angle.sin()


def _rotary(x, c, s):
    a,b = x.chunk(2, dim=-1)
    return torch.cat([a*c-b*s, a*s+b*c], dim=-1)


class _KVCache(list):
    def __init__(self, version):
        super().__init__()
        self.version = version


class P3Model:
    """Packed CPU forward and KV-cached decoding.

    Calls accept integer tokens [batch, time] or [time] (a single sequence).
    Outputs are detached FP32 NumPy arrays [batch, time, 256].
    The dense oracle is materialized only on first reference() call.
    """
    def __init__(self, packed_path, scales_path, shared_state_path=None, *,
                 threads=1, backend="auto", bitorder=None, library_path=None,
                 config=P3, verify_p3=True, expected_packed_sha256=None,
                 last_block_path=None):
        self.config = config
        self.meta, self.layers = _read_binary(packed_path, scales_path, config, verify_p3=verify_p3,
                                              expected_packed_sha256=expected_packed_sha256)
        self.shared = _load_shared(shared_state_path, self.meta, config)
        self._base_overlay = None
        self._cache_version = object()
        directory = Path(packed_path).parent
        # Standalone W2 also accepts partial exports without the S-W8 artifacts.
        if (config == P3 and verify_p3 and Path(packed_path).name == "p3b_packed_weights.bin"
                and all((directory / ("p3b_" + suffix)).is_file() for suffix in
                        ("hashes.txt", "summary.json", "run.py", "eval_slice.bin",
                         "scales.json", "fp32_tensors.npz"))):
            files, manifest = p3b_inputs(directory)
            if (Path(scales_path) == files["scales"] and shared_state_path is not None
                    and Path(shared_state_path) == files["shared"]
                    and self.meta["packed_sha256"] == manifest["packed_sha256"]):
                self._base_overlay = {k: v.clone() for k, v in
                                      _block_parameters(self.layers, self.shared).items()}
        if last_block_path is not None:
            if self._base_overlay is None:
                raise ExportError("S-W8 needs the original P3b export")
            _last_block(last_block_path, self.layers, self.shared, self.meta["packed_sha256"])
        # Both original P3 and P3b exports use np.packbits
        # with its default MSB-first bitorder, after C-order flatten.
        recorded_order = "big" if config == P3 and verify_p3 else self.meta.get("bitorder")
        if bitorder is None:
            bitorder = recorded_order
        elif recorded_order is not None and recorded_order != bitorder:
            raise ExportError("provided bitorder conflicts with export metadata")
        if bitorder not in ("big", "little"):
            raise ExportError("packed bitorder is not recorded: supply verified 'big' or 'little'")
        self.bitorder = bitorder
        if not isinstance(threads, int) or threads <= 0:
            raise ValueError("threads must be positive")
        self.threads = threads
        torch.set_num_threads(threads)
        self.native = NativeLibrary(library_path)
        self.actual_backend = self.native.backend(backend)
        self._dense = None
        self.projections = []
        for raw,a,b in self.layers:
            little = raw if bitorder == "little" else BYTE_REVERSE[raw]
            self.projections.append(PackedLinear(self.native, little, a, b))

    def swap_last_block(self, overlay):
        """Between requests install a verified snapshot's W8 tensors or None for P3b."""
        if self._base_overlay is None:
            raise ExportError("snapshot swap needs the original P3b export")
        rows, norms = _stage_block(self._base_overlay if overlay is None else overlay,
                                   self.layers, self.shared)
        levels = [(b, a+b) for _, a, b in rows]
        self.layers[44:48] = rows
        self.shared.update(norms)
        for projection, (w0, w1) in zip(self.projections[44:48], levels, strict=True):
            projection.w0, projection.w1 = w0, w1
        self._dense = None
        self._cache_version = object()

    def close(self):
        for p in self.projections:
            p.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _tokens(self, tokens):
        tok = torch.as_tensor(tokens, device="cpu")
        if tok.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            raise ValueError("tokens must be integers")
        if tok.ndim == 1:
            tok = tok[None, :]
        if tok.ndim != 2 or min(tok.shape) < 1 or tok.shape[1] > self.config.ctx:
            raise ValueError(f"tokens must have shape [batch,1..{self.config.ctx}]")
        if int(tok.min()) < 0 or int(tok.max()) >= self.config.vocab:
            raise ValueError("tokens out of byte vocabulary")
        return tok.long()

    def _ln(self, x, prefix):
        return F.layer_norm(x, (self.config.dim,), self.shared[prefix+".weight"],
                            self.shared[prefix+".bias"], eps=1e-5)

    def _proj(self, i, x):
        return self.projections[i](x, self.threads, self.actual_backend)

    def _forward(self, tok, cache=None, *, make_cache=False):
        h = F.embedding(tok, self.shared["tok.weight"])
        h, cache = self._blocks(h, 0, self.config.layers, cache, make_cache)
        return self._head(h), cache

    def _head(self, h):
        return F.linear(self._ln(h, "lnf"), self.shared["tok.weight"])

    def _blocks(self, h, start, stop, cache=None, make_cache=False):
        """Full forward or an uncached block range for frozen-prefix evaluation."""
        if cache is not None and getattr(cache, "version", None) is not self._cache_version:
            raise ValueError("stale KV cache")
        c = self.config
        b,t,_ = h.shape
        hd = c.dim//c.heads
        offset = 0 if cache is None else cache[0][0].shape[-2]
        if offset+t > c.ctx:
            raise ValueError("KV cache exceeds context")
        if cache is not None and t != 1:
            raise ValueError("incremental forward requires one token")
        cos,sin = _rotary_tables(t, hd, offset)
        out_cache = _KVCache(self._cache_version) if make_cache else None
        for i in range(start, stop):
            x = self._ln(h, f"blocks.{i}.ln1")
            qkv = self._proj(4*i, x).view(b,t,3,c.heads,hd)
            q,k,v = (qkv[:,:,j].transpose(1,2) for j in range(3))
            q,k = _rotary(q,cos,sin),_rotary(k,cos,sin)
            if cache is not None:
                k = torch.cat((cache[i][0], k), dim=-2)
                v = torch.cat((cache[i][1], v), dim=-2)
            if make_cache:
                out_cache.append((k,v))
            # With one new query, every cached key is in its causal past.
            a = F.scaled_dot_product_attention(q,k,v,is_causal=(cache is None))
            h = h+self._proj(4*i+1, a.transpose(1,2).reshape(b,t,c.dim))
            x = self._ln(h, f"blocks.{i}.ln2")
            h = h+self._proj(4*i+3,F.gelu(self._proj(4*i+2,x)))
        return h, out_cache

    @torch.inference_mode()
    def __call__(self, tokens):
        logits,_ = self._forward(self._tokens(tokens))
        return logits.numpy()

    @torch.inference_mode()
    def generate(self, prompt, count):
        """Return generated greedy bytes [batch,count], with exact context resets.

        After ctx positions, reset the cache and evaluate the most recent
        ctx bytes from rotary position zero, matching sliding-window reference.
        """
        if not isinstance(count, int) or count < 0:
            raise ValueError("count must be a nonnegative integer")
        seq = self._tokens(prompt)
        generated = []
        if count == 0:
            return np.empty((seq.shape[0],0), dtype=np.int64)
        logits, cache = self._forward(seq, make_cache=True)
        for i in range(count):
            nxt = logits[:,-1].argmax(dim=-1, keepdim=True)
            generated.append(nxt)
            seq = torch.cat((seq,nxt),dim=-1)[:,-self.config.ctx:]
            if i+1 == count:
                break
            if cache[0][0].shape[-2] == self.config.ctx:
                logits,cache = self._forward(seq, make_cache=True)
            else:
                logits,cache = self._forward(nxt, cache, make_cache=True)
        return torch.cat(generated,dim=-1).numpy()

    @torch.inference_mode()
    def _reference_model(self):
        if self._dense is None:
            c = self.config
            # The pinned Tiny constructor uses global CTX; override instance
            # context after construction (rotary mode has no position table).
            model = Tiny(layers=c.layers,dim=c.dim,heads=c.heads,rotary=True).eval()
            model.ctx = c.ctx
            state = dict(self.shared)
            # Reference recreates the dense, rounded FP32 W used by BiVote.install.
            for i,(raw,a,b) in enumerate(self.layers):
                bits = torch.from_numpy(np.unpackbits(raw,axis=1,bitorder=self.bitorder)).float()
                block, sub = divmod(i,4)
                name = ("qkv","proj","fc1","fc2")[sub]
                state[f"blocks.{block}.{name}.weight"] = a[:,None]*bits+b[:,None]
            model.load_state_dict(state, strict=True)
            self._dense = model
        return self._dense

    @torch.inference_mode()
    def reference(self, tokens):
        """Independently execute the pinned dense PyTorch reference forward."""
        return self._reference_model()(self._tokens(tokens)).numpy()


def extract_shared_state(state_dict, packed_path, scales_path, output_path, *,
                         config=P3, bitorder="big", expected_packed_sha256=None):
    """Recover the omitted learned tensors from an original full state_dict.

    Requires a checkpoint from *that P3 run*, not seeded or retrained substitutes.
    Every dense QLinear checkpoint tensor must match the original packed bits
    plus alpha/beta exactly before any shared tensors are exported. This can
    also be called from the live training notebook with model.state_dict().
    The output is a safe NPZ whose names exactly match Tiny.state_dict().
    """
    if config == P3 and bitorder != "big":
        raise ExportError("P3 exporter used big-endian bitorder")
    if bitorder not in ("big", "little"):
        raise ExportError("invalid bitorder")
    _,layers = _read_binary(packed_path, scales_path, config,
                            expected_packed_sha256=expected_packed_sha256)
    if isinstance(state_dict, (str, Path)):
        state_dict = torch.load(state_dict, map_location="cpu", weights_only=True)
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    if not isinstance(state_dict, dict):
        raise ExportError("original checkpoint must be a state_dict mapping")
    for i,(raw,a,b) in enumerate(layers):
        block, sub = divmod(i,4)
        name = f"blocks.{block}." + ("qkv","proj","fc1","fc2")[sub] + ".weight"
        bits = torch.from_numpy(np.unpackbits(raw,axis=1,bitorder=bitorder)).float()
        current = _float_tensor(state_dict.get(name), tuple(bits.shape), name)
        expected = a[:,None]*bits+b[:,None]
        if not torch.equal(current, expected):
            raise ExportError(f"{name}: checkpoint not identical to supplied packed weights and alpha/beta")
    shared = _load_shared(None, state_dict, config)
    output = Path(output_path)
    if output.suffix != ".npz":
        raise ValueError("output_path must end in .npz")
    np.savez(output, **{name:t.numpy() for name,t in shared.items()})
    return {"output": str(output), "tensor_count": len(shared),
            "fp32_values": sum(t.numel() for t in shared.values()),
            "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    cmd = ap.add_subparsers(dest="command", required=True)
    audit = cmd.add_parser("audit", help="verify P3 binary export and list missing trained tensors")
    recover = cmd.add_parser("recover-shared", help="verify an original full checkpoint and export shared tensors")
    for parser in (audit, recover):
        parser.add_argument("packed_path")
        parser.add_argument("scales_path")
        parser.add_argument("--manifest", type=Path, help="Export summary JSON containing packed_sha256")
        parser.add_argument("--expected-packed-sha256", "--expected-sha256",
                            help="Expected packed file digest (defaults to original P3)")
    audit.add_argument("--shared", type=Path, help="Validate exact trained shared state (.npz or .pt)")
    recover.add_argument("checkpoint")
    recover.add_argument("output", help="p3_shared.npz")
    a = ap.parse_args()
    try:
        expected = resolve_packed_sha256(a.expected_packed_sha256, read_manifest(a.manifest))
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    result = (inspect_export(a.packed_path, a.scales_path, expected_packed_sha256=expected,
                             shared_state_path=a.shared) if a.command == "audit"
              else extract_shared_state(a.checkpoint,a.packed_path,a.scales_path,a.output,
                                        expected_packed_sha256=expected))
    print(json.dumps(result, indent=2))
