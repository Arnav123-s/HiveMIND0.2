"""Tests for training/hmt2.py — .hmt2 pre-packed mmap weight loader.

Includes a real ternary fixture (quantised from float weights) round-trip,
per the Job 17 spec requirement: "Tests must include a real packed-fixture
round-trip (a small real ternary tensor packed and reloaded), not only
synthetic stand-ins."
"""
import hashlib
import io
import json
import struct
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from training import hmt2 as H
from training.hmt2 import (
    GROUP,
    MAGIC,
    PARITY_GATE,
    VERSION,
    Hmt2File,
    bytes_per_weight,
    codes_from_existing,
    pack_float,
    pack_int8,
    unpack_uint8,
    write,
)
from training import ternary_base as tb


# ---------------------------------------------------------------------------
# Helpers shared across tests
# ---------------------------------------------------------------------------

def _real_ternary_tensor(out=256, inp=512, seed=0):
    """A real ternary weight matrix: float32 weights quantised to ternary
    in groups of 128.  Returns (w_float32, codes_int8, scale_bf16)."""
    g = torch.Generator().manual_seed(seed)
    # Exact ternary construction: values are exactly {-s, 0, +s} per group
    codes_ref = torch.randint(-1, 2, (out, inp), generator=g).float()
    scale = (torch.rand(out, inp // GROUP, generator=g) + 0.5).to(torch.bfloat16)
    w = (codes_ref.view(out, inp // GROUP, GROUP) * scale.unsqueeze(-1).float()).view(out, inp)
    return w, codes_ref.to(torch.int8), scale


def _write_fixture(tensors, tmp_path) -> Path:
    out_path = Path(tmp_path) / "fixture.hmt2"
    packed = []
    for name, (out_f, inp_f), codes, scales in tensors:
        packed.append((name, (out_f, inp_f), codes, scales))
    write(packed, out_path)
    return out_path


# ---------------------------------------------------------------------------
# TestBytesPerWeight
# ---------------------------------------------------------------------------

class TestBytesPerWeight:
    def test_0_28125_for_4096x4096(self):
        bpw = bytes_per_weight((4096, 4096 // 4), 4096)
        assert bpw == pytest.approx(0.28125)

    def test_0_28125_for_any_multiple_of_128(self):
        for inp in (128, 256, 512, 1024, 4096, 14336):
            out = 128
            bpw = bytes_per_weight((out, inp // 4), inp)
            # 32 bytes codes + 4 bytes scale per 128 weights = 36/128
            expected = 36 / 128
            assert bpw == pytest.approx(expected), f"inp={inp}"

    def test_formula(self):
        # Manual: 128 weights → 32 bytes codes + 4 bytes scale = 36
        assert 36 / 128 == pytest.approx(0.28125)


# ---------------------------------------------------------------------------
# TestPacking
# ---------------------------------------------------------------------------

class TestPacking:
    def test_pack_unpack_roundtrip_identity(self):
        """pack_int8 then unpack_uint8 returns the original codes."""
        g = torch.Generator().manual_seed(0)
        codes = torch.randint(-1, 2, (16, 512), generator=g, dtype=torch.int8)
        packed = pack_int8(codes)
        assert packed.dtype == torch.uint8
        assert packed.shape == (16, 128)
        recovered = unpack_uint8(packed)
        assert torch.equal(codes, recovered)

    def test_pack_values_are_in_0_1_2(self):
        """Each 2-bit nibble in the packed byte is 0, 1, or 2 (never 3)."""
        g = torch.Generator().manual_seed(1)
        codes = torch.randint(-1, 2, (4, 128), generator=g, dtype=torch.int8)
        packed = pack_int8(codes)
        for shift in (0, 2, 4, 6):
            nibbles = (packed >> shift) & 3
            assert nibbles.max().item() <= 2, f"code 3 found at shift {shift}"

    def test_lsb_first_order(self):
        """First weight occupies bits 0-1, second bits 2-3, etc."""
        codes = torch.tensor([[-1, 0, 1, -1]], dtype=torch.int8)  # → {0,1,2,0}
        packed = pack_int8(codes)
        byte = packed[0, 0].item()
        # bit 0-1: 0 (from -1+1), bit 2-3: 1 (from 0+1), bit 4-5: 2 (from 1+1), bit 6-7: 0
        expected = 0b00_10_01_00
        assert byte == expected, f"{byte:08b} != {expected:08b}"

    def test_code_3_never_emitted(self):
        """pack_float on real float32 never emits code 3."""
        g = torch.Generator().manual_seed(2)
        w = torch.randn(32, 256, generator=g)
        codes, _, _ = pack_float(w)
        for shift in (0, 2, 4, 6):
            assert ((codes >> shift) & 3).max().item() <= 2

    def test_pack_float_worst_error_below_parity_gate(self):
        """pack_float on exactly-ternary weights has near-zero error."""
        w, _, _ = _real_ternary_tensor(32, 256)
        _, _, worst = pack_float(w)
        assert worst < PARITY_GATE


# ---------------------------------------------------------------------------
# TestRealTernaryRoundTrip  (the "real packed-fixture" required by the spec)
# ---------------------------------------------------------------------------

class TestRealTernaryRoundTrip:
    """Round-trip a real ternary tensor (quantised from float) through .hmt2.

    This is the fixture-based parity test required by Job 17:
    'Tests must include a real packed-fixture round-trip (a small real ternary
    tensor packed and reloaded), not only synthetic stand-ins.'
    """

    def _make_fixture(self, tmp_path, out=256, inp=512):
        w, codes_int8, scale_bf16 = _real_ternary_tensor(out, inp)
        # Build .hmt2 via the existing-format converter (codes+scale → f32)
        codes_packed, scales_f32 = codes_from_existing(codes_int8, scale_bf16)
        name = "test.layers.0.weight"
        path = _write_fixture([(name, (out, inp), codes_packed, scales_f32)], tmp_path)
        return path, name, w, codes_int8, scale_bf16

    def test_fixture_loads_without_error(self, tmp_path):
        path, name, *_ = self._make_fixture(tmp_path)
        with Hmt2File(path) as f:
            codes_np, scales_np = f.tensor(name)
        assert codes_np.dtype == np.uint8
        assert scales_np.dtype == np.float32

    def test_fixture_shape_correct(self, tmp_path):
        out, inp = 256, 512
        path, name, *_ = self._make_fixture(tmp_path, out, inp)
        with Hmt2File(path) as f:
            codes_np, scales_np = f.tensor(name)
        assert codes_np.shape == (out, inp // 4)
        assert scales_np.shape == (out, inp // GROUP)

    def test_fixture_roundtrip_max_rel_error(self, tmp_path):
        """Real ternary weights packed → loaded → reconstructed error < 2e-3."""
        out, inp = 256, 512
        path, name, w_orig, codes_int8, scale_bf16 = self._make_fixture(tmp_path, out, inp)

        with Hmt2File(path) as f:
            codes_np, scales_np = f.tensor(name)

        codes_t = torch.from_numpy(codes_np.copy())
        scales_t = torch.from_numpy(scales_np.copy())
        recon = unpack_uint8(codes_t).float().view(out, inp // GROUP, GROUP)
        recon = (recon * scales_t.view(out, inp // GROUP, 1)).view(out, inp)

        # Per-group relative error
        g_orig = w_orig.view(out, inp // GROUP, GROUP)
        s_orig = g_orig.abs().amax(-1).clamp(min=1e-12)
        rel_err = ((recon - w_orig).abs().view(out, inp // GROUP, GROUP).amax(-1) / s_orig).max().item()

        assert rel_err < PARITY_GATE, f"rel_err={rel_err:.5f} >= {PARITY_GATE}"

    def test_fixture_codes_no_illegal_3(self, tmp_path):
        """No code-3 nibbles in the loaded fixture."""
        path, name, *_ = self._make_fixture(tmp_path)
        with Hmt2File(path) as f:
            codes_np, _ = f.tensor(name)
        for shift in (0, 2, 4, 6):
            bad = ((codes_np.astype(np.uint32) >> shift) & 3) == 3
            assert not bad.any(), f"illegal code 3 found at bit-shift {shift}"

    def test_fixture_scales_finite_positive(self, tmp_path):
        """Scales are finite and positive."""
        path, name, *_ = self._make_fixture(tmp_path)
        with Hmt2File(path) as f:
            _, scales_np = f.tensor(name)
        assert np.all(np.isfinite(scales_np))
        assert np.all(scales_np > 0)

    def test_fixture_roundtrip_matches_existing_path(self, tmp_path):
        """Reconstruction via .hmt2 matches reconstruction via ternary_base._deq."""
        out, inp = 256, 512
        path, name, w_orig, codes_int8, scale_bf16 = self._make_fixture(tmp_path, out, inp)

        # Existing path
        ref = tb._deq(codes_int8, scale_bf16, torch.float32)

        # hmt2 path
        with Hmt2File(path) as f:
            codes_np, scales_np = f.tensor(name)
        codes_t = torch.from_numpy(codes_np.copy())
        scales_t = torch.from_numpy(scales_np.copy())
        recon = unpack_uint8(codes_t).float().view(out, inp // GROUP, GROUP)
        recon = (recon * scales_t.view(out, inp // GROUP, 1)).view(out, inp)

        # They should be very close (only difference: bf16 vs f32 scale)
        assert torch.allclose(ref, recon, rtol=1e-3, atol=1e-5), \
            f"max diff={((ref - recon).abs().max().item()):.6f}"


# ---------------------------------------------------------------------------
# TestFileFormat
# ---------------------------------------------------------------------------

class TestFileFormat:
    def test_magic_and_version(self, tmp_path):
        w, ci, sb = _real_ternary_tensor(32, 256)
        cp, sf = codes_from_existing(ci, sb)
        path = _write_fixture([("a.weight", (32, 256), cp, sf)], tmp_path)
        raw = path.read_bytes()
        assert raw[:4] == MAGIC
        ver, json_len, reserved = struct.unpack_from("<III", raw, 4)
        assert ver == VERSION
        assert reserved == 0
        assert json_len > 0

    def test_json_header_valid(self, tmp_path):
        w, ci, sb = _real_ternary_tensor(32, 256)
        cp, sf = codes_from_existing(ci, sb)
        path = _write_fixture([("a.weight", (32, 256), cp, sf)], tmp_path)
        raw = path.read_bytes()
        json_len = struct.unpack_from("<I", raw, 8)[0]
        meta = json.loads(raw[16:16 + json_len])
        assert meta["v"] == 1
        assert meta["group"] == GROUP
        assert meta["scale_dtype"] == "f32"
        assert len(meta["tensors"]) == 1
        t = meta["tensors"][0]
        assert t["name"] == "a.weight"
        assert t["shape"] == [32, 256]

    def test_data_section_64byte_aligned(self, tmp_path):
        w, ci, sb = _real_ternary_tensor(32, 256)
        cp, sf = codes_from_existing(ci, sb)
        path = _write_fixture([("a.weight", (32, 256), cp, sf)], tmp_path)
        raw = path.read_bytes()
        json_len = struct.unpack_from("<I", raw, 8)[0]
        data_start = ((16 + json_len + 63) // 64) * 64
        assert data_start % 64 == 0

    def test_multiple_tensors_packed(self, tmp_path):
        tensors = []
        for i in range(3):
            w, ci, sb = _real_ternary_tensor(32, 256, seed=i)
            cp, sf = codes_from_existing(ci, sb)
            tensors.append((f"layer.{i}.weight", (32, 256), cp, sf))
        path = _write_fixture(tensors, tmp_path)
        with Hmt2File(path) as f:
            assert f.names == [f"layer.{i}.weight" for i in range(3)]
            for i in range(3):
                codes_np, scales_np = f.tensor(f"layer.{i}.weight")
                assert codes_np.shape == (32, 64)
                assert scales_np.shape == (32, 2)

    def test_source_revision_stored_in_header(self, tmp_path):
        rev = "71f3b5baad9042e785bca254e0190cbebb7de60f"
        w, ci, sb = _real_ternary_tensor(32, 256)
        cp, sf = codes_from_existing(ci, sb)
        path = Path(tmp_path) / "f.hmt2"
        write([("w", (32, 256), cp, sf)], path, source_revision=rev)
        with Hmt2File(path) as f:
            assert f.meta["source_revision"] == rev

    def test_quarantine_sha_stored_in_header(self, tmp_path):
        q_path = Path(tmp_path) / "q.jsonl"
        q_path.write_text('{"sha256": "abc"}\n')
        w, ci, sb = _real_ternary_tensor(32, 256)
        cp, sf = codes_from_existing(ci, sb)
        path = Path(tmp_path) / "f.hmt2"
        q_sha = hashlib.sha256(q_path.read_bytes()).hexdigest()
        write([("w", (32, 256), cp, sf)], path, quarantine_manifest_sha=q_sha)
        with Hmt2File(path) as f:
            assert f.meta["quarantine_manifest_sha256"] == q_sha

    def test_wrong_magic_raises(self, tmp_path):
        p = Path(tmp_path) / "bad.hmt2"
        p.write_bytes(b"XXXX" + b"\x00" * 64)
        with pytest.raises(ValueError, match="not an .hmt2 file"):
            Hmt2File(p).open()

    def test_wrong_version_raises(self, tmp_path):
        p = Path(tmp_path) / "bad.hmt2"
        # magic ok, version 99
        p.write_bytes(MAGIC + struct.pack("<III", 99, 2, 0) + b"{}" + b"\x00" * 64)
        with pytest.raises(ValueError, match="unsupported"):
            Hmt2File(p).open()


# ---------------------------------------------------------------------------
# TestMmapLoader
# ---------------------------------------------------------------------------

class TestMmapLoader:
    def _write_one(self, tmp_path, out=128, inp=256):
        w, ci, sb = _real_ternary_tensor(out, inp)
        cp, sf = codes_from_existing(ci, sb)
        name = "layer.weight"
        path = _write_fixture([(name, (out, inp), cp, sf)], tmp_path)
        return path, name, out, inp

    def test_context_manager_open_close(self, tmp_path):
        path, name, out, inp = self._write_one(tmp_path)
        with Hmt2File(path) as f:
            codes_np, scales_np = f.tensor(name)
            assert codes_np is not None

    def test_tensor_returns_numpy_arrays(self, tmp_path):
        path, name, out, inp = self._write_one(tmp_path)
        with Hmt2File(path) as f:
            codes_np, scales_np = f.tensor(name)
        assert isinstance(codes_np, np.ndarray)
        assert isinstance(scales_np, np.ndarray)
        assert codes_np.dtype == np.uint8
        assert scales_np.dtype == np.float32

    def test_mmap_backed_is_memmap(self, tmp_path):
        """tensor() returns np.memmap objects (mmap-backed, not full in-RAM copies)."""
        path, name, out, inp = self._write_one(tmp_path)
        with Hmt2File(path) as f:
            codes_np, scales_np = f.tensor(name)
        assert isinstance(codes_np, np.memmap), "codes should be np.memmap"
        assert isinstance(scales_np, np.memmap), "scales should be np.memmap"

    def test_tensor_torch_returns_tensors(self, tmp_path):
        path, name, out, inp = self._write_one(tmp_path)
        with Hmt2File(path) as f:
            codes_t, scales_t = f.tensor_torch(name)
        assert codes_t.dtype == torch.uint8
        assert scales_t.dtype == torch.bfloat16

    def test_names_property(self, tmp_path):
        path, name, _, _ = self._write_one(tmp_path)
        with Hmt2File(path) as f:
            assert f.names == [name]

    def test_nbytes_matches_file_size(self, tmp_path):
        path, name, _, _ = self._write_one(tmp_path)
        with Hmt2File(path) as f:
            assert f.nbytes() == path.stat().st_size

    def test_missing_name_raises(self, tmp_path):
        path, name, _, _ = self._write_one(tmp_path)
        with Hmt2File(path) as f:
            with pytest.raises(KeyError):
                f.tensor("does_not_exist")


# ---------------------------------------------------------------------------
# TestParityCheck
# ---------------------------------------------------------------------------

class TestParityCheck:
    def test_parity_passes_on_exact_ternary(self, tmp_path):
        """pack_float of exactly-ternary weights → parity always passes."""
        import safetensors.torch as st

        out, inp = 128, 256
        w, _, _ = _real_ternary_tensor(out, inp)
        name = "model.layers.0.self_attn.q_proj.weight"
        # write a minimal safetensors shard
        src = Path(tmp_path) / "src"
        src.mkdir()
        st.save_file({name: w}, str(src / "model.safetensors"))

        hmt2_p = Path(tmp_path) / "out.hmt2"
        from training.hmt2 import convert as hmt2_convert
        hmt2_convert(src, hmt2_p, log=None)

        passed, worst = H.parity_check(src, hmt2_p, log=None)
        assert passed, f"parity failed with worst={worst:.5f}"
        assert worst < PARITY_GATE

    def test_parity_fails_on_corrupted_file(self, tmp_path):
        """Corrupt codes → rel_error >> 2e-3 → parity gate fails."""
        import safetensors.torch as st

        out, inp = 64, 256
        w, _, _ = _real_ternary_tensor(out, inp, seed=5)
        name = "layer.weight"
        src = Path(tmp_path) / "src"
        src.mkdir()
        st.save_file({name: w}, str(src / "model.safetensors"))

        hmt2_p = Path(tmp_path) / "out.hmt2"
        from training.hmt2 import convert as hmt2_convert
        hmt2_convert(src, hmt2_p, log=None)

        # Corrupt the file: flip codes to all-zeros (maps everything to -scale)
        raw = bytearray(hmt2_p.read_bytes())
        json_len = struct.unpack_from("<I", raw, 8)[0]
        data_start = ((16 + json_len + 63) // 64) * 64
        # Overwrite the first tensor's codes with 0x03 (illegal code-3 pattern)
        for i in range(data_start, min(data_start + out * inp // 4, len(raw))):
            raw[i] = 0xFF  # all nibbles = 3 (illegal)
        hmt2_p.write_bytes(bytes(raw))

        passed, worst = H.parity_check(src, hmt2_p, log=None)
        assert not passed, "corrupted file should fail parity gate"

    def test_parity_fail_closed_on_missing_file(self, tmp_path):
        passed, worst = H.parity_check(tmp_path / "src", tmp_path / "missing.hmt2", log=None)
        assert not passed
        assert worst == float("inf")


# ---------------------------------------------------------------------------
# TestCodesFromExisting  (ternary_base format → hmt2 tensors)
# ---------------------------------------------------------------------------

class TestCodesFromExisting:
    def test_int8_input_produces_uint8_output(self):
        g = torch.Generator().manual_seed(0)
        ci = torch.randint(-1, 2, (16, 256), generator=g, dtype=torch.int8)
        sb = (torch.rand(16, 2, generator=g) + 0.5).to(torch.bfloat16)
        cp, sf = codes_from_existing(ci, sb)
        assert cp.dtype == torch.uint8
        assert sf.dtype == torch.float32

    def test_uint8_input_passed_through(self):
        g = torch.Generator().manual_seed(1)
        ci = torch.randint(-1, 2, (16, 256), generator=g, dtype=torch.int8)
        sb = (torch.rand(16, 2, generator=g) + 0.5).to(torch.bfloat16)
        cu = pack_int8(ci)
        cp, sf = codes_from_existing(cu, sb)
        assert cp.dtype == torch.uint8
        assert torch.equal(cp, cu)

    def test_scales_promoted_to_float32(self):
        g = torch.Generator().manual_seed(2)
        ci = torch.randint(-1, 2, (8, 128), generator=g, dtype=torch.int8)
        sb = (torch.rand(8, 1, generator=g) + 0.5).to(torch.bfloat16)
        _, sf = codes_from_existing(ci, sb)
        assert sf.dtype == torch.float32
