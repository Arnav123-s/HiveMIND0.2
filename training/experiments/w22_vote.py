"""S-W22 device kernels. RMS reductions and random draws still belong to PyTorch."""
import torch
import triton
import triton.language as tl


@triton.jit
def _vote(BITS, EVID, GV, RMS, DRAW, GAMMA, ETA, SCALE, NEW_BITS, NEW_EVID, COUNT,
          ALARMS, ROWS: tl.constexpr, COLS: tl.constexpr, TRANSPOSED: tl.constexpr,
          TAU: tl.constexpr, RESET: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(1) * TILE + tl.arange(0, TILE)
    col = tl.program_id(0) * TILE + tl.arange(0, TILE)
    idx = row[:, None] * COLS + col[None, :]
    valid = (row[:, None] < ROWS) & (col[None, :] < COLS)
    if TRANSPOSED:
        # Coalesce reads in the native NS-3 layout, then transpose inside the tile.
        off = col[:, None] * ROWS + row[None, :]
        gv = tl.trans(tl.load(GV + off, tl.trans(valid), other=0.0))
    else:
        gv = tl.load(GV + idx, valid, other=0.0)
    rms = tl.load(RMS + row, row < ROWS, other=1.0)
    st = tl.load(BITS + idx, valid, other=0)
    old = tl.load(EVID + idx, valid, other=0).to(tl.float32)
    u = tl.load(DRAW + idx, valid, other=0.0)

    # S-W3 rounds the division, the margin multiply and the eta multiply
    # separately. Comparisons preserve NaNs through the clamp for the audit.
    ratio = tl.div_rn(-gv, tl.broadcast_to(rms[:, None], TILE, TILE))
    gt = tl.where(ratio < -3., -3., tl.where(ratio > 3., 3., ratio))
    if SCALE is not None:
        gt = gt * tl.load(SCALE).to(tl.float32)
        gamma = tl.load(GAMMA).to(tl.float32)
    else:
        gamma = GAMMA
    val = gamma * old + tl.load(ETA).to(tl.float32) * gt
    nan = tl.max((valid & (val != val)).to(tl.int32), axis=None)
    inf = tl.max((valid & (tl.abs(val) == float("inf"))).to(tl.int32), axis=None)
    tl.atomic_or(ALARMS, 1, mask=nan != 0, sem="relaxed")
    tl.atomic_or(ALARMS + 1, 1, mask=inf != 0, sem="relaxed")

    fl = tl.floor(val)
    sr = fl + (u < (val - fl)).to(tl.float32)
    # A flagged step is discarded. Avoid an undefined NaN to integer conversion.
    sr = tl.where(sr == sr, sr, 0.)
    e = tl.minimum(tl.maximum(sr, -127.), 127.).to(tl.int32)
    up = (st == 0) & (e >= TAU)
    down = (st == 1) & (e <= -TAU)
    tl.store(NEW_BITS + idx, tl.where(up, 1, tl.where(down, 0, st)), valid)
    tl.store(NEW_EVID + idx, tl.where(up, RESET, tl.where(down, -RESET, e)), valid)
    # Integer atomic addition is order independent. Keep int64 for the governor.
    n = tl.sum((valid & (up | down)).to(tl.int32), axis=None)
    tl.atomic_add(COUNT, n.to(tl.int64), sem="relaxed")


@triton.jit
def _install(BITS, ALPHA, BETA, WEIGHT, N: tl.constexpr, COLS: tl.constexpr,
             BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    a = tl.load(ALPHA + i // COLS, valid, other=0.)
    b = tl.load(BETA + i // COLS, valid, other=0.)
    bits = tl.load(BITS + i, valid, other=0).to(tl.float32)
    tl.store(WEIGHT + i, a * bits + b, valid)


def vote(bits, evid, gv, rms, draw, gamma, eta, scale, tau, reset, alarms):
    """Update one active layer. Alarms are shared across the audited step."""
    rows, cols = bits.shape
    transposed = not gv.is_contiguous()
    if (bits.shape != evid.shape or bits.shape != gv.shape or bits.shape != draw.shape
            or rms.shape != (rows, 1) or alarms.shape != (2,)
            or (transposed and not gv.T.is_contiguous())
            or not all(t.is_contiguous() for t in (bits, evid, rms, draw, alarms))):
        raise ValueError("Unsupported S-W22 vote layout")
    if (bits.dtype != torch.uint8 or evid.dtype != torch.int8 or alarms.dtype != torch.int32
            or any(t.dtype != torch.float32 for t in (gv, rms, draw))
            or eta.dtype != torch.float64 or eta.ndim
            or (scale is not None and any(t.dtype != torch.float64 or t.ndim for t in (gamma, scale)))):
        raise ValueError("S-W22 requires FP32 votes and FP64 device coefficients")
    new_bits, new_evid = torch.empty_like(bits), torch.empty_like(evid)
    count = torch.zeros((), device=bits.device, dtype=torch.int64)
    tile = 32
    _vote[(triton.cdiv(cols, tile), triton.cdiv(rows, tile))](
        bits, evid, gv, rms, draw, gamma, eta, scale, new_bits, new_evid, count, alarms,
        rows, cols, transposed, tau, reset, tile, num_warps=4, enable_fp_fusion=False)
    return new_bits, new_evid, count


def install(bits, alpha, beta, weight):
    """Install the exact FP32 affine weights once after the AdamW clamps."""
    rows, cols = bits.shape
    if (bits.shape != weight.shape or alpha.shape != (rows,) or beta.shape != (rows,)
            or not all(t.is_contiguous() for t in (bits, alpha, beta, weight))
            or bits.dtype != torch.uint8
            or any(t.dtype != torch.float32 for t in (alpha, beta, weight))):
        raise ValueError("Unsupported S-W22 installation layout or precision")
    block = 1024
    _install[(triton.cdiv(bits.numel(), block),)](
        bits, alpha, beta, weight, bits.numel(), cols, block, num_warps=4, enable_fp_fusion=False)
