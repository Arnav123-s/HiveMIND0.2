"""Independent score and arithmetic round trip. Run python verify.py PANEL_DIR PILOT_DIR."""

import hashlib
import json
import math
import sys
from bisect import bisect_right
from itertools import chain, repeat
from pathlib import Path

import numpy as np


ARMS = ("bare", "fixed", "integrated")
CONTEXT = 512
TOLERANCE = 1e-5
CDF_BITS, STATE_BITS = 40, 96
TOTAL, FULL = 1 << CDF_BITS, 1 << STATE_BITS
HALF, QUARTER = FULL // 2, FULL // 4


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def score(logits, raw):
    """FP64 log-sum-exp in bits and a strictly increasing integer CDF."""
    shifted = logits.astype(np.float64)
    shifted -= shifted.max(axis=1, keepdims=True)
    targets = np.frombuffer(raw, dtype=np.uint8)
    with np.errstate(under="ignore"):
        weights = np.exp(shifted)
    bits = np.log2(weights.sum(axis=1)) - shifted[np.arange(len(raw)), targets] / math.log(2)

    # Reserve one count for each symbol, then round the cumulative free mass.
    np.cumsum(weights, axis=1, out=weights)
    weights /= weights[:, -1:].copy()
    cdf = np.zeros((len(raw), 257), dtype=np.int64)
    cdf[:, 1:] = np.rint(weights * (TOTAL - 256)).astype(np.int64) + np.arange(1, 257)
    require(np.all(cdf[:, -1] == TOTAL) and np.all(np.diff(cdf) > 0), "invalid CDF")
    return bits, cdf


def subdivide(lo, hi, row, symbol):
    width = hi - lo
    return (lo + width * int(row[symbol]) // TOTAL,
            lo + width * int(row[symbol + 1]) // TOTAL)


def renormalization(lo, hi):
    """Return the origin of the half to expand, or None to stop."""
    if hi <= HALF:
        return 0
    if lo >= HALF:
        return HALF
    if lo >= QUARTER and hi <= 3 * QUARTER:
        return QUARTER
    return None


def encode(raw, cdf):
    lo, hi = 0, FULL  # Half-open interval.
    stream = bytearray()
    pending = 0

    def emit(bit):
        nonlocal pending
        stream.append(bit)
        stream.extend(bytes([1 - bit]) * pending)
        pending = 0

    for symbol, row in zip(raw, cdf, strict=True):
        lo, hi = subdivide(lo, hi, row, symbol)
        while (origin := renormalization(lo, hi)) is not None:
            if origin == QUARTER:
                pending += 1
            else:
                emit(int(origin == HALF))
            lo, hi = 2 * (lo - origin), 2 * (hi - origin)

    # Each expansion doubled the interval. Undo them to recover its information.
    interval_bits = len(stream) + pending - math.log2((hi - lo) / FULL)
    pending += 1
    emit(int(lo >= QUARTER))
    return np.packbits(np.frombuffer(stream, dtype=np.uint8)).tobytes(), len(stream), interval_bits


def decode(payload, cdf):
    # Known document length. Read MSB first, extending the final prefix with zeros.
    source = chain((int(v) for v in np.unpackbits(np.frombuffer(payload, dtype=np.uint8))), repeat(0))
    lo, hi, code = 0, FULL, 0
    for _ in range(STATE_BITS):
        code = 2 * code + next(source)
    result = bytearray()
    for row in cdf:
        require(lo <= code < hi, "decoder outside interval")
        scaled = ((code - lo + 1) * TOTAL - 1) // (hi - lo)
        symbol = bisect_right(row, scaled) - 1
        result.append(symbol)
        lo, hi = subdivide(lo, hi, row, symbol)
        while (origin := renormalization(lo, hi)) is not None:
            lo, hi = 2 * (lo - origin), 2 * (hi - origin)
            code = 2 * (code - origin) + next(source)
    return bytes(result)


def summary(size, bits, reference, max_error, coding):
    bpb, ref_bpb = bits / size, reference / size
    return dict(bytes=size, nll_bits=bits, bpb=bpb, reference_bits=reference,
                reference_bpb=ref_bpb, abs_total_bits_error=abs(bits - reference),
                abs_bpb_error=abs(bpb - ref_bpb), max_abs_byte_error_bits=max_error,
                coding=coding, roundtrip=True,
                ok=max_error <= TOLERANCE and abs(bpb - ref_bpb) <= TOLERANCE)


def document(folder, name, raw):
    key = f"{folder.name}/{name}"
    size = len(raw)
    data = (folder / (name + ".f32")).read_bytes()
    ref_data = (folder / (name + ".f64")).read_bytes()
    require(len(data) == size * 256 * 4 and len(ref_data) == size * 8, f"{key} incorrect length")
    logits = np.frombuffer(data, dtype="<f4").reshape(size, 256)
    ref = np.frombuffer(ref_data, dtype="<f8")
    require(np.all(np.isfinite(logits)) and np.all(np.isfinite(ref)), f"{key} nonfinite input")
    require(np.all(ref >= 0), f"{key} negative reference bits")
    require(np.all(logits[::CONTEXT] == 0), f"{key} nonzero context reset")
    bits, cdf = score(logits, raw)
    error = np.abs(bits - ref)
    worst = int(error.argmax())

    nll = math.fsum(bits)
    counts = np.diff(cdf)[np.arange(size), np.frombuffer(raw, dtype=np.uint8)]
    quantized = math.fsum(-math.log2(int(n) / TOTAL) for n in counts)
    payload, length, interval = encode(raw, cdf)
    require(decode(payload, cdf) == raw, f"{key} failed arithmetic roundtrip")
    stored = len(payload) * 8
    coding = dict(cdf_bits_cost=quantized - nll, interval_rounding_bits_cost=interval - quantized,
                  finite_precision_bits_cost=interval - nll, termination_bits_cost=length - interval,
                  padding_bits_cost=stored - length, encoded_bits=length, stored_bits=stored)
    result = summary(size, nll, math.fsum(ref), float(error[worst]), coding)
    result.update(worst_byte_offset=worst, sha256=dict(raw=sha(raw), logits=sha(data),
                  reference=sha(ref_data), payload=sha(payload)))
    return result


def verify(panel, pilot):
    files = {p.name: p.read_bytes() for p in sorted(panel.glob("*.txt"))}
    require(files, "no panel .txt files")
    for name, raw in files.items():
        require(raw, f"{name} empty document")
        raw.decode("utf-8", errors="strict")
    total = sum(map(len, files.values()))
    arms = {}
    expected = {name + ext for name in files for ext in (".f32", ".f64")}
    for arm in ARMS:
        folder = pilot / arm
        found = {p.name for p in folder.iterdir() if p.suffix in (".f32", ".f64")}
        require(found == expected, f"{arm} unmatched files {sorted(expected ^ found)}")
        docs = {name: document(folder, name, raw) for name, raw in files.items()}
        coding = {k: sum(d["coding"][k] for d in docs.values())
                  for k in next(iter(docs.values()))["coding"]}
        item = summary(total, math.fsum(d["nll_bits"] for d in docs.values()),
                       math.fsum(d["reference_bits"] for d in docs.values()),
                       max(d["max_abs_byte_error_bits"] for d in docs.values()), coding)
        item["documents"] = docs
        item["ok"] &= all(d["ok"] for d in docs.values())
        arms[arm] = item
    return dict(ok=all(a["ok"] for a in arms.values()), bytes=total, arms=arms,
                context_bytes=CONTEXT, tolerance_bits_per_byte=TOLERANCE,
                coder=dict(cdf_bits=CDF_BITS, state_bits=STATE_BITS,
                           framing="One stream per document, lengths and CDFs supplied separately"))


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 3, "usage: python verify.py PANEL_DIR PILOT_DIR")
        report = verify(Path(sys.argv[1]), Path(sys.argv[2]))
        output = json.dumps(report, indent=2, allow_nan=False)
    except (OSError, ValueError, ArithmeticError) as exc:
        print(json.dumps(dict(ok=False, error=str(exc))))
        sys.exit(2)
    print(output)
    sys.exit(0 if report["ok"] else 1)
