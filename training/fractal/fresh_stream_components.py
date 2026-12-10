"""Fresh paired fixed-record boundary comparison for the pinned Round-11 build.

The context-on record selection is frozen before any single-context (B2)
encoding. Both arms serialize real indexed and self-delimiting sequential
wires and use the independent rational component decoder. This does not
measure a reoptimized context-off allocator or a shuffle null.
"""
from __future__ import annotations

from hashlib import sha256
import json
import math

from . import round9_codec, round10_codec
from . import round11_codec as codec
from . import round11_matched_ablation as fixed
from . import round11_matched_decoder as independent
from . import round11_sequential as sequential
from . import round11_stream as indexed
from .round7_codec import transform

CURRENT_BUILD = "836a4b4d8482f58772b9dea3342c17c89b1f1df4"
ORIGINAL_BOUNDARY_BUILD = fixed.OLD_BASE
IMPROVED_BOUNDARY_BUILD = fixed.BASE
BUDGET = fixed.BUDGET


def _digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode()).hexdigest()


def _grid(row):
    return tuple(tuple(r) for r in row["grid"])


def _canonical_stream(stream):
    return tuple((label, tuple(tuple(r) for r in grid)) for label, grid in stream)


def build_fixed_records(stream, *, persistent_boundary):
    """Full-retention optimum in the declared restricted sequential alphabet.

    With the S1-style 16 parity/16 jagged stream, all parity slots use flat
    plaquette records and all jagged slots require counting records. All
    eligible counting variants advance the same state, so choosing their
    shortest canonical wire in each slot is exact within this alphabet.
    This is not an optimum over the larger indexed allocator's menu.
    """
    w, bw = codec.fresh_weights(), codec.fresh_boundary_weights()
    records = []
    for label, grid in _canonical_stream(stream):
        boundary, defects = transform(grid)
        if label == "parity":
            if defects:
                raise ValueError("parity slot has interior defects")
            records.append(round9_codec.encode_plaquette(grid))
        elif label == "jagged":
            if not defects:
                raise ValueError("jagged slot has no interior defects; forced-history proof does not apply")
            symbols = round10_codec.context_symbols(grid, 24)
            rec = codec.counting_candidate(boundary, symbols, w,
                                           persistent_boundary_weights=bw if persistent_boundary else None)
            if not persistent_boundary:
                codec.advance_boundary(bw, boundary)
            records.append(rec)
        else:
            raise ValueError(f"unexpected family {label!r}")
    return tuple(records)


def _normalize_records(records):
    return tuple(r if isinstance(r, str) else r.record for r in records)


def assert_boundary_equal(left, right):
    """Compare the complete independently decoded component, not just grid/symbols.

    Deliberately shared by the positive comparison and negative fixture. The
    component includes exact rational endpoints, canonical boundary cell,
    selector, raw symbols, boundary model, including prior and next state.
    """
    a, b = left["boundary_component"], right["boundary_component"]
    if a != b:
        differing = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
        raise AssertionError(f"boundary component mismatch at slot {left['slot']}: " + ", ".join(differing))


def _invalid_lengths(records):
    return [{"slot": i, "record_bits": len(r)} for i, r in enumerate(records)
            if not independent.MIN_RECORD_BITS <= len(r) <= independent.MAX_RECORD_BITS]


def _decode_both(records, grids, *, force_single):
    """Serialize both wire formats and independently decode their real bytes."""
    a_bytes = indexed.encode_stream(records)
    b_bytes = sequential.encode_stream(records, force_single=force_single)
    a = independent.decode_indexed(a_bytes, slots=len(grids), force_single=force_single)
    b = independent.decode_sequential(b_bytes)
    if not ([_grid(r) for r in a["records"]] == grids == [_grid(r) for r in b["records"]]):
        raise AssertionError("independent decoded grids differ from the source")
    if not ([r["record_bitstring"] for r in a["records"]] == list(records) ==
            [r["record_bitstring"] for r in b["records"]]):
        raise AssertionError("independent decoder record bits differ from the source records")
    for left, right in zip(a["records"], b["records"]):
        assert_boundary_equal(left, right)
    if (a["boundary_counts_zero_one"] != b["boundary_counts_zero_one"] or
            a["interior_counts_zero_one"] != b["interior_counts_zero_one"]):
        raise AssertionError("indexed and sequential replayed histories differ")
    if a["indexed_bits"] != b["indexed_bits"] or a["indexed_bits"] != sum(map(len, records)):
        raise AssertionError("independent indexed bill mismatch")
    # The independent decoder checks record and framing charges, canonical
    # cells, state replays and source-grid exactness; cross-check native
    # indexed parsing/evaluation as well. The native sequential reference
    # parser scans each candidate prefix; the independent parser instead
    # reads the canonical record boundary exactly from the entire suffix.
    native = indexed.decode_stream(a_bytes, count=len(grids), force_single=force_single)
    if [r.grid for r in native.records] != grids or [r.record for r in native.records] != list(records):
        raise AssertionError("native indexed decode mismatch")
    if native.accounting["indexed_bits"] != a["indexed_bits"]:
        raise AssertionError("native indexed bill mismatch")
    if a["physical_bits"] != 8 * len(a_bytes) or b["physical_bits"] != 8 * len(b_bytes):
        raise AssertionError("independent framing charge mismatch")
    return a, b, a_bytes, b_bytes


def _receipt(decoded):
    a, b, a_bytes, b_bytes = decoded
    n, bits = len(a["records"]), a["indexed_bits"]
    return {
        "record_bits": bits,
        "records": n,
        "scales_retained": n * 5,
        "exact_grids": n,
        "record_lengths": [r["record_bits"] for r in a["records"]],
        "indexed": {"indexed_bits": bits, "physical_envelope_bits": a["physical_bits"],
                    "framing": a["framing"], "sha256": a["sha256"], "hex": a_bytes.hex(),
                    "at_or_below_budget": bits <= BUDGET, "overflow": bits > BUDGET,
                    "perfect": bits <= BUDGET},
        "sequential": {"physical_bits": b["physical_bits"], "framing": b["framing"],
                       "sha256": b["sha256"], "hex": b_bytes.hex(), "version": b["version"],
                       "at_or_below_budget": b["physical_bits"] <= BUDGET,
                       "overflow": b["physical_bits"] > BUDGET,
                       "perfect": b["physical_bits"] <= BUDGET},
        "boundary_counts_zero_one": a["boundary_counts_zero_one"],
        "interior_counts_zero_one": a["interior_counts_zero_one"],
        "counting_slots": [r["slot"] for r in a["records"] if r["mode"] != "flat"],
        "modes": [r["mode"] for r in a["records"]],
        "boundary_history": [{"slot": r["slot"], "mode": r["mode"],
                              "weights_before": r["boundary_weights_before"],
                              "weights_after": r["boundary_weights_after"],
                              "component_sha256": _digest(r["boundary_component"]),
                              "interior_weights_before_sha256": _digest(r["interior_weights_before"]),
                              "interior_weights_after_sha256": _digest(r["interior_weights_after"])}
                             for r in a["records"]],
        "totals": a["totals"],
    }


def compare_fixed_records(stream, context_on_records, *, persistent_boundary):
    """Compare an actual full-retention context-on seal to its fixed B2 control.

    Out-of-format records are not silently removed, clipped or fabricated:
    an affected pair is explicitly unrepresentable under the pinned wire
    contract, and has no measured physical gain. All other assertions fail
    loudly. No budget cap is imposed on either full-retention arm.
    """
    stream = _canonical_stream(stream)
    grids = [g for _, g in stream]
    labels = [label for label, _ in stream]
    context_on_records = _normalize_records(context_on_records)
    if len(context_on_records) != len(stream):
        raise ValueError("fixed record count differs from stream count")
    identity = {
        "comparison_build_commit": CURRENT_BUILD,
        "boundary_build_origin_commit": IMPROVED_BOUNDARY_BUILD if persistent_boundary else ORIGINAL_BOUNDARY_BUILD,
        "boundary_build": "improved_persistent_difference_KT" if persistent_boundary else "original_local_chain",
        "record_selection_scope": "frozen context-on B1-compatible restricted-alphabet full-retention table-free flat/counting records; not necessarily the unrestricted indexed-menu winner; no context-off reselection",
        "boundary_identity_scope": "identical independent decoded components including tag/selector, raw/symbol bits, canonical boundary cell, exact interval and prior/after weights",
        "budget_bits": BUDGET,
        "denominators": {"streams_attempted": 1, "records_attempted": len(stream),
                         "scales_attempted": 5 * len(stream),
                         "jagged_records_attempted": labels.count("jagged"),
                         "interior_symbols_in_jagged_records_attempted": 225 * labels.count("jagged")},
    }
    invalid = _invalid_lengths(context_on_records)
    if invalid:
        return {**identity, "status": "unrepresentable", "invalid_arm": "context_on",
                "invalid_records": invalid,
                "invalid_candidate_record_lengths": list(map(len, context_on_records)),
                "invalid_candidate_record_bits": sum(map(len, context_on_records)),
                "boundary_component_assertions_passed": 0}
    context_on = _decode_both(context_on_records, grids, force_single=False)
    sealed = context_on[0]
    if not persistent_boundary and any(r["mode"] == "persistent" for r in sealed["records"]):
        raise AssertionError("original-boundary seal contains a persistent-boundary record")
    if any((r["mode"] == "flat") != (label == "parity") for r, label in zip(sealed["records"], labels)):
        raise AssertionError("fixed mode/history does not match forced parity/jagged alphabet")
    if tuple(fixed.encode_fixed(sealed, False)) != context_on_records:
        raise AssertionError("fixed context-on reconstruction is not bitwise identical to its actual seal")
    off_records = tuple(fixed.encode_fixed(sealed, True))
    invalid = _invalid_lengths(off_records)
    if invalid:
        return {**identity, "status": "unrepresentable", "invalid_arm": "context_off",
                "invalid_records": invalid, "context_on": _receipt(context_on),
                "invalid_candidate_record_lengths": list(map(len, off_records)),
                "invalid_candidate_record_bits": sum(map(len, off_records)),
                "boundary_component_assertions_passed": 0}
    context_off = _decode_both(off_records, grids, force_single=True)
    a, b = context_on[0], context_off[0]
    if a["boundary_counts_zero_one"] != b["boundary_counts_zero_one"]:
        raise AssertionError("matched arm boundary histories differ")
    visits = sum(sum(p) for p in a["interior_counts_zero_one"])
    if visits != 225 * labels.count("jagged"):
        raise AssertionError("matched interior visit count does not equal 225 per jagged record")
    if visits != sum(sum(p) for p in b["interior_counts_zero_one"]):
        raise AssertionError("matched arms visit different numbers of interior symbols")
    if any(p != [0, 0] for p in b["interior_counts_zero_one"][1:]):
        raise AssertionError("pooled arm unexpectedly trained nonzero contexts")
    rows = []
    for ra, rb, label in zip(a["records"], b["records"], labels):
        assert_boundary_equal(ra, rb)
        if any(ra[k] != rb[k] for k in ("boundary_attributed_bits", "mode_tag_bits", "selector_bits", "boundary_ideal_bits")):
            raise AssertionError(f"matched non-interior bits differ at slot {ra['slot']}")
        gain = rb["record_bits"] - ra["record_bits"]
        if gain != rb["interior_attributed_bits"] - ra["interior_attributed_bits"]:
            raise AssertionError(f"matched gain does not equal attributed interior change at slot {ra['slot']}")
        rows.append({"slot": ra["slot"], "family": label, "mode": ra["mode"],
                     "context_bits": ra["record_bits"], "single_bits": rb["record_bits"],
                     "gain_bits": gain, "ideal_gain_bits": rb["interior_ideal_bits"] - ra["interior_ideal_bits"],
                     "boundary_attributed_bits": ra["boundary_attributed_bits"],
                     "boundary_weights_before": ra["boundary_weights_before"],
                     "boundary_weights_after": ra["boundary_weights_after"],
                     "boundary_component_identical": True,
                     "boundary_component_sha256": _digest(ra["boundary_component"])})
    gain = b["indexed_bits"] - a["indexed_bits"]
    if sum(r["gain_bits"] for r in rows) != gain:
        raise AssertionError("matched per-record gains do not sum to indexed gain")
    jagged = labels.count("jagged")
    identity["denominators"].update({"streams_matched": 1, "records_matched": len(rows),
                                    "jagged_records_matched": jagged,
                                    "interior_symbols_visited_in_each_arm": visits,
                                    "context_off_indexed_bits": b["indexed_bits"],
                                    "context_off_sequential_bits": context_off[1]["physical_bits"],
                                    "context_off_interior_attributed_bits": b["totals"]["interior_attributed_bits"],
                                    "context_off_ideal_interior_bits": b["totals"]["interior_ideal_bits"]})
    return {**identity, "status": "matched", "context_on": _receipt(context_on),
            "context_off": _receipt(context_off), "matched_indexed_gain_bits": gain,
            "matched_sequential_gain_bits": context_off[1]["physical_bits"] - context_on[1]["physical_bits"],
            "matched_ideal_interior_gain_bits": math.fsum(r["ideal_gain_bits"] for r in rows),
            "boundary_component_assertions_passed": len(rows), "rows": rows}


def measure_fixed(stream, *, original_records=None, improved_records=None):
    """Paired original/improved-boundary fixed-component readings on one stream.

    Callers may pass their actual uncapped context-on restricted wires' record
    sequences, ensuring the comparison shares selection with that run. Omit
    them to construct the full-retention restricted alphabet selections. Both
    options freeze context-on modes, selectors and counting history.
    """
    stream = _canonical_stream(stream)
    if original_records is None:
        original_records = build_fixed_records(stream, persistent_boundary=False)
    if improved_records is None:
        improved_records = build_fixed_records(stream, persistent_boundary=True)
    return {
        "reading_1_original_boundary_matched": compare_fixed_records(stream, original_records, persistent_boundary=False),
        "reading_2_improved_boundary_matched": compare_fixed_records(stream, improved_records, persistent_boundary=True),
    }


def negative_fixture():
    """A real history perturbation that preserves every decoded grid value.

    Encode the same two constant grids in each arm. The first is a flat
    zero grid in one arm and a zero-escape counting grid in the other, so the
    persistent-boundary target's prior differs despite identical source
    grids, target mode and target boundary symbols. Apply the *same* exact
    assertion as the positive comparisons to that target record only.
    """
    zero = tuple((0,) * 16 for _ in range(16))
    one = tuple((1,) * 16 for _ in range(16))
    grids = [zero, one]
    arms = []
    for train in (False, True):
        w, bw = codec.fresh_weights(), codec.fresh_boundary_weights()
        if train:
            first = codec.encode(zero, "StreamKT24", weights=w, boundary_mode="zero")
            codec.advance_boundary(bw, transform(zero)[0])
        else:
            first = round9_codec.encode_plaquette(zero)
        target = codec.encode_persistent(one, w, bw)
        arms.append(_decode_both((first, target), grids, force_single=False))
    a, b = arms[0][0]["records"][1], arms[1][0]["records"][1]
    if _grid(a) != _grid(b) or a["mode"] != b["mode"] or a["boundary_symbol_bitstring"] != b["boundary_symbol_bitstring"]:
        raise AssertionError("negative fixture did not preserve target grid/mode/boundary symbols")
    if a["boundary_weights_before"] == b["boundary_weights_before"]:
        raise AssertionError("negative fixture did not alter target boundary history")
    failed = False
    error = None
    try:
        assert_boundary_equal(a, b)
    except AssertionError as exc:
        failed = True
        error = str(exc)
    ca, cb = a["boundary_component"], b["boundary_component"]
    return {"build_commit": CURRENT_BUILD,
            "status": "expected_assertion_failure" if failed else "finding_assertion_did_not_fail",
            "component_assertion_failed": failed, "assertion_error": error,
            "target_slot": 1, "decoded_all_grids_identical": True,
            "target_modes_identical": True, "target_boundary_symbols_identical": True,
            "target_mode": a["mode"], "target_boundary_symbols": a["boundary_symbol_bitstring"],
            "different_component_fields": sorted(k for k in ca.keys() | cb.keys() if ca.get(k) != cb.get(k)),
            "original_target_component": ca, "perturbed_target_component": cb,
            "no_counting_prefix": _receipt(arms[0]), "counting_prefix": _receipt(arms[1])}
