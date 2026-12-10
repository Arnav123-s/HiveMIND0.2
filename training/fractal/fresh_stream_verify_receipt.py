"""Readback verifier for the fresh-stream commission receipt.

No allocator, fitter, candidate search, fresh experiment driver, or reported
summary is trusted for this check. Independently regenerate each registered
source, decode the actual indexed and standalone bytes, verify every retained
scale and physical charge, compare exact independent boundary components, and
recompute aggregate counts. For a fixed control outside the 3..258-bit wire
record limit, only reconstruct its deterministic fixed-record candidate lengths
to verify the declared format failure; no physical gain is credited.

Run: python -m training.fractal.fresh_stream_verify_receipt --receipt PATH
Early checkpoint review (non-aggregate only): --checkpoints PATH --indices N ...
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median

from . import round2_sieve as source_generator, round7_part_b as walks
from . import round9_codec, round10_codec, round11_codec as codec
from . import round11_stream as wire, round11_matched_decoder as component
from .round7_codec import transform

ROOT = Path(__file__).resolve().parents[2]
GATE_PATH = ROOT / "training/fractal/fresh_stream_gate.json"
PROTOCOL_PATH = ROOT / "training/reports/fractal_fresh_stream_n200_protocol.json"
ORIGINAL = "2027e3d38a1ec8bd418ab8f772c6a2eb6e56c091"
IMPROVED = "836a4b4d8482f58772b9dea3342c17c89b1f1df4"
HARNESS = "820a20cc8e2b6ee8133bb305e558e21682f10a03"
RECHECK = "52172e48245274104d6986604115b4289bfd4d93"
GATE_DIGEST = "a1bcf160efa2441456cde9cc8f3f688cd5d0b28441b2eba38caf9c8bd9b97612"
PINNED_DIGEST = "b3723d759bb05a7ea85da38bb2705b2dd3a0f096a2e0b3a92441ae6e8f340b93"
BUDGET = 2560
N_SCALES = 160
COMPONENT_NAMES = ("reading_1_original_boundary_matched", "reading_2_improved_boundary_matched")


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def checked_bytes(arm, *, key="hex"):
    raw = bytes.fromhex(arm[key])
    assert raw.hex() == arm[key]
    assert sha256(raw).hexdigest() == arm["sha256"]
    return raw


def regenerate(row, index):
    assert row["stream"] == index
    assert row["standard_seed"] == 3_100_000_000 + 2*index
    assert row["walk_seed"] == 3_100_000_001 + 2*index
    paths = iter(walks.walk_paths(row["walk_seed"]))
    stream = tuple((family,grid) if family == "parity" else ("jagged",walks.walk_blob(next(paths),5))
                   for family, grid in source_generator.generate_stream(row["standard_seed"]))
    assert next(paths, None) is None
    assert Counter(f for f, _ in stream) == {"jagged": 16, "parity": 16}
    assert row["slot_families"] == [f for f, _ in stream]
    assert row["source_sha256"] == digest(stream) != PINNED_DIGEST
    return stream


def verify_history(plan, dec):
    """Read all state transitions from decoded grids, not the source fitter."""
    history = plan.get("counting_history")
    interior = [[0, 0] for _ in range(24)]
    bw = [0, 0]
    rows = []
    for i, rec in enumerate(dec.records):
        if rec.mode not in ("StreamKT24", codec.PERSISTENT_MODE):
            continue
        mode = "persistent" if rec.mode == codec.PERSISTENT_MODE else codec.boundary_mode(rec.record)
        ib, bb = [p[:] for p in interior], bw[:]
        for c,d in round10_codec.context_symbols(rec.grid, 24):
            interior[c][d] += 1
        for b in transform(rec.grid)[0][1:]:
            bw[b] += 1
        rows.append({"slot": i, "mode": rec.mode, "boundary_mode": mode,
                     "interior_counts_before": ib,
                     "interior_counts_after": [p[:] for p in interior],
                     "boundary_counts_before": bb, "boundary_counts_after": bw[:]})
    slots = [r["slot"] for r in rows]
    assert dec.accounting["counting"]["slots"] == slots
    assert dec.accounting["counting"]["counts_zero_one"] == interior
    if "boundary_counts_zero_one" in dec.accounting["counting"]:
        assert dec.accounting["counting"]["boundary_counts_zero_one"] == bw
    assert plan["persistent_counting_records"] == len(slots)
    assert sum(map(sum,interior)) == 225*len(slots)
    assert sum(bw) == 30*len(slots)
    if history is not None:
        assert history == {"slots": slots, "interior_counts_zero_one": interior,
                           "boundary_counts_zero_one": bw, "interior_visits": 225*len(slots),
                           "boundary_difference_visits": 30*len(slots),
                           "transmitted_interior_parameters_bits": 0,
                           "transmitted_boundary_parameters_bits": 0, "rows": rows}


def verify_indexed_plan(plan, stream, *, full, improved, historical=False):
    raw = checked_bytes(plan, key="serialized_hex")
    dec = wire.decode_stream(raw, count=32)
    ev = wire.evaluate(dec, stream)
    assert wire.encode_stream([r.record for r in dec.records], dec.tables) == raw
    acc = dec.accounting
    score, actual = ev["exact_pattern_scales"], ev["actual_complete_scales"]
    # evaluate verifies every known count independently against source.
    assert plan["scales_retained"] == score and plan["actual_complete_scales"] == actual
    assert len(dec.records) == 32
    exact_grids = sum(r.grid is not None for r in dec.records)
    if full:
        assert score == actual == N_SCALES and exact_grids == 32
    else:
        assert acc["indexed_bits"] <= BUDGET
    fields = {"indexed_bits": acc["indexed_bits"], "table_bits": acc["table_bits"],
              "record_bits": sum(r.bits for r in dec.records),
              "directory_bits": 8*len(dec.records), "padding_bits": (-acc["indexed_bits"])%8,
              "slot_modes": [r.mode for r in dec.records],
              "mode_counts": dict(Counter(r.mode for r in dec.records)),
              "mode_counts_by_family": {f: dict(Counter(r.mode for r,(family,_) in zip(dec.records,stream)
                                                         if f == family)) for f in ("parity","jagged")},
              "local_adaptive_counting_records": sum(r.mode in ("KT3","CodedKT3") for r in dec.records),
              "fitted_table_records": sum(r.mode in ("Frozen3","Frozen24","CodedFrozen3","CodedFrozen24")
                                         for r in dec.records)}
    for k,v in fields.items():
        assert plan[k] == v, k
    assert acc["indexed_bits"] == acc["record_bits"] + acc["table_bits"]
    assert acc["table_bits"] == sum(5*len(t) for t in dec.tables.values())
    physical = 8*len(raw)
    assert physical == acc["physical_bits"] == fields["indexed_bits"]+fields["directory_bits"]+fields["padding_bits"]
    assert plan["standalone_bits" if historical else "physical_bits"] == physical
    perfect = score == actual == N_SCALES and exact_grids == 32 and acc["indexed_bits"] <= BUDGET
    if not historical:
        assert plan["perfect"] == perfect and plan["overflow"] == (acc["indexed_bits"] > BUDGET)
        assert plan["reconstruction_errors"] == 0 and plan["exact_grids"] == exact_grids
        assert plan["physical_bytes"] == len(raw)
        assert plan["record_lengths"] == [r.bits for r in dec.records]
        assert plan["table_values"] == {k:list(v) for k,v in dec.tables.items()}
        assert plan["table_bits_by_mode"] == acc["table_bits_by_mode"]
        assert len(plan["slot_records"]) == len(dec.records)
    if not improved:
        assert all(r.mode != codec.PERSISTENT_MODE for r in dec.records)
    ranks, drops = Counter(), []
    for slot, (rec, pattern, (family,grid)) in enumerate(zip(dec.records, ev["patterns"], stream)):
        if rec.grid is not None:
            assert rec.grid == grid
        rank = ranks[family]
        ranks[family] += 1
        nominal_missing = sorted(set(range(5))-set(rec.nominal_scales))
        if nominal_missing:
            drops.append({"slot":slot,"family":family,"family_index":rank,"mode":rec.mode,
                          "nominal_dropped_scales":nominal_missing,
                          "actually_incomplete_scales":sorted(set(range(5))-set(pattern["actual_complete_scales"]))})
        if not historical:
            claimed=plan["slot_records"][slot]
            assert claimed["slot"] == slot and claimed["family"] == family
            assert claimed["mode"] == rec.mode and claimed["bits"] == rec.bits
            assert sum(claimed["fields"].values()) == rec.bits
            assert claimed["nominal_scales"] == pattern["nominal_scales"]
            assert claimed["actual_complete_scales"] == pattern["actual_complete_scales"]
            assert claimed["known_counts_by_scale"] == pattern["known_counts_by_scale"]
            assert claimed["exact_grid"] == (rec.grid is not None)
            if rec.mode in ("StreamKT24",codec.PERSISTENT_MODE):
                assert claimed["boundary_mode"] == ("persistent" if rec.mode == codec.PERSISTENT_MODE
                                                     else codec.boundary_mode(rec.record))
    assert plan["drops"] == drops
    assert sum(len(d["nominal_dropped_scales"]) for d in drops) == N_SCALES-score
    assert score == sum(rec.score for rec in dec.records)
    verify_history(plan, dec)
    return perfect


def verify_indexed_build(build, stream, *, improved, historical=False):
    if not historical:
        assert build["build"] == (IMPROVED if improved else ORIGINAL)
        assert build["persistent_boundary_candidate_enabled"] == improved
        assert build["frozen_ensemble_harness_commit"] == HARNESS
    full, budget = build["full"], build["budget"]
    pf = verify_indexed_plan(full,stream,full=True,improved=improved,historical=historical)
    pb = verify_indexed_plan(budget,stream,full=False,improved=improved,historical=historical)
    assert pf == pb == (full["indexed_bits"] <= BUDGET)
    if pf:
        assert full["serialized_hex"] == budget["serialized_hex"]
    bounds = build["search_min_score_attempts"]
    assert bounds[0] == 156 and len(bounds) in (1,2)
    if len(bounds)==2:
        assert 0 <= bounds[1] < 156
    frontier = {int(k): v for k,v in build["frontier"].items()}
    assert set(frontier) == set(range(bounds[-1],161))
    ordered = [frontier[s] for s in sorted(frontier)]
    assert ordered == sorted(ordered)
    assert frontier[160] == full["indexed_bits"]
    assert max(s for s,c in frontier.items() if c<=BUDGET) == budget["scales_retained"]
    assert frontier[budget["scales_retained"]] == budget["indexed_bits"]
    return pb


def _grid(row):
    return tuple(tuple(r) for r in row["grid"])


def _same_decoded(aa, bb):
    assert len(aa["records"]) == len(bb["records"])
    for a,b in zip(aa["records"],bb["records"]):
        assert a["record_bitstring"] == b["record_bitstring"]
        assert a["boundary_component"] == b["boundary_component"]
        assert a["interior_weights_before"] == b["interior_weights_before"]
        assert a["interior_weights_after"] == b["interior_weights_after"]
    for k in ("interior_counts_zero_one","boundary_counts_zero_one","totals","indexed_bits"):
        assert aa[k] == bb[k]


def verify_component_arm(arm, grids, *, pooled):
    indexed = checked_bytes(arm["indexed"])
    sequential = checked_bytes(arm["sequential"])
    a = component.decode_indexed(indexed,slots=len(grids),force_single=pooled)
    b = component.decode_sequential(sequential)
    assert a["force_single"] == b["force_single"] == pooled
    assert b["version"] == ("B2" if pooled else "B1")
    assert [_grid(r) for r in a["records"]] == grids == [_grid(r) for r in b["records"]]
    _same_decoded(a,b)
    record_bits = a["indexed_bits"]
    assert arm["record_bits"] == record_bits == sum(r["record_bits"] for r in a["records"])
    n=len(a["records"])
    assert arm["records"] == arm["exact_grids"] == n and arm["scales_retained"] == 5*n
    assert arm["record_lengths"] == [r["record_bits"] for r in a["records"]]
    assert arm["modes"] == [r["mode"] for r in a["records"]]
    assert arm["counting_slots"] == [r["slot"] for r in a["records"] if r["mode"]!="flat"]
    assert arm["totals"] == a["totals"]
    for key in ("interior_counts_zero_one","boundary_counts_zero_one"):
        assert arm[key] == a[key]
    assert arm["boundary_history"] == [
        {"slot":r["slot"], "mode":r["mode"], "weights_before":r["boundary_weights_before"],
         "weights_after":r["boundary_weights_after"],"component_sha256":digest(r["boundary_component"]),
         "interior_weights_before_sha256":digest(r["interior_weights_before"]),
         "interior_weights_after_sha256":digest(r["interior_weights_after"])} for r in a["records"]]
    for k,dec,raw,charge in (("indexed",a,indexed,record_bits),("sequential",b,sequential,b["physical_bits"])):
        claim=arm[k]
        assert claim["framing"] == dec["framing"]
        assert claim["sha256"] == dec["sha256"]
        assert (claim["at_or_below_budget"],claim["perfect"],claim["overflow"]) == (
            charge<=BUDGET,charge<=BUDGET,charge>BUDGET)
        assert dec["physical_bits"] == 8*len(raw)
        assert dec["physical_bits"] == record_bits + sum(dec["framing"][f] for f in ("directory","header","terminator","padding"))
    assert arm["indexed"]["indexed_bits"] == record_bits
    assert arm["indexed"]["physical_envelope_bits"] == 8*len(indexed)
    assert arm["sequential"]["physical_bits"] == 8*len(sequential)
    assert arm["sequential"]["version"] == b["version"]
    return a,b


def _fixed_candidate_lengths(stream, *, persistent, pooled_from_rows=None):
    """Verify a format-rejected candidate only, not an allocated fresh result."""
    w,bw=codec.fresh_weights(),codec.fresh_boundary_weights()
    lengths=[]
    for i,(family,grid) in enumerate(stream):
        boundary, defects=transform(grid)
        if pooled_from_rows is not None:
            row=pooled_from_rows[i]
            assert _grid(row)==grid
            mode=row["mode"]
            if mode=="flat":
                rec=row["record_bitstring"]
            elif mode=="persistent":
                rec=codec.encode_persistent(grid,w,bw,force_single=True)
            else:
                rec=codec.encode(grid,"StreamKT24",weights=w,
                                 boundary_mode={"chain":"coded","raw":"raw","zero":"zero"}[mode],
                                 force_single=True)
                codec.advance_boundary(bw,boundary)
        elif family=="parity":
            assert not defects
            rec=round9_codec.encode_plaquette(grid)
        else:
            assert defects
            rec=codec.counting_candidate(boundary,round10_codec.context_symbols(grid,24),w,
                                         persistent_boundary_weights=bw if persistent else None)
            if not persistent:
                codec.advance_boundary(bw,boundary)
        lengths.append(len(rec))
    return lengths


def verify_component_reading(reading,stream, *, improved, global_full):
    assert reading["comparison_build_commit"] == IMPROVED
    assert reading["boundary_build_origin_commit"] == (RECHECK if improved else ORIGINAL)
    assert reading["boundary_build"] == ("improved_persistent_difference_KT" if improved else "original_local_chain")
    assert reading["budget_bits"] == BUDGET
    grids=[grid for _,grid in stream]
    d={"streams_attempted":1,"records_attempted":32,"scales_attempted":160,
       "jagged_records_attempted":16,"interior_symbols_in_jagged_records_attempted":3600}
    on = reading.get("context_on")
    if on is not None:
        a,asq=verify_component_arm(on,grids,pooled=False)
        assert [r["mode"]=="flat" for r in a["records"]] == [f=="parity" for f,_ in stream]
        assert improved or all(r["mode"]!="persistent" for r in a["records"])
    assert reading["context_on_same_as_global_indexed_full_winner"] == (
        on is not None and on["indexed"]["sha256"] == global_full["sha256"])
    if reading["status"] == "unrepresentable":
        assert reading["boundary_component_assertions_passed"] == 0
        assert "context_off" not in reading and "matched_indexed_gain_bits" not in reading
        assert reading["denominators"] == d
        invalid_arm=reading["invalid_arm"]
        assert invalid_arm in ("context_on","context_off")
        assert (on is None) == (invalid_arm=="context_on")
        lens=_fixed_candidate_lengths(stream,persistent=improved,
                                      pooled_from_rows=None if on is None else a["records"])
        assert reading["invalid_candidate_record_lengths"] == lens
        assert reading["invalid_candidate_record_bits"] == sum(lens)
        invalid=[{"slot":i,"record_bits":n} for i,n in enumerate(lens) if n<3 or n>258]
        assert invalid and reading["invalid_records"] == invalid
        return
    assert reading["status"]=="matched" and on is not None
    b,bsq=verify_component_arm(reading["context_off"],grids,pooled=True)
    assert a["boundary_counts_zero_one"] == b["boundary_counts_zero_one"]
    assert sum(map(sum,a["interior_counts_zero_one"])) == sum(map(sum,b["interior_counts_zero_one"])) == 3600
    assert all(x==[0,0] for x in b["interior_counts_zero_one"][1:])
    d.update({"streams_matched":1,"records_matched":32,"jagged_records_matched":16,
              "interior_symbols_visited_in_each_arm":3600,
              "context_off_indexed_bits":b["indexed_bits"],
              "context_off_sequential_bits":bsq["physical_bits"],
              "context_off_interior_attributed_bits":b["totals"]["interior_attributed_bits"],
              "context_off_ideal_interior_bits":b["totals"]["interior_ideal_bits"]})
    assert reading["denominators"]==d
    gains,ideal=[],[]
    assert len(reading["rows"])==32
    for ra,rb,claimed,(family,_) in zip(a["records"],b["records"],reading["rows"],stream):
        assert ra["boundary_component"] == rb["boundary_component"]
        assert ra["boundary_attributed_bits"] == rb["boundary_attributed_bits"]
        assert ra["mode_tag_bits"] == rb["mode_tag_bits"] and ra["selector_bits"] == rb["selector_bits"]
        gain=rb["record_bits"]-ra["record_bits"]
        assert gain == rb["interior_attributed_bits"]-ra["interior_attributed_bits"]
        igain=rb["interior_ideal_bits"]-ra["interior_ideal_bits"]
        gains.append(gain);ideal.append(igain)
        assert claimed=={"slot":ra["slot"],"family":family,"mode":ra["mode"],
                         "context_bits":ra["record_bits"],"single_bits":rb["record_bits"],
                         "gain_bits":gain,"ideal_gain_bits":igain,
                         "boundary_attributed_bits":ra["boundary_attributed_bits"],
                         "boundary_weights_before":ra["boundary_weights_before"],
                         "boundary_weights_after":ra["boundary_weights_after"],
                         "boundary_component_identical":True,
                         "boundary_component_sha256":digest(ra["boundary_component"])}
    assert reading["matched_indexed_gain_bits"] == sum(gains) == b["indexed_bits"]-a["indexed_bits"]
    assert reading["matched_sequential_gain_bits"] == bsq["physical_bits"]-asq["physical_bits"]
    assert reading["matched_ideal_interior_gain_bits"] == math.fsum(ideal)
    assert reading["boundary_component_assertions_passed"]==32


def verify_row(row, index, protocol_commit):
    assert row["protocol_commit"] == protocol_commit
    stream=regenerate(row,index)
    pf=verify_indexed_build(row["indexed"],stream,improved=True)
    po=verify_indexed_build(row["original_indexed"],stream,improved=False)
    assert row["indexed"]["full"]["indexed_bits"] <= row["original_indexed"]["full"]["indexed_bits"]
    assert row["indexed"]["budget"]["scales_retained"] >= row["original_indexed"]["budget"]["scales_retained"]
    assert not po or pf
    for name,key,improved in zip(COMPONENT_NAMES,("original_indexed","indexed"),(False,True)):
        verify_component_reading(row["fixed_components"][name],stream,improved=improved,
                                 global_full=row[key]["full"])
    on=row["fixed_components"][COMPONENT_NAMES[1]].get("context_on")
    standalone=row["standalone_sequential"]
    if on is None:
        assert standalone["status"]=="unrepresentable" and standalone["physical_bits"] is None
        assert not standalone["perfect"] and standalone["overflow"] is None
    else:
        sq=on["sequential"]
        for k,v in sq.items():
            assert standalone[k]==v
        assert standalone["status"]==("perfect" if sq["perfect"] else "overflow")
        assert standalone["scales_retained"]==160 and standalone["exact_grids"]==32
        assert standalone["scales_retained_within_budget"]==(160 if sq["perfect"] else None)
        for k in ("record_bits","counting_slots","record_lengths","boundary_history",
                  "interior_counts_zero_one","boundary_counts_zero_one"):
            assert standalone[k]==on[k]
        assert standalone["slot_modes"]==on["modes"]
        assert standalone["same_records_as_global_indexed_full_winner"] == (
            on["indexed"]["sha256"] == row["indexed"]["full"]["sha256"])
    return index


def verify_negative(row):
    zero=tuple((0,)*16 for _ in range(16));one=tuple((1,)*16 for _ in range(16))
    a,_=verify_component_arm(row["no_counting_prefix"],[zero,one],pooled=False)
    b,_=verify_component_arm(row["counting_prefix"],[zero,one],pooled=False)
    target_a,target_b=a["records"][1],b["records"][1]
    assert target_a["mode"]==target_b["mode"]=="persistent"
    assert target_a["boundary_symbol_bitstring"]==target_b["boundary_symbol_bitstring"]
    ca,cb=target_a["boundary_component"],target_b["boundary_component"]
    assert ca["boundary_weights_before"] != cb["boundary_weights_before"]
    different=sorted(k for k in ca.keys()|cb.keys() if ca.get(k)!=cb.get(k))
    assert different == row["different_component_fields"]
    assert row["original_target_component"]==ca and row["perturbed_target_component"]==cb
    assert row["component_assertion_failed"] is True and row["status"]=="expected_assertion_failure"
    assert all(row[k] for k in ("decoded_all_grids_identical","target_modes_identical","target_boundary_symbols_identical"))
    assert ca != cb


def verify_gate(gate):
    assert gate["frozen_configuration_commit"]==ORIGINAL and gate["frozen_runner_commit"]==HARNESS
    assert gate["stream_count"]==100 and len(gate["streams"])==100
    perfect=0;scales=[]
    for i,row in enumerate(gate["streams"]):
        stream=regenerate(row,i)
        perfect+=verify_indexed_build(row,stream,improved=False,historical=True)
        scales.append(row["budget"]["scales_retained"])
    src=[r["source_sha256"] for r in gate["streams"]]
    assert len(set(src))==100
    assert digest(src)==gate["source_digest_list_sha256"]==gate["expected_source_digest_list_sha256"]==GATE_DIGEST
    assert perfect==gate["perfect_count"]==88
    assert mean(scales)==gate["mean_scales_retained"]==159.75 and gate["gate_passed"] is True
    assert gate["historical_receipt_comparison"]["exact_rows"]==100
    assert not gate["historical_receipt_comparison"]["different_stream_indices"]
    for arm in ("full","budget"):
        assert all(v==100 for v in gate["historical_receipt_comparison"]["arm_field_matches"][arm].values())
    return set(src)


def _dist(vals):
    vals=list(vals)
    if not vals:
        return {"n":0,"mean":None,"minimum":None,"maximum":None,"median":None}
    return {"n":len(vals),"total":sum(vals),"mean":mean(vals),"minimum":min(vals),
            "maximum":max(vals),"median":median(vals)}


def _verdict(p):
    return "pass" if p>=188 else "replicate" if p>=180 else "fail"


def _verify_indexed_summary(summary,rows,key):
    a=[r[key]["full"] for r in rows]; b=[r[key]["budget"] for r in rows]
    p=sum(x["perfect"] for x in a)
    assert p==sum(x["perfect"] for x in b)
    assert summary["n"]==len(rows)==200 and summary["perfect_count"]==p
    assert summary["overflow_count_uncapped_full"]==sum(x["overflow"] for x in a)
    assert summary["mean_scales_retained"]==mean(x["scales_retained"] for x in b)
    assert summary["retention_histogram"]=={str(k):v for k,v in Counter(x["scales_retained"] for x in b).items()}
    assert summary["verdict"]==(_verdict(p) if key=="indexed" else None)
    for name,arr in (("full",a),("budget",b)):
        assert summary[name+"_indexed_bits"]==_dist(x["indexed_bits"] for x in arr)
        assert summary[name+"_physical_directory_envelope_bits"]==_dist(x["physical_bits"] for x in arr)
        counts=Counter()
        for x in arr: counts.update(x["mode_counts"])
        assert summary[name+"_mode_counts"]==dict(counts)
    return p


def _verify_aggregates(batch):
    rows=batch["streams"]
    perfect=_verify_indexed_summary(batch["indexed_summary"],rows,"indexed")
    _verify_indexed_summary(batch["original_indexed_summary"],rows,"original_indexed")
    old=[r["original_indexed"] for r in rows];new=[r["indexed"] for r in rows]
    pair=batch["paired_indexed_summary"]
    assert pair["paired_n"]==200 and pair["original_build"]==ORIGINAL and pair["improved_build"]==IMPROVED
    assert pair["old_full_indexed_minus_new_full_indexed_bits"]==_dist(
        x["full"]["indexed_bits"]-y["full"]["indexed_bits"] for x,y in zip(old,new))
    assert pair["new_budget_scales_minus_old_budget_scales"]==_dist(
        y["budget"]["scales_retained"]-x["budget"]["scales_retained"] for x,y in zip(old,new))
    for name,orig,imp in (("both_perfect",True,True),("only_improved_perfect",False,True),
                          ("only_original_perfect",True,False),("neither_perfect",False,False)):
        assert pair[name]==sum(a["budget"]["perfect"]==orig and b["budget"]["perfect"]==imp
                               for a,b in zip(old,new))
    st=batch["standalone_summary"];logs=[r["standalone_sequential"] for r in rows]
    valid=[r for r in logs if r["status"]!="unrepresentable"]
    nperfect=sum(r["perfect"] for r in logs)
    assert st["n_attempted"]==len(logs)==200 and st["complete_logs"]==len(valid)
    assert st["perfect_count"]==nperfect and st["overflow_count"]==sum(r["overflow"] for r in valid)
    assert st["unrepresentable_count"]==200-len(valid)
    assert st["mean_scales_retained_complete_logs_uncapped"]==(mean(r["scales_retained"] for r in valid) if valid else None)
    assert st["mean_in_budget_retained_scales"]==(160 if nperfect==200 else None)
    assert st["full_physical_sequential_bits"]==_dist(r["physical_bits"] for r in valid)
    assert st["record_bits"]==_dist(r["record_bits"] for r in valid)
    assert st["same_records_as_global_indexed_full_winner_count"]==sum(r["same_records_as_global_indexed_full_winner"] for r in valid)
    for name,pidx,pseq in (("paired_indexed_perfect_sequential_perfect",True,True),
                            ("paired_indexed_perfect_sequential_not_perfect",True,False),
                            ("paired_indexed_not_perfect_sequential_perfect",False,True),
                            ("paired_neither_perfect",False,False)):
        assert st[name]==sum(r["indexed"]["budget"]["perfect"]==pidx and l["perfect"]==pseq
                             for r,l in zip(rows,logs))
    for name in COMPONENT_NAMES:
        s=batch["component_summary"][name]
        r=[x["fixed_components"][name] for x in rows]
        m=[x for x in r if x["status"]=="matched"]
        d=Counter()
        for x in r:d.update(x["denominators"])
        assert s["denominators"]==dict(d)
        assert s["matched_streams"]==len(m)
        assert s["unrepresentable_streams"]==[x["stream"] for x,y in zip(rows,r) if y["status"]!="matched"]
        assert s["context_on_same_as_global_indexed_full_winner_count"]==sum(x["context_on_same_as_global_indexed_full_winner"] for x in r)
        assert s["component_assertions_passed"]==32*len(m)
        assert s["comparison_build_commit"]==IMPROVED and s["boundary_build_origin_commit"]==r[0]["boundary_build_origin_commit"]
        for prefix in ("context_on","context_off"):
            assert s[prefix+"_total_indexed_bits"]==sum(x[prefix]["indexed"]["indexed_bits"] for x in m)
            assert s[prefix+"_total_sequential_bits"]==sum(x[prefix]["sequential"]["physical_bits"] for x in m)
        dt=_dist(x["matched_indexed_gain_bits"] for x in m)
        ds=_dist(x["matched_sequential_gain_bits"] for x in m)
        assert s["indexed_gain_bits_per_stream"]==dt and s["sequential_gain_bits_per_stream"]==ds
        assert s["ideal_interior_gain_bits_per_stream"]==_dist(x["matched_ideal_interior_gain_bits"] for x in m)
        g=dt.get("total",0);sg=ds.get("total",0)
        assert g==s["context_off_total_indexed_bits"]-s["context_on_total_indexed_bits"]
        assert sg==s["context_off_total_sequential_bits"]-s["context_on_total_sequential_bits"]
        assert s["indexed_gain_bits_per_matched_jagged_record"]==(g/d["jagged_records_matched"] if m else None)
        assert s["indexed_gain_bits_per_visited_interior_symbol"]==(g/d["interior_symbols_visited_in_each_arm"] if m else None)
        assert s["indexed_gain_fraction_of_control"]==(g/s["context_off_total_indexed_bits"] if m else None)
        assert s["sequential_gain_fraction_of_control"]==(sg/s["context_off_total_sequential_bits"] if m else None)
        assert s["indexed_gain_fraction_of_control_interior_attribution"]==(g/d["context_off_interior_attributed_bits"] if d.get("context_off_interior_attributed_bits") else None)
        assert s["shuffle_null"]=="not measured"
    return _verdict(perfect)


def _row_job(job):
    return verify_row(*job)


def verify_batch(batch,start,protocol_commit,workers):
    rows=batch["streams"]
    assert batch["n"]==len(rows)==200
    assert batch["indices_inclusive"]==[start,start+199]
    jobs=[(row,i,protocol_commit) for row,i in zip(rows,range(start,start+200))]
    if workers==1:
        for job in jobs:
            print("verified fresh stream",_row_job(job),flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i in pool.map(_row_job,jobs):
                print("verified fresh stream",i,flush=True)
    sources=[r["source_sha256"] for r in rows]
    assert len(set(sources))==200 and digest(sources)==batch["source_digest_list_sha256"]
    return set(sources),_verify_aggregates(batch)


def verify_receipt(receipt,gate_path,workers):
    assert receipt["schema_version"]==1
    assert receipt["protocol"]==json.loads(PROTOCOL_PATH.read_text())
    protocol=receipt["protocol"]
    seeds=protocol["seed_schedule"]
    assert seeds["gate_indices_inclusive"]==[0,99]
    assert seeds["primary_indices_inclusive"]==[100,299]
    assert seeds["replication_indices_inclusive"]==[300,499]
    assert protocol["improved_build"]==IMPROVED and protocol["original_build"]==ORIGINAL
    gate_bytes=gate_path.read_bytes()
    assert sha256(gate_bytes).hexdigest()==receipt["gate_receipt_sha256"]
    assert json.loads(gate_bytes)==receipt["gate"]
    gate_sources=verify_gate(receipt["gate"])
    print("verified gate: 100 sources, 200 indexed envelopes, 88/100, 159.75",flush=True)
    verify_negative(receipt["negative_fixture"])
    print("verified negative fixture: identical decoded grids, changed target component",flush=True)
    primary_sources,v=verify_batch(receipt["primary"],100,receipt["protocol_commit"],workers)
    assert not (gate_sources&primary_sources)
    assert receipt["replication_required"]==(v=="replicate")
    if receipt["replication_required"]:
        assert receipt["replication"] is not None
        replication_sources,rv=verify_batch(receipt["replication"],300,receipt["protocol_commit"],workers)
        assert not ((gate_sources|primary_sources)&replication_sources)
    else:
        assert receipt["replication"] is None
        rv=None
    assert receipt["shuffle_null"]=="not run; no null-adjusted excess"
    for f,h in receipt["measurement_sources_sha256"].items():
        assert sha256((Path(__file__).parent/f).read_bytes()).hexdigest()==h
    return {"verified":True,"gate_sources":100,"primary_sources":200,
            "replication_sources":200 if rv is not None else 0,"primary_verdict":v,
            "replication_verdict":rv,
            "scope":"independent sealed-byte/scale/history/component and aggregate readback; allocator optimality not re-solved"}


def main(argv=None):
    if not __debug__:
        raise RuntimeError("verification requires Python assertions (do not use -O)")
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--receipt",type=Path)
    mode.add_argument("--checkpoints",type=Path)
    p.add_argument("--indices",nargs="+",type=int)
    p.add_argument("--gate",type=Path,default=GATE_PATH)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--summary-out",type=Path)
    args=p.parse_args(argv)
    assert args.workers>0
    if args.checkpoints is not None:
        assert args.indices
        for i in args.indices:
            row=json.loads((args.checkpoints/f"stream_{i:03d}.json").read_text())
            verify_row(row,i,row["protocol_commit"])
            print("verified checkpoint",i,flush=True)
        result={"verified":True,"checkpoint_indices":args.indices,
                "scope":"selected checkpoints; no aggregate claims"}
    else:
        assert not args.indices
        result=verify_receipt(json.loads(args.receipt.read_text()),args.gate,args.workers)
    print(json.dumps(result,indent=2),flush=True)
    if args.summary_out:
        args.summary_out.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    main()
