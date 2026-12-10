"""Boundary-matched interior-context experiment on the two sealed S1 winners.

Fixed-record comparisons isolate the interior model: identical decoded
boundary components, selectors, history, geometry and symbols; the *joint*
arithmetic cell may change. Reoptimized menus are separately reported and
must not be described as boundary-matched selected wires. B2 is the explicit
sequential single-context control (same 1-byte version field as B1). No cap
is applied to any full-retention comparison; indexed-budget frontiers are
separate, and the sequential alphabet has no fallback.
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path

from . import round9, round10, round11, round11_allocate as allocator
from . import round11_codec as codec, round11_stream as wire, round11_sequential as sequential
from . import round11_matched_decoder as component
from .round7_codec import transform

BASE = "52172e48245274104d6986604115b4289bfd4d93"
OLD_BASE = "2027e3d38a1ec8bd418ab8f772c6a2eb6e56c091"
HISTORICAL_CONTROL = "896baa91669427380403aea2296d9835e5c03f4c"
BRANCH = "codex/fractal-round11-boundary-matched-ablation"
REPORT_DIR = round11.REPORT_DIR
BUDGET = 2560
FULL = 160
OLD_SHA = "a0e97efee0ef83cb444f896c50a5b5f7d08a144300cf6509dd9c02da426d6abf"
NEW_SHA = "a9bd999134d381f399e0f54877bd4e69b402febf543fff7aadaa57fef34d9939"


def _grid(row):
    return tuple(tuple(x for x in r) for r in row["grid"])


def load_seals():
    old = json.loads((REPORT_DIR / "fractal_round11.json").read_text())
    new = json.loads((REPORT_DIR / "fractal_round11_boundary_recheck.json").read_text())
    old_data = bytes.fromhex(old["results"]["combined"]["full"]["accounting"]["hex"])
    new_data = bytes.fromhex(new["sequential"]["hex"])
    a = component.decode_indexed(old_data)
    b = component.decode_sequential(new_data)
    assert (a["sha256"], b["sha256"]) == (OLD_SHA, NEW_SHA)
    assert (a["indexed_bits"], b["indexed_bits"]) == (2528, 2460)
    assert len(a["records"]) == len(b["records"]) == 32
    assert [_grid(r) for r in a["records"]] == [_grid(r) for r in b["records"]]
    stream = tuple(("parity" if r["mode"] == "flat" else "jagged", _grid(r)) for r in a["records"])
    assert round10.digest(stream) == round11.FIXTURE_SHA256
    # Only after independent decode, use the source fixture as an evaluation check.
    assert round10.canonical(stream) == round10.canonical(round9.streams()["S1"])
    return stream, a, b, old_data, new_data


def encode_fixed(decoded, force_single):
    """Freeze selected modes and histories; never invoke the allocator here."""
    weights, bw = codec.fresh_weights(), codec.fresh_boundary_weights()
    records = []
    for row in decoded["records"]:
        grid = _grid(row)
        mode = row["mode"]
        if mode == "flat":
            rec = row["record_bitstring"]
        elif mode == "persistent":
            rec = codec.encode_persistent(grid, weights, bw, force_single=force_single)
        else:
            boundary_mode = {"chain": "coded", "raw": "raw", "zero": "zero"}[mode]
            rec = codec.encode(grid, "StreamKT24", weights=weights,
                               boundary_mode=boundary_mode, force_single=force_single)
            codec.advance_boundary(bw, transform(grid)[0])
        records.append(rec)
    return records


def _verify_fixed_seals(records, stream, force_single, *, expected_indexed=None, expected_sequential=None):
    indexed_data = wire.encode_stream(records)
    seq_data = sequential.encode_stream(records, force_single=force_single)
    if expected_indexed is not None:
        assert indexed_data == expected_indexed
    if expected_sequential is not None:
        assert seq_data == expected_sequential
    independent_i = component.decode_indexed(indexed_data, force_single=force_single)
    independent_s = component.decode_sequential(seq_data)
    grids = [g for _, g in stream]
    assert [_grid(r) for r in independent_i["records"]] == grids
    assert [_grid(r) for r in independent_s["records"]] == grids
    for a, b in zip(independent_i["records"], independent_s["records"]):
        assert a["record_bitstring"] == b["record_bitstring"]
        assert a["boundary_component"] == b["boundary_component"]
    native_i = wire.decode_stream(indexed_data, count=len(stream), force_single=force_single)
    native_s = sequential.decode_stream(seq_data)
    assert [r.grid for r in native_i.records] == grids == [r.grid for r in native_s.records]
    assert [r.record for r in native_i.records] == records == [r.record for r in native_s.records]
    assert native_i.accounting["indexed_bits"] == independent_i["indexed_bits"] == sum(map(len, records))
    assert native_s.accounting["physical_bits"] == independent_s["physical_bits"] == len(seq_data)*8
    assert native_i.accounting["counting"]["counts_zero_one"] == independent_i["interior_counts_zero_one"]
    assert native_s.accounting["interior_counts_zero_one"] == independent_s["interior_counts_zero_one"]
    assert native_s.accounting["boundary_counts_zero_one"] == independent_s["boundary_counts_zero_one"]
    # Every row is fully decoded. The decoder's mode and grid imply all five scales.
    evaluation = wire.evaluate(native_i, stream)
    assert evaluation["exact_pattern_scales"] == evaluation["actual_complete_scales"] == FULL
    assert evaluation["partial_credit"] == 1.0
    return {"indexed": {"indexed_bits": independent_i["indexed_bits"],
                        "physical_envelope_bits": independent_i["physical_bits"],
                        "scales": FULL, "exact_grids": len(grids),
                        "at_or_below_2560": independent_i["indexed_bits"] <= BUDGET,
                        "hex": indexed_data.hex(), "sha256": independent_i["sha256"],
                        "framing": independent_i["framing"]},
            "sequential": {"bits": independent_s["physical_bits"],
                           "at_or_below_2560": independent_s["physical_bits"] <= BUDGET,
                           "hex": seq_data.hex(), "sha256": independent_s["sha256"],
                           "version": f"{seq_data[0]:02x}", "framing": independent_s["framing"]},
            "record_bits": independent_i["indexed_bits"],
            "records": independent_i["records"],
            "interior_counts_zero_one": independent_i["interior_counts_zero_one"],
            "boundary_counts_zero_one": independent_i["boundary_counts_zero_one"],
            "zero_reconstruction_errors": True}


def _block_interval(values):
    """Descriptive paired block-resampling interval, not independent-stream CI.

    Freeze chronological blocks of four jagged records. Enumerate all 4^4
    ordered block resamples. The interval is the empirical 2.5/97.5% linear
    quantiles for mean bits per jagged record (and scaled total). Persistent
    counter histories induce dependence and the actual fixture total is exact.
    """
    assert len(values) == 16
    blocks = [sum(values[i:i+4]) for i in range(0, 16, 4)]
    samples = sorted(sum(choice) / 16 for choice in product(blocks, repeat=4))
    def quantile(p):
        q = (len(samples)-1)*p
        a = math.floor(q)
        return samples[a] + (q-a)*(samples[min(a+1, len(samples)-1)]-samples[a])
    lo, hi = quantile(.025), quantile(.975)
    return {"count": 16, "mean_bits": sum(values)/16, "min_bits": min(values), "max_bits": max(values),
            "chronological_block_sums": blocks, "resamples": len(samples),
            "descriptive_95_percent_mean_interval": [lo, hi],
            "descriptive_95_percent_total_interval": [16*lo, 16*hi],
            "method": "exact enumeration of 4^4 four-record chronological paired block resamples; not a population confidence interval"}


def _field_totals(records, labels):
    names = ("mode_tag_bits", "selector_bits", "raw_boundary_bits", "joint_cell_bits",
             "boundary_attributed_bits", "interior_attributed_bits", "boundary_ideal_bits",
             "interior_ideal_bits", "record_ideal_bits", "record_bits")
    def sums(rs):
        return {k: math.fsum(r[k] for r in rs) for k in names}
    return {"all": sums(records),
            **{f: sums([r for r, label in zip(records, labels) if label == f]) for f in ("parity", "jagged")}}


def compare_fixed(stream, sealed, *, expected_indexed=None, expected_sequential=None):
    a = _verify_fixed_seals(encode_fixed(sealed, False), stream, False,
                            expected_indexed=expected_indexed, expected_sequential=expected_sequential)
    b = _verify_fixed_seals(encode_fixed(sealed, True), stream, True)
    assert a["boundary_counts_zero_one"] == b["boundary_counts_zero_one"]
    labels = tuple(f for f, _ in stream)
    assert sum(sum(p) for p in a["interior_counts_zero_one"]) == sum(sum(p) for p in b["interior_counts_zero_one"]) == 3600
    assert all(p == [0,0] for p in b["interior_counts_zero_one"][1:])
    rows = []
    for ra, rb, label in zip(a["records"], b["records"], labels):
        assert ra["boundary_component"] == rb["boundary_component"], f'boundary component mismatch at slot {ra["slot"]}'
        assert ra["boundary_attributed_bits"] == rb["boundary_attributed_bits"]
        assert ra["mode_tag_bits"] == rb["mode_tag_bits"] and ra["selector_bits"] == rb["selector_bits"]
        assert ra["boundary_ideal_bits"] == rb["boundary_ideal_bits"]
        gain = rb["record_bits"] - ra["record_bits"]
        assert gain == rb["interior_attributed_bits"] - ra["interior_attributed_bits"]
        rows.append({"slot": ra["slot"], "family": label, "mode": ra["mode"],
                     "context_bits": ra["record_bits"], "single_bits": rb["record_bits"],
                     "gain_bits": gain,
                     "ideal_gain_bits": rb["interior_ideal_bits"]-ra["interior_ideal_bits"],
                     "boundary_attributed_bits": ra["boundary_attributed_bits"],
                     "boundary_component_identical": True,
                     "boundary_component": ra["boundary_component"]})
    interval = _block_interval([r["gain_bits"] for r in rows if r["family"] == "jagged"])
    for arm in (a,b):
        arm["charge"] = _field_totals(arm.pop("records"), labels)
    gain = b["record_bits"]-a["record_bits"]
    assert sum(r["gain_bits"] for r in rows)==gain
    return {"context_on": a, "context_off": b, "matched_indexed_gain_bits": gain,
            "matched_sequential_gain_bits": b["sequential"]["bits"]-a["sequential"]["bits"],
            "matched_ideal_interior_gain_bits": math.fsum(r["ideal_gain_bits"] for r in rows),
            "boundary_component_assertions_passed": len(rows),
            "boundary_identity_scope": "identical decoded symbols, selector, raw bits or canonical standalone boundary cell and exact interval/KT state; no separately serialized boundary cell inside a joint cell",
            "rows": rows, "per_record_interval": interval}


def _static_cutoff(scenarios, labels):
    bases = [allocator.solve(new, labels, tables, BUDGET, min_score=0)
             for _, tables, _, new in scenarios]
    return max(s["score"] for s in bases if s["score"] is not None)


def optimize_indexed(stream, scenarios, counting, force_single, cutoff):
    """Exact original menu optimizer, full retention uncapped, budget separate."""
    labels = tuple(f for f, _ in stream)
    plans=[]; summary=[]
    for name, tables, _, menu in scenarios:
        s = allocator.solve(menu, labels, tables, BUDGET, counting=counting, min_score=cutoff)
        plans.append((name, tables, s))
        summary.append({"scenario": name, "frontier": s["frontier"], "full_bits": s["full"]["used"],
                        "budget_bits": s["used"], "budget_scales": s["score"]})
    f = min(plans, key=lambda r:(r[2]["full"]["used"], tuple(o.record for o in r[2]["full"]["allocation"]), r[0]))
    b = min((r for r in plans if r[2]["allocation"] is not None), key=lambda r:(-r[2]["score"], -r[2]["noisy_full"], r[2]["used"], tuple(o.record for o in r[2]["allocation"]), r[0]))
    fv = round11._verify(f[2]["full"], f[1], stream, f[0], force_single=force_single)
    bv = round11._verify(b[2], b[1], stream, b[0], force_single=force_single)
    assert fv["exact_pattern_scales"]==FULL and fv["exact_grids"]==32
    assert fv["reconstruction_errors"]==bv["reconstruction_errors"]==0
    assert bv["accounting"]["indexed_bits"]<=BUDGET
    return {"full":fv, "budget":bv, "cutoff":cutoff, "scenarios":summary}


def optimize_sequential(stream, counting, force_single):
    """Exact B1/B2 restricted full-retention alphabet on S1.

    All jagged patterns have nonzero D (flat impossible); all parity have zero
    D and are not counting-eligible in the original menu. Thus the selected
    counting history is forced, and the cheapest counting escape in each row
    is globally optimal in this alphabet. The original indexed frame bound
    remains the sequential alphabet's per-record length limit. No fallback.
    """
    mask=0;records=[]
    for i, (family, grid) in enumerate(stream):
        if family == "parity":
            assert not transform(grid)[1]
            from . import round9_codec
            records.append(round9_codec.encode_plaquette(grid))
        else:
            assert family=="jagged" and transform(grid)[1]
            assert mask in counting[i], "No legal complete sequential record in required slot"
            records.append(counting[i][mask].record)
            mask=(mask<<1)|1
    data=sequential.encode_stream(records, force_single=force_single)
    independent=component.decode_sequential(data)
    assert [_grid(r) for r in independent["records"]] == [g for _,g in stream]
    assert independent["physical_bits"]==len(data)*8
    return {"bits":len(data)*8, "record_bits":sum(map(len,records)),
            "at_or_below_2560":len(data)*8<=BUDGET, "sha256":independent["sha256"],"hex":data.hex(),
            "modes":dict(Counter(r["mode"] for r in independent["records"])),
            "zero_reconstruction_errors":True, "record_lengths":[len(r) for r in records]}


def allocator_effect(stream, *, include_old=True):
    """Separate menu consequences; no claim of matched selected boundary cells."""
    labels=tuple(f for f,_ in stream)
    configs={}
    for force,name in ((False,"context_on"),(True,"context_off")):
        scenarios=tuple(round11.menus(stream,force_single=force))
        cutoff=_static_cutoff(scenarios,labels)
        for persistent,boundary in ((False,"original"),(True,"improved")):
            if not include_old and not persistent:continue
            print(f"pricing {boundary} / {name}; exact static score floor {cutoff}",flush=True)
            counting=allocator.counting_candidates(stream,persistent_boundary=persistent,force_single=force)
            i=optimize_indexed(stream,scenarios,counting,force,cutoff)
            s=optimize_sequential(stream,counting,force)
            configs.setdefault(boundary,{})[name]={"indexed":i,"sequential":s}
            print(f"{boundary} / {name}: full indexed {i['full']['accounting']['indexed_bits']}, "
                  f"budget {i['budget']['accounting']['indexed_bits']}/{i['budget']['exact_pattern_scales']}, sequential {s['bits']}",flush=True)
    for boundary,c in configs.items():
        a,b=c["context_on"]["indexed"],c["context_off"]["indexed"]
        c["full_indexed_gain_bits"]=b["full"]["accounting"]["indexed_bits"]-a["full"]["accounting"]["indexed_bits"]
        c["sequential_gain_bits"]=c["context_off"]["sequential"]["bits"]-c["context_on"]["sequential"]["bits"]
        rows=[]
        for ra,rb in zip(a["full"]["record_fields"], b["full"]["record_fields"]):
            assert ra["slot"]==rb["slot"] and ra["family"]==rb["family"]
            rows.append({"slot":ra["slot"], "family":ra["family"],
                         "context_mode":ra["mode"],"single_mode":rb["mode"],
                         "context_bits":ra["record_bits"],"single_bits":rb["record_bits"],
                         "gain_bits":rb["record_bits"]-ra["record_bits"],
                         "context_boundary_attributed_bits":ra["fields"].get("boundary_bits",0),
                         "single_boundary_attributed_bits":rb["fields"].get("boundary_bits",0)})
        assert sum(r["gain_bits"] for r in rows)+b["full"]["accounting"]["table_bits"]-a["full"]["accounting"]["table_bits"]==c["full_indexed_gain_bits"]
        c["full_record_gains"]=rows
        c["per_record_interval"]=_block_interval([r["gain_bits"] for r in rows if r["family"]=="jagged"])
        c["boundary_identity_scope"]="menu reoptimized, selected boundary representation/history not asserted identical; this is an allocator consequence, not the isolated interior effect"
    return configs


def measure(*, fixed_only=False):
    stream,old,new,obytes,nbytes=load_seals()
    r1=compare_fixed(stream,old,expected_indexed=obytes)
    r2=compare_fixed(stream,new,expected_sequential=nbytes)
    assert r1["context_on"]["charge"]["jagged"]["boundary_attributed_bits"]==309
    assert r2["context_on"]["charge"]["jagged"]["boundary_attributed_bits"]==240
    result={"base_commit":BASE,"old_base_commit":OLD_BASE,"historical_control_commit":HISTORICAL_CONTROL,
            "branch":BRANCH,"fixture_sha256":round11.FIXTURE_SHA256,"budget_bits":BUDGET,
            "reading_1_original_boundary_matched":r1,
            "reading_2_improved_boundary_matched":r2}
    if not fixed_only:
        effects=allocator_effect(stream)
        assert effects["original"]["context_on"]["indexed"]["full"]["accounting"]["sha256"]==OLD_SHA
        assert effects["improved"]["context_on"]["sequential"]["sha256"]==NEW_SHA
        assert effects["original"]["context_off"]["indexed"]["full"]["accounting"]["indexed_bits"]==3307
        result["allocator_consequences_not_selected_boundary_matched"]=effects
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measurement",type=Path,required=True)
    p.add_argument("--fixed-only",action="store_true",help="smoke only; no allocator-level measurement")
    args=p.parse_args()
    result=measure(fixed_only=args.fixed_only)
    args.measurement.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    for key in ("reading_1_original_boundary_matched","reading_2_improved_boundary_matched"):
        r=result[key];print(f"{key}: {r['context_on']['record_bits']} -> {r['context_off']['record_bits']} indexed; gain {r['matched_indexed_gain_bits']}; boundary assertions {r['boundary_component_assertions_passed']}")
    print("measurement SHA256",round10.digest(result))


if __name__=='__main__':
    main()
