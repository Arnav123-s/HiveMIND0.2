"""Round 11: new per-slot boundary-chain and persistent-KT24 candidates.

Run two fresh processes with --measurement to obtain directly comparable
JSON files.  The pinned S1 fixture, old record menu, frozen fits, nominal
score and indexed-budget contract remain unchanged.
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

from . import round9, round10, round10_codec, round10_allocate
from . import round11_codec as codec, round11_allocate as allocator, round11_stream as wire
from .round6_part_b import Option
from .round7_codec import transform

BASE = "bf21dc9565f2b7f59c7178a821cff3ea8a7c6c36"
BRANCH = "codex/fractal-round11-boundary-counting"
FIXTURE_SHA256 = "b3723d759bb05a7ea85da38bb2705b2dd3a0f096a2e0b3a92441ae6e8f340b93"
BUDGET = 2560
REPORT_DIR = Path(__file__).resolve().parents[1] / "reports"
FULL = 160
# Round 10 already proved a valid 156-score plan; no lower score can win.
MIN_SCORE = 156
SCALES = tuple(range(5))


def _boundary_stats(stream):
    """Actual line-difference statistics, origin separate for comparability."""
    result = {}
    for family in ("jagged", "parity"):
        rows = [(i, transform(grid)[0]) for i, (label, grid) in enumerate(stream) if label == family]
        transitions = [[0] * 4 for _ in range(2)]
        actual_transitions = [[0] * 4 for _ in range(2)]
        for _, boundary in rows:
            for k, line in enumerate((boundary[1:16], boundary[16:31])):
                for a, b in zip(line, line[1:]):
                    transitions[k][2*a+b] += 1
            for k, line in enumerate((boundary[:16], boundary[16:31])):
                for a, b in zip(line, line[1:]):
                    actual_transitions[k][2*a+b] += 1
        result[family] = {
            "patterns": len(rows), "boundary_symbols": 31*len(rows),
            "ones": sum(sum(b) for _, b in rows),
            "origin_ones": sum(b[0] for _, b in rows),
            "zero_boundary_slots": [i for i, b in rows if not any(b)],
            "top_transitions_00_01_10_11": transitions[0],
            "left_transitions_00_01_10_11": transitions[1],
            "pooled_transitions_00_01_10_11": [a+b for a,b in zip(*transitions)],
            "per_slot_ones": [[i,sum(b)] for i,b in rows],
            "actual_chain_top_including_origin_transitions": actual_transitions[0],
            "actual_chain_left_transitions": actual_transitions[1],
            "actual_chain_pooled_transitions": [a+b for a,b in zip(*actual_transitions)],
            "standalone_chain_cell_bits_by_slot": [[i,len(codec.boundary_cell(b))] for i,b in rows],
        }
    return result


def _coded_option(grid, mode, table=None, *, force_single=False):
    bits = codec.encode(grid, mode, table=table, force_single=force_single)
    if codec.decode(bits, table=table, force_single=force_single) != grid:
        raise AssertionError("invalid coded boundary candidate")
    return Option(mode, bits, SCALES)


def menus(stream, *, force_single=False):
    """Recompute the round-10 menus and fits, optionally pooled to state 0.

    Populations, quantization, table widths, tags and boundary coding are
    unchanged. The original round-10 artifact audits candidate prices.
    """
    labels, grids = zip(*stream)
    legacy = tuple(round9.candidate_options(grid) for grid in grids)
    baseline = round9.allocate(legacy, labels, BUDGET)
    pops = {"all": tuple(range(len(stream))),
            "round9_survivors": tuple(i for i, o in enumerate(baseline) if o.score == 5),
            "nonzero_D_population": tuple(i for i, g in enumerate(grids) if transform(g)[1])}
    fits = round10.fit_tables(grids, pops, force_single=force_single)
    reference = "S1_single_state_control" if force_single else "S1"
    old = json.loads((REPORT_DIR / "fractal_round10.json").read_text())["measurement"]["streams"][reference]
    if round10.canonical(fits) != round10.canonical(old["table_candidates"]):
        raise AssertionError("round-10 fitted tables/populations changed")
    kt = tuple(round10.contextual_option(g, "KT3", force_single=force_single) for g in grids)
    coded_kt = {i: _coded_option(g, "CodedKT3", force_single=force_single)
                for i,g in enumerate(grids) if labels[i] == "jagged"}
    per_mode = {}
    coded_mode = {}
    for mode, variants in fits.items():
        for variant in variants:
            table = variant["table"]
            key = mode, variant["population"]
            per_mode[key] = tuple(round10.contextual_option(g,mode,table,force_single=force_single) for g in grids)
            coded_mode[key] = {i: _coded_option(g, "Coded"+mode, table, force_single=force_single)
                               for i,g in enumerate(grids) if labels[i] == "jagged"}
    for v3, v24 in product(fits["Frozen3"], fits["Frozen24"]):
        variants = {"Frozen3": v3, "Frozen24": v24}
        keys = [(mode,v["population"]) for mode,v in variants.items()]
        tables = {mode: v["table"] for mode,v in variants.items()}
        scenario = "/".join(f"{mode}:{pop}" for mode,pop in keys)
        rows = tuple(tuple(row)+(kt[i],)+tuple(per_mode[k][i] for k in keys)
                     for i,row in enumerate(legacy))
        for i,row in enumerate(rows):
            for o in row:
                expected = old["candidate_record_bits"][i][o.name]
                if o.name in variants:
                    expected = expected[variants[o.name]["population"]]
                if o.bits != expected:
                    raise AssertionError(f"round-10 candidate price changed at slot {i}, {o.name}")
        augmented = tuple(row + tuple(o for o in (
            coded_kt.get(i), *(coded_mode[k].get(i) for k in keys))
            if o is not None and len(o.record) <= wire.MAX_RECORD_BITS)
            for i,row in enumerate(rows))
        yield scenario, tables, rows, augmented


def _verify(solution, tables, stream, scenario, *, force_single=False):
    allocation = solution["allocation"]
    data = wire.encode_stream(allocation, tables)
    decoded = wire.decode_stream(data, count=len(stream), force_single=force_single)
    acc = decoded.accounting
    measured = wire.evaluate(decoded, stream)
    assert measured["exact_pattern_scales"] == solution["score"]
    assert acc["indexed_bits"] == solution["used"]
    assert acc["table_bits"] == solution["table_bits"]
    assert acc["record_bits"] == sum(o.bits for o in allocation)
    assert wire.encode_stream([r.record for r in decoded.records], decoded.tables) == data
    weights = codec.fresh_weights()
    boundary_weights = codec.fresh_boundary_weights()
    by_family = {}
    fields = []
    for i, ((family,_), rec, option) in enumerate(zip(stream,decoded.records,allocation)):
        assert rec.record == option.record
        if rec.mode == codec.PERSISTENT_MODE:
            ledger = codec.ledger_persistent(rec.record, rec.grid, weights, boundary_weights,
                                             force_single=force_single)
            ledger = {k:v for k,v in ledger.items() if k != "total_bits"}
            boundary_mode = "persistent"
            assert codec.encode_persistent(rec.grid, weights, boundary_weights,
                                           force_single=force_single) == rec.record
        elif rec.record.startswith("00001"):
            kw = {"table":decoded.tables.get(wire.table_mode(rec.mode))}
            if rec.mode == "StreamKT24":
                kw["weights"] = weights
            ledger = codec.ledger(rec.record,rec.grid,force_single=force_single,**kw)
            ledger = {k:v for k,v in ledger.items() if k != "total_bits"}
            boundary_mode = codec.boundary_mode(rec.record)
            if rec.mode == "StreamKT24":
                # Ledger uses a copy; replay the actual selected cell to advance
                # the pricing state and verify the byte-derived grid again.
                check = codec.encode(rec.grid,rec.mode,weights=weights,boundary_mode=boundary_mode,
                                     force_single=force_single)
                assert check == rec.record
                codec.advance_boundary(boundary_weights, transform(rec.grid)[0])
        else:
            ledger = round10.record_ledger(option,rec.grid)
            boundary_mode = "raw" if ledger.get("boundary_bits",0) else "zero_or_other"
        assert sum(ledger.values()) == rec.bits
        by_family.setdefault(family,Counter()).update(ledger)
        fields.append({"slot": i, "family": family, "mode": rec.mode,
                       "boundary_mode": boundary_mode, "record_bits": rec.bits,
                       "score": rec.score, "fields": ledger})
    assert [[(w-1)//2 for w in p] for p in weights] == acc["counting"]["counts_zero_one"]
    if "boundary_counts_zero_one" in acc["counting"]:
        assert [(w-1)//2 for w in boundary_weights] == acc["counting"]["boundary_counts_zero_one"]
    assert sum(sum(c.values()) for c in by_family.values()) == acc["record_bits"]
    measured.update(scenario=scenario, tables=decoded.tables, accounting=acc, record_fields=fields,
                    fields_by_family={f:dict(c) for f,c in by_family.items()},
                    reconstruction_errors=0,
                    exact_grids=sum(r.grid is not None for r in decoded.records),
                    mode_counts=dict(Counter(r.mode for r in decoded.records)))
    return measured


def _saving_split(old,new):
    """Disjoint bit accounting: positive = saving from round 10.

    Joint-cell boundary attribution is the exact intermediate shortest cell
    width; the rest is charged to interior.  It is a partition of the
    physical record cell, not a second transmitted arithmetic cell.
    """
    def buckets(m):
        fields = m["fields_by_family"]
        j,p = fields["jagged"],fields["parity"]
        header = sum(v for f in (j,p) for k,v in f.items()
                     if k in ("mode_tag_bits","base_prefix_bits","boundary_flag_bits"))
        # Treat all residual (non-boundary, non-header) record bits as
        # interior representation, including any legacy Rice/etc. fields.
        return {"jagged_boundary":j.get("boundary_bits",0),
                "parity_boundary":p.get("boundary_bits",0),
                "flags_and_tags":header,
                "interior_plus_table":m["accounting"]["indexed_bits"]-j.get("boundary_bits",0)-p.get("boundary_bits",0)-header}
    before,after=buckets(old),buckets(new)
    split={k:before[k]-after[k] for k in before}
    assert sum(split.values()) == old["accounting"]["indexed_bits"]-new["accounting"]["indexed_bits"]
    return {"round10":before,"round11":after,"saving":split,
            "table_bits_saved":old["accounting"]["table_bits"]-new["accounting"]["table_bits"],
            "interior_record_bits_saved":split["interior_plus_table"]-(old["accounting"]["table_bits"]-new["accounting"]["table_bits"]),
            "net_saving":sum(split.values())}


def measure(*, persistent_boundary=False):
    stream=round9.streams()["S1"]
    assert round10.digest(stream)==FIXTURE_SHA256
    labels=tuple(f for f,_ in stream)
    assert Counter(labels)=={"jagged":16,"parity":16}
    counting=allocator.counting_candidates(stream, persistent_boundary=persistent_boundary)
    arms={"baseline":[],"boundary_only":[],"combined":[]}
    summary=[]
    for scenario,tables,old,new in menus(stream):
        # Round 10's optimizer is untouched; full-retention solve is separate
        # from budget solve and uses the original candidate rows.
        base_budget=round10_allocate.solve(old,labels,tables,BUDGET)
        base_full=round10_allocate.solve(old, labels,tables, 32*258+135)
        assert base_full["score"]==FULL
        bnd=allocator.solve(new,labels,tables,BUDGET,min_score=MIN_SCORE)
        comb=allocator.solve(new,labels,tables,BUDGET,counting=counting,min_score=MIN_SCORE)
        row={"scenario":scenario}
        for arm,full,budget in (("baseline",base_full,base_budget),
                                ("boundary_only",bnd["full"],bnd),
                                ("combined",comb["full"],comb)):
            arms[arm].append((scenario,tables,full,budget))
            row[arm]={"full_bits":full["used"],"budget_score":budget["score"],"budget_bits":budget["used"],
                      "frontier_156_to_160":{s:budget["frontier"][s] for s in range(MIN_SCORE,FULL+1)}}
        summary.append(row)
    results={}
    for name,arr in arms.items():
        # Deterministic ties; score/noisy/charge follows the old policy.
        f=min(arr,key=lambda r:(r[2]["used"],tuple(o.record for o in r[2]["allocation"]),r[0]))
        b=min((r for r in arr if r[3]["allocation"] is not None),
              key=lambda r:(-r[3]["score"],-r[3]["noisy_full"],r[3]["used"],
                             tuple(o.record for o in r[3]["allocation"]),r[0]))
        results[name]={"full":_verify(f[2],f[1],stream,f[0]),
                       "budget":_verify(b[3],b[1],stream,b[0])}
    old,new=results["baseline"]["full"],results["combined"]["full"]
    assert old["accounting"]["indexed_bits"]==2698
    assert old["accounting"]["sha256"]=="81da1858b76c3f72c8bc64f275299de04e73671ec2cd96b230ecf8b8dfe90cad"
    assert results["baseline"]["budget"]["exact_pattern_scales"]==156
    assert all(r["mode"]=="plaquette" and r["record_bits"]==35
               for r in new["record_fields"] if r["family"]=="parity")
    assert new["exact_grids"]==32 and new["exact_pattern_scales"]==FULL
    saving=_saving_split(old,new)
    total=new["accounting"]["indexed_bits"]
    score=results["combined"]["budget"]["exact_pattern_scales"]
    verdict="pass" if saving["net_saving"]>=138 and score==160 else "partial" if saving["net_saving"]>=70 else "kill"
    return {"base_commit":BASE,"branch":"codex/fractal-round11-boundary-recheck" if persistent_boundary else BRANCH,"fixture_sha256":FIXTURE_SHA256,
            "budget_bits":BUDGET,"results":results,"scenario_summary":summary,
            "boundary_statistics":_boundary_stats(stream),"saving_split":saving,
            "full_retention_bits":total,"score_at_budget":score,"verdict":verdict,
            "bits_above_2450":total-2450,"bits_above_budget":total-BUDGET}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measurement",type=Path,required=True)
    args=p.parse_args()
    data=measure()
    args.measurement.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(f"{args.measurement}: {data['verdict']}, {data['full_retention_bits']} indexed bits, "
          f"{data['score_at_budget']}/160 at {BUDGET}, SHA256 {round10.digest(data)}")


if __name__=="__main__":
    main()
