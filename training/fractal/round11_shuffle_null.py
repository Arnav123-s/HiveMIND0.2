"""Pre-registered boundary-locked persistent-KT wire shuffle null.

No fitted prior or allocator reselection. Each independently shuffled grid
is a legitimate invertible source grid; labels are recomputed causally.
All primary indexed wires are decoded by the independent component reader.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import time

from . import round11_matched_ablation as matched
from . import round11_matched_decoder as decoder
from . import round11_stream as wire
from . import round11_sequential as sequential
from .round7_codec import transform, reconstruct

ROOT = Path(__file__).resolve().parents[1] / "reports"
PRESET = ROOT / "fractal_round11_shuffle_preset.json"
N = 999
KEY = "round11-wire-shuffle-null/2026-12-11/v1"
BASE = "836a4b4d8482f58772b9dea3342c17c89b1f1df4"
_DATA = None


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def load_preset():
    p = json.loads(PRESET.read_text())
    require(p["n_draws"] == N and p["seed_key"] == KEY and p["base_commit"] == BASE,
            "preset mismatch")
    return p


def shuffle_stream(stream, trial):
    """Uniform pseudorandom k-subset of D sites per pattern, independently.

    Rank sites by SHA256(key/trial/slot/site); tie break site. Equivalent
    to permuting the binary 225-site D vector conditional on its weight.
    Hash-rank specification avoids Python RNG-version dependence.
    """
    require(type(trial) is int and 1 <= trial <= N, "invalid draw")
    out = []
    for slot, (family, g) in enumerate(stream):
        b, d = transform(g)
        n = (len(g)-1)**2
        if family == "parity":
            require(not d, "parity pattern has a defect")
            new = g
        else:
            sites = sorted(range(n), key=lambda z: (sha256(f"{KEY}/{trial}/{slot}/{z}".encode("ascii")).digest(), z))
            moved = tuple(sorted(sites[:len(d)]))
            new = reconstruct(b, moved, len(g))
            b2, d2 = transform(new)
            require(b == b2 and len(d) == len(d2), "null changed boundary or defect weight")
        out.append((family, new))
    return tuple(out)


def seq_frame(records, pooled):
    # Exactly B1/B2 grammar: indexed canonical record strings unchanged,
    # the one-bit terminator and byte padding. Indexed cold decoder has
    # already verified each record's canonical containment/length.
    payload = "".join(records) + sequential.TERMINATOR
    payload += "0" * (-len(payload) % 8)
    return (sequential.SINGLE_HEADER if pooled else sequential.HEADER) + int(payload,2).to_bytes(len(payload)//8,"big")


def arm(stream, reference, pooled, *, check_seq=False):
    modes = reference["records"]
    selected = {"records": [dict(r, grid=g) for r,(_,g) in zip(modes,stream)]}
    records = matched.encode_fixed(selected, pooled)
    data = wire.encode_stream(records)
    d = decoder.decode_indexed(data, force_single=pooled)
    require(len(d["records"]) == 32, "missing records")
    for i, (actual, ref, (_, grid)) in enumerate(zip(d["records"],modes,stream)):
        require(matched._grid(actual) == grid, f"wire reconstruct mismatch slot {i}")
        require(actual["boundary_component"] == ref["boundary_component"],
                f"locked boundary component mismatch slot {i}")
        require(actual["mode"] == ref["mode"], f"mode changed slot {i}")
        require(actual["D_ones"] == ref["D_ones"], f"defect weight changed slot {i}")
        if ref["mode"] == "flat":
            require(actual["record_bitstring"] == ref["record_bitstring"], "parity changed")
    require(d["boundary_counts_zero_one"] == reference["boundary_counts_zero_one"], "boundary counter changed")
    require(sum(map(sum,d["interior_counts_zero_one"])) == 3600, "interior count population changed")
    if pooled:
        require(all(pair == [0,0] for pair in d["interior_counts_zero_one"][1:]), "pooled used >1 context")
    s = seq_frame(records,pooled)
    if check_seq:
        require(s == sequential.encode_stream(records, force_single=pooled), "native sequential framing mismatch")
        sd = decoder.decode_sequential(s)
        require(sd["records"] and [matched._grid(r) for r in sd["records"]] == [g for _,g in stream], "sequential decode mismatch")
        require([r["record_bitstring"] for r in sd["records"]] == records, "sequential record identity")
    return dict(indexed_bits=d["indexed_bits"], indexed_envelope_bits=d["physical_bits"],
                sequential_bits=len(s)*8, indexed_hex=data.hex(), indexed_sha256=d["sha256"],
                sequential_sha256=sha256(s).hexdigest(), sequential_cold_decode_checked=check_seq,
                interior_ideal_bits=d["totals"]["interior_ideal_bits"],
                boundary_attributed_bits=d["totals"]["boundary_attributed_bits"],
                interior_attributed_bits=d["totals"]["interior_attributed_bits"],
                interior_counts=d["interior_counts_zero_one"], boundary_counts=d["boundary_counts_zero_one"],
                record_lengths=list(map(len, records)), boundary_assertions=32,
                exact_grids=32, exact_scales=160, zero_reconstruction_errors=True)


def pair(stream, reference, *, check_seq=False):
    on = arm(stream,reference,False,check_seq=check_seq)
    off = arm(stream,reference,True,check_seq=check_seq)
    require(on["boundary_attributed_bits"] == off["boundary_attributed_bits"],"boundary bill mismatch")
    g = off["indexed_bits"]-on["indexed_bits"]
    require(g == off["interior_attributed_bits"]-on["interior_attributed_bits"], "charged gain not interior")
    return dict(on=on,off=off,indexed_gain=g,
                ideal_gain=off["interior_ideal_bits"]-on["interior_ideal_bits"],
                sequential_gain=off["sequential_bits"]-on["sequential_bits"])


def init_worker():
    global _DATA
    _DATA = matched.load_seals()


def measure(trial):
    if _DATA is None: init_worker()
    src,a,b,old,new = _DATA
    stream = src if trial == 0 else shuffle_stream(src,trial)
    old_pair = pair(stream,a,check_seq=trial in (0,1))
    new_pair = pair(stream,b,check_seq=trial in (0,1))
    require(abs(old_pair["ideal_gain"]-new_pair["ideal_gain"]) <= 1e-6, "ideal gain depends on boundary coder")
    require(old_pair["on"]["interior_counts"] == new_pair["on"]["interior_counts"],"context visits differ across builds")
    require(old_pair["off"]["interior_counts"] == new_pair["off"]["interior_counts"],"pooled visits differ across builds")
    return dict(trial=trial,original=old_pair,improved=new_pair)


def quantile(xs,p):
    s=sorted(xs)
    # Nearest-rank order statistic, no interpolation for the decision line.
    return s[max(0,math.ceil(p*len(s))-1)]


def metric(stat, null):
    n=len(null); mean=statistics.fmean(null); excess=stat-mean
    q95=quantile(null,.95)
    return dict(statistic=stat,null=mean,excess=excess,draws=n,minimum=min(null),maximum=max(null),
                sample_sd=statistics.stdev(null),q025=quantile(null,.025),q95=q95,q975=quantile(null,.975),
                upper_tail_count=sum(x>=stat for x in null),p_one_sided=(1+sum(x>=stat for x in null))/(n+1),
                randomization_excess_lower=stat-q95)


def summarize(obs, rows):
    out={}
    for build in ("original","improved"):
        observed=obs[build]; pairs=[r[build] for r in rows]
        triple=metric(observed["indexed_gain"],[r["indexed_gain"] for r in pairs])
        ideal=metric(observed["ideal_gain"],[r["ideal_gain"] for r in pairs])
        seq=metric(observed["sequential_gain"],[r["sequential_gain"] for r in pairs])
        shuffled_on=statistics.fmean(r["on"]["indexed_bits"] for r in pairs)
        shuffled_off=statistics.fmean(r["off"]["indexed_bits"] for r in pairs)
        direct_g=(shuffled_on-observed["on"]["indexed_bits"])/shuffled_on
        ratio=triple["excess"]/shuffled_on
        lower_direct=quantile([r["on"]["indexed_bits"]-observed["on"]["indexed_bits"] for r in pairs],.05)
        compression=observed["indexed_gain"]/observed["off"]["indexed_bits"]
        decision=(triple["p_one_sided"]<=.05 and triple["randomization_excess_lower"]>0
                  and ratio>=.05 and direct_g>=.05 and lower_direct>0 and compression>=.03)
        out[build]=dict(indexed=triple,ideal=ideal,sequential=seq,
            shuffled_context_on_mean_bits=shuffled_on,shuffled_context_off_mean_bits=shuffled_off,
            observed_on_bits=observed["on"]["indexed_bits"],observed_off_bits=observed["off"]["indexed_bits"],
            excess_over_mean_shuffled_context_on=ratio,direct_g=direct_g,
            direct_q05_difference_bits=lower_direct,
            compression_vs_pooled=compression,fixture_spatial_call="PASS" if decision else "FAIL",
            observed_pooled_ideal_bits=observed["off"]["interior_ideal_bits"],
            max_pooled_ideal_delta=max(abs(r["off"]["interior_ideal_bits"]-observed["off"]["interior_ideal_bits"]) for r in pairs))
        require(out[build]["max_pooled_ideal_delta"]<=1e-6, "persistent pooled ideal exchangeability violated")
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    require(a.workers>=1,"invalid worker count")
    preset=load_preset(); start=time.monotonic()
    require(not a.output.exists(),"refuse overwrite existing result")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    init_worker()
    obs=measure(0)
    require((obs["original"]["indexed_gain"],obs["improved"]["indexed_gain"])==(895,889),"observed charged statistic mismatch")
    require(abs(obs["original"]["ideal_gain"]-891.217224320297)<=1e-6,"observed ideal mismatch")
    require(obs["original"]["on"]["indexed_sha256"]==matched.OLD_SHA,"original seal did not reproduce")
    require(obs["improved"]["on"]["sequential_sha256"]==matched.NEW_SHA,"improved seal did not reproduce")
    print("Observed sealed wires reproduced; starting 999 registered draws",flush=True)
    rows=[]
    # Preserve the fixed draw order. Never drop an unencodable or failed draw.
    # Incremental checkpoint is explicitly incomplete and not a verdict.
    progress=a.output.with_suffix(".partial.jsonl")
    require(not progress.exists(),"partial exists; use a fresh output path")
    with progress.open("w") as f, ProcessPoolExecutor(max_workers=a.workers,initializer=init_worker) as ex:
        for row in ex.map(measure,range(1,N+1),chunksize=1):
            rows.append(row); f.write(json.dumps(row,separators=(",",":"),sort_keys=True)+"\n");f.flush()
            if len(rows)%50==0: print(f"{len(rows)}/{N} decoded draws, {time.monotonic()-start:.1f}s",flush=True)
    require(len(rows)==N,"incomplete null")
    summary=summarize(obs,rows)
    result=dict(status="COMPLETE",preset=preset,preset_sha256=sha256(PRESET.read_bytes()).hexdigest(),
                source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),observed=obs,draws=rows,summary=summary,
                indexed_boundary_assertions=4*32*(N+1),indexed_exact_grids=4*32*(N+1),
                sequential_cold_decode_draws=[0,1],
                note="Fixed-fixture conditional randomization, not independent-seed generalization. Sequential gains are exact framing of independently decoded canonical indexed records; cold sequential read verified on observed and first null draw.")
    temp=a.output.with_suffix(".tmp")
    temp.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")
    temp.replace(a.output)
    print(json.dumps(summary,indent=2));print(f"elapsed {time.monotonic()-start:.1f}s; result sha256 {sha256(a.output.read_bytes()).hexdigest()}",flush=True)

if __name__=="__main__":
    main()
