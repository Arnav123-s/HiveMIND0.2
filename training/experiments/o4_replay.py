"""Deterministic diagnostic endpoint materialization for the sealed O4 pilot.

Selection is only the manifest's registered ordered first-256 complete admitted
losses; raw committed masks, sparse checkpoints and logged fingerprints supply
all facts. No trainer source edits, no synthetic corrections, no scored cohort.
"""
from __future__ import annotations
import argparse
import collections
import gzip
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from training.experiments import micro_lab as lab
from training.experiments import o4_census as census
from training.experiments.o4_gate0 import materialize


def _require(ok, message):
    if not ok:
        raise AssertionError(message)


def _read_catalogue(path):
    with gzip.open(path,"rt") as f:
        return [json.loads(line) for line in f]


def _atomic_json(path, value):
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value,sort_keys=True,indent=2)+"\n")
    tmp.replace(path)


def _snapshot(model,tr,rng,c,step,history):
    return lab._cell_state(model,tr,rng,c,step,history)


def _fingerprint_check(state,row,where):
    actual=census.fingerprint(state)
    _require(actual==row["state_digest"],f"{where}: fingerprint mismatch actual={actual} expected={row['state_digest']}")
    py=census.python_hash(state)
    _require(py==row["python_rng_digest"],f"{where}: Python RNG mismatch actual={py} expected={row['python_rng_digest']}")


def _coordinates(support,values,offsets,shapes):
    result=[]
    for q,v in zip(support.tolist(),values.tolist(),strict=True):
        layer=int(np.searchsorted(offsets,q,side="right")-1)
        local=int(q-offsets[layer]);r,c=divmod(local,shapes[layer][1])
        result.append([layer,r,c,int(v)])
    return result


def _sham_availability(bits,support,values,offsets):
    # An actual overwrite changes only coordinates R where current != V.
    # Need equally many 0->1 and 1->0 sites outside the whole S in each layer.
    detail=[]; feasible=True; all_feasible=True; rr=0
    for li,(lo,hi) in enumerate(zip(offsets[:-1],offsets[1:])):
        s0,s1=np.searchsorted(support,[lo,hi]);ss=support[s0:s1];vv=values[s0:s1]
        current=bits[ss]
        up=int(np.count_nonzero((current==0)&(vv==1)))
        down=int(np.count_nonzero((current==1)&(vv==0)))
        noop0=int(np.count_nonzero((current==0)&(vv==0)))
        noop1=int(np.count_nonzero((current==1)&(vv==1)))
        outside_ones=int(bits[lo:hi].sum())-int(current.sum())
        outside_zeros=int(hi-lo-len(ss))-outside_ones
        assert outside_zeros>=0 and outside_ones>=0
        ok=outside_zeros>=up and outside_ones>=down
        all_ok=outside_zeros>=up+noop0 and outside_ones>=down+noop1
        feasible &= ok; all_feasible &= all_ok; rr+=up+down
        detail.append(dict(layer=li,outside_S_zero=outside_zeros,outside_S_one=outside_ones,
                           up=up,down=down,noop_zero=noop0,noop_one=noop1,
                           realized_feasible=bool(ok),all_assignments_feasible=bool(all_ok)))
    return rr,bool(feasible),bool(all_feasible),detail


def inspect_trajectory(root,spec,admitted,selected,rows,meta):
    key=f"{spec['task']}-{spec['seed']}"
    shapes=meta["shapes"]
    offsets=np.array([0]+list(np.cumsum([math.prod(s) for s in shapes])),dtype=np.int64)
    n=int(offsets[-1]);_require(n==147456,f"{key}: unexpected topology")
    import base64
    packed=np.frombuffer(base64.b64decode(rows[0]["initial_bits_b64"],validate=True),dtype=np.uint8)
    _require(len(packed)*8==n,f"{key}: initial grid byte length")
    bits=np.unpackbits(packed,bitorder="little")[:n].copy()
    births=collections.defaultdict(list);losses=collections.defaultdict(list)
    for e in admitted:
        births[e["fix_step"]].append(e);losses[e["loss_step"]].append(e)
    active={}; sham=[]; event_rows={}
    for step,row in enumerate(rows[1:],start=1):
        _require(row["step"]==step,f"{key}: row order")
        ch=census.delta(row)
        _require(len(ch)==0 or (int(ch[-1])<n and np.all(ch[1:]>ch[:-1])),f"{key}:{step}: invalid or duplicated raw coordinate")
        bits[ch]^=1
        for e in births.get(step,()):
            i=e["target_index"]
            _require(e["m"]==len(ch) and not rows[step-1]["correct"][i] and row["correct"][i],f"{e['id']}: birth mismatch")
            _require(e["id"] not in active, f"{e['id']}: birth duplicate")
            active[e["id"]]=(ch.copy(),bits[ch].copy())
        for e in losses.get(step,()):
            i=e["target_index"]
            _require(e["fix_step"]<step and rows[step-1]["correct"][i] and not row["correct"][i],f"{e['id']}: natural loss mismatch")
            _require(all(rows[j]["correct"][i] for j in range(e["fix_step"],step)),f"{e['id']}: not first subsequent failure")
            ss,vv=active.pop(e["id"])
            r,feasible,all_feasible,detail=_sham_availability(bits,ss,vv,offsets)
            _require(r==e["r"] and e["age"]==step-e["fix_step"],f"{e['id']}: raw r/age disagrees")
            sham_row=dict(id=e["id"],task=e["task"],seed=e["seed"],fix_step=e["fix_step"],loss_step=step,m=e["m"],r=r,
                          sham_feasible_realized=feasible,sham_feasible_all_assignments=all_feasible,sham_availability=detail)
            sham.append(sham_row)
            if e["id"] in selected:
                result={**e,**sham_row,"panel_key":f"{e['task']}:{e['seed']}",
                        "support":_coordinates(ss,vv,offsets,shapes),
                        "heavy_diagnostic":selected[e["id"]],
                        "positive_r_supplement":bool(r>0)}
                event_rows[e["id"]]=result
    _require(not active,f"{key}: complete event remained active")
    _require(len(sham)==len(admitted),f"{key}: missing admitted sham rows")
    return sham,event_rows


def replay_trajectory(root,spec,meta,rows,needed):
    """Replay each stride64 segment no more than once through last needed step."""
    key=f"{spec['task']}-{spec['seed']}"; directory=root/key
    originals=directory/"checkpoints"
    derived=root/"derived_checkpoints"/key
    derived.mkdir(parents=True,exist_ok=True)
    available=sorted(int(p.stem) for p in originals.glob("*.pt"))
    target_steps=set(needed)
    segments=collections.defaultdict(list)
    for target in sorted(target_steps):
        anchor=max(s for s in available if s<=target)
        segments[anchor].append(target)
    outputs={};verified_steps=0; anchors=0; written=0; replay_s=0.; hashing_s=0.; io_s=0.
    for anchor,targets in sorted(segments.items()):
        path=originals/f"{anchor:04d}.pt"
        _require(meta["checkpoints"][path.name]==census.sha(path),f"{key}:{anchor}: checkpoint SHA differs")
        t=time.monotonic()
        m,tr,rng,c,step,history=materialize(path)
        io_s+=time.monotonic()-t
        _require(step==anchor and tr.gamma.hex()==float(.98).hex(),f"{key}:{anchor}: native anchor mismatch")
        t=time.monotonic();_fingerprint_check(_snapshot(m,tr,rng,c,step,history),rows[step],f"{key}:{step} anchor")
        hashing_s+=time.monotonic()-t;anchors+=1
        if step in target_steps:
            outputs[step]=str(path.resolve())
        for step in range(anchor+1,max(targets)+1):
            t=time.monotonic()
            x,y=lab.make_batch(c["task"],rng,c["bs"])
            batch=lab._state_digest({"x":x,"y":y})
            _require(batch==rows[step]["batch_digest"],f"{key}:{step}: native batch digest differs actual={batch} expected={rows[step]['batch_digest']}")
            tr.begin();loss=F.cross_entropy(m(x).reshape(-1,lab.VOCAB),y.reshape(-1));loss.backward();tr.finish(m,done=step/c["steps"])
            _require(tr.step_n==step and tr.gamma.hex()==float(.98).hex(),f"{key}:{step}: native trainer step/gamma mismatch")
            replay_s+=time.monotonic()-t
            t=time.monotonic();state=_snapshot(m,tr,rng,c,step,history)
            _fingerprint_check(state,rows[step],f"{key}:{step} replay")
            hashing_s+=time.monotonic()-t;verified_steps+=1
            if step in target_steps:
                out=derived/f"{step:04d}.pt"
                if out.exists():
                    old=torch.load(out,map_location="cpu",weights_only=True)
                    _fingerprint_check(old,rows[step],f"{key}:{step} existing derived")
                else:
                    t=time.monotonic();tmp=out.with_suffix(".pt.tmp");torch.save(state,tmp);tmp.replace(out)
                    io_s+=time.monotonic()-t;written+=1
                outputs[step]=str(out.resolve())
        print(f"replay {key}: anchor {anchor} -> {max(targets)}; verified {verified_steps} native updates",flush=True)
    _require(set(outputs)==target_steps,f"{key}: missing requested materialization")
    return outputs,dict(anchors_checked=anchors,replayed_steps_verified=verified_steps,
                        materialized_unique_steps=len(outputs),new_checkpoint_files=written,
                        native_replay_and_batch_seconds=replay_s,state_hash_seconds=hashing_s,checkpoint_io_seconds=io_s)


def run(root):
    root=Path(root).resolve();m=census.verify_manifest(root);start=time.monotonic()
    catalogue=root/"catalogue.jsonl.gz"
    source_sha=census.sha(catalogue)
    events=_read_catalogue(catalogue)
    all_admitted=[e for e in events if e["admitted"] and e["loss_step"] is not None]
    target=m["minimum_complete_losses"]
    _require(len(all_admitted)>=target,f"complete admitted loss cohort underfilled: {len(all_admitted)} < {target}")
    selected=all_admitted[:target]
    order=[(x["task"],x["seed"]) for b in m["batches"] for x in b]
    rank={k:i for i,k in enumerate(order)}
    _require([e["id"] for e in selected]==[e["id"] for e in sorted(selected,key=lambda e:(rank[(e["task"],e["seed"])],e["fix_step"],e["target_index"]))],"catalogue order not registered order")
    heavy_ids={e["id"] for e in [x for x in selected if x["horizon_available"]][:32]}
    selected_ids={e["id"]:e["id"] in heavy_ids for e in selected}
    groups=collections.defaultdict(list)
    for e in all_admitted:groups[(e["task"],e["seed"])].append(e)
    sham_all=[];result_by_id={};panels={};replays={};paths_by_key={}
    for task,seed in order:
        key=f"{task}-{seed}";d=root/key
        if not (d/"trajectory.json").exists():continue
        meta=json.loads((d/"trajectory.json").read_text())
        panels[f"{task}:{seed}"]=meta["panel"]
        group=groups.get((task,seed),[])
        if not group:continue
        _require(meta["steps_sha256"]==census.sha(d/"steps.jsonl.gz"),f"{key}: raw tape SHA mismatch")
        rows=census.read_steps(d)
        _require(len(rows)==m["endpoint"]+1,f"{key}: incomplete trajectory")
        sham,erows=inspect_trajectory(root,{"task":task,"seed":seed},group,selected_ids,rows,meta)
        sham_all.extend(sham);result_by_id.update(erows)
        needed=set()
        for e in erows.values():
            needed.update((e["fix_step"],e["loss_step"]))
            if (e["heavy_diagnostic"] or e["positive_r_supplement"]) and e["horizon_available"]:
                needed.add(e["loss_step"]+1)
        if needed:
            paths,replay_stats=replay_trajectory(root,{"task":task,"seed":seed},meta,rows,needed)
            paths_by_key[(task,seed)]=paths;replays[key]=replay_stats
        print(f"{key}: sham {sum(e['sham_feasible_realized'] for e in sham)}/{len(sham)}; selected {len(erows)}",flush=True)
    _require(len(sham_all)==len(all_admitted),"all-admitted sham census incomplete")
    _require(set(result_by_id)==set(selected_ids),"selected diagnostic events incomplete")
    _require(census.sha(catalogue)==source_sha,"catalogue changed during materialization")
    selected_rows=[]
    for e in selected:
        event=result_by_id[e["id"]];paths=paths_by_key[(e["task"],e["seed"])]
        event.update(birth_checkpoint=paths[e["fix_step"]],loss_checkpoint=paths[e["loss_step"]],
                     next_checkpoint=paths[e["loss_step"]+1] if (event["heavy_diagnostic"] or event["positive_r_supplement"]) and event["horizon_available"] else None)
        selected_rows.append(event)
    _require(sum(e["heavy_diagnostic"] for e in selected_rows)==len(heavy_ids),"heavy cohort mismatch")
    _atomic_json(root/"panels.json",panels)
    sham_path=root/"all_admitted_sham.jsonl.gz";temp=sham_path.with_suffix(".gz.tmp")
    with gzip.open(temp,"wt",compresslevel=5) as f:
        for row in sham_all:census.jline(f,row)
    temp.replace(sham_path)
    selected_path=root/"diagnostic_events.jsonl";temp=selected_path.with_suffix(".jsonl.tmp")
    with temp.open("w") as f:
        for row in selected_rows:census.jline(f,row)
    temp.replace(selected_path)
    result=dict(status="PASS",scope="unscored pilot diagnostic materialization and raw-bit sham feasibility; no behavioral claim",
                manifest_sha256=census.sha(root/"manifest.json"),catalogue_sha256=source_sha,
                replay_source_sha256=census.sha(Path(__file__)),
                all_complete_admitted=len(all_admitted),selected=len(selected_rows),heavy_selected=len(heavy_ids),
                positive_r_supplement=sum(e["positive_r_supplement"] for e in selected_rows),
                all_admitted_sham_feasible_realized=sum(e["sham_feasible_realized"] for e in sham_all),
                all_admitted_sham_feasible_all_assignments=sum(e["sham_feasible_all_assignments"] for e in sham_all),
                selected_sham_feasible_realized=sum(e["sham_feasible_realized"] for e in selected_rows),
                selected_sham_feasible_all_assignments=sum(e["sham_feasible_all_assignments"] for e in selected_rows),
                selected_r0=sum(e["r"]==0 for e in selected_rows),
                selected_r_distribution=dict(sorted(collections.Counter(e["r"] for e in selected_rows).items())),
                selected_age_distribution=dict(sorted(collections.Counter(e["age"] for e in selected_rows).items())),
                selected_by_trajectory=dict(collections.Counter(e["panel_key"] for e in selected_rows)),
                replay=replays,replayed_updates_total=sum(v["replayed_steps_verified"] for v in replays.values()),
                unique_checkpoint_total=sum(v["materialized_unique_steps"] for v in replays.values()),
                diagnostic_events_sha256=census.sha(selected_path),panels_sha256=census.sha(root/"panels.json"),
                sham_ledger_sha256=census.sha(sham_path),wall_seconds=time.monotonic()-start)
    _atomic_json(root/"diagnostic_materialization.json",result)
    print(json.dumps(result,sort_keys=True),flush=True)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);args=p.parse_args()
    census.thread_config();run(args.root)


if __name__=="__main__":main()
