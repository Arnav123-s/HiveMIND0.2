"""Prospective unscored natural-correction census on the certified micro-lab.

Run after the separate Gate 0 fixture passes. Native run_cell drives all updates;
observer reads at constructor (step zero) and after the native finish barrier.
Sparse full checkpoints + hashes and training seed reconstruct every event.
"""
from __future__ import annotations
import argparse, base64, collections, gzip, hashlib, json, math, os, pathlib
import random, subprocess, sys, time
from unittest.mock import patch

import numpy as np
import torch
from training.experiments import micro_lab as lab
from training.experiments.o4_gate0 import evaluate_panel

COMMIT = "3b1df6c7f1ecba47771de0b1d8e84e6b272ccf9d"
CONFIG = dict(trainer="bin-muonbivote", steps=2000, bs=256, dim=64,
              gamma=.98, tau=64, held_seed=777000, held_n=4096,
              flip_schedule="sync", kawasaki=False)
BATCHES = [[dict(task=t, seed=810000+4*b+i) for i,t in enumerate(("add","sub","add","sub"))] for b in range(4)]
END = 1100
PANEL_N = 64
PANEL_SEED = 884211
CP_STRIDE = 64

def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()

def put(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True, indent=2)+"\n")

def jline(f, row):
    f.write(json.dumps(row,sort_keys=True,separators=(",",":"))+"\n")

def b64(a): return base64.b64encode(a).decode("ascii")
def thread_config():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

def config_for(task,seed):
    return dict(task=task,trainer=CONFIG["trainer"],steps=CONFIG["steps"],bs=256,dim=64,
                votes=16,gate=True,tau=64,eval_every=100,trace=False,freeze_from=None,
                stagger=False,servo=False,kawasaki=False,lowbit_dw=0,row_gate=False,
                counter_bits=8,ternary_dw=False,b_filter=0.0,alpha_beta_adamw=False,
                flip_schedule="sync",sync_steps=500,seed=seed,held_seed=777000,held_n=4096)

def fingerprint(s):
    # The native helper omits global Python RNG; include it separately.
    return lab._state_digest({k:v for k,v in s.items() if k not in ("config","history")})

def python_hash(s): return hashlib.sha256(repr(s["python_rng"]).encode()).hexdigest()

def flatten(tr):
    return np.concatenate([s.detach().reshape(-1).to(torch.uint8).numpy() for s in tr.state])

def manifest(root, gate0):
    if root.joinpath("manifest.json").exists(): raise FileExistsError("manifest already frozen")
    gate = json.loads(pathlib.Path(gate0).read_text())
    # A separate caller validates explicit Gate 0 outcome before invoking this freeze.
    if gate.get("status") not in ("PASS","pass") and gate.get("passed") is not True and gate.get("pass") is not True:
        raise ValueError("Gate 0 receipt does not assert PASS")
    repo = pathlib.Path(__file__).resolve().parents[2]
    head = subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    if head != COMMIT: raise ValueError(f"unexpected source base {head}")
    root.mkdir(parents=True,exist_ok=True)
    m=dict(schema=1,source_commit=COMMIT,config=CONFIG,gamma_repr=float(.98).hex(),
           torch=torch.__version__,threads=1,device="cpu",schedule_steps=2000,
           endpoint=END,panel_n=PANEL_N,panel_seed=PANEL_SEED,batches=BATCHES,
           minimum_admitted_births=1000,minimum_complete_losses=256,cap_per_step=4,max_batches=4,
           checkpoint_stride=CP_STRIDE,gate0_sha256=sha(gate0),
           primary_rule="smallest panel index among wrong-to-right at commit; admission in registered trajectory order up to four births per relative step; never inspect future for admission",
           loss_rule="first later committed wrong answer; endpoint censoring; immediate and one native commit horizon",
           diagnostic_rule="birth attribution on first 256 complete admitted histories in registered trajectory/commit order; heavy chance/collateral first 32 of those with next commit available; all r=0 reported exactly; diagnostic resource cap separately",
           resource_cap="4 predetermined batches of 4 independent 1100-update trajectories; stop only after a completed batch with >=1000 admitted births and >=256 complete natural losses, or after 4 batches",
           panel_rule="native held_set task, panel_seed 884211; greedy grouped by prompt length, no padding, first newline or 14 decode iterations; case-level exact answer",
           frozen_code={p.name:sha(p) for p in [pathlib.Path(__file__), pathlib.Path(__file__).with_name("o4_gate0.py")]},
           trainer_source_sha256=sha(pathlib.Path(__file__).parent/"micro_lab.py"))
    put(root/"manifest.json",m)
    (root/"manifest.sha256").write_text(sha(root/"manifest.json")+"  manifest.json\n")
    return m

def verify_manifest(root):
    p=root/"manifest.json"
    m=json.loads(p.read_text())
    assert sha(p)==(root/"manifest.sha256").read_text().split()[0]
    for name,want in m["frozen_code"].items():
        assert sha(pathlib.Path(__file__).parent/name)==want, f"changed code {name}"
    assert sha(pathlib.Path(__file__).parent/"micro_lab.py")==m["trainer_source_sha256"]
    assert m["config"]==CONFIG and m["gamma_repr"]==float(.98).hex()
    return m

def capture(root,task,seed):
    m=verify_manifest(root)
    assert dict(task=task,seed=seed) in [x for b in m["batches"] for x in b]
    directory=root/f"{task}-{seed}"
    directory.mkdir(exist_ok=False)
    cps=directory/"checkpoints"; cps.mkdir()
    panel=lab.held_set(task,n=PANEL_N,seed=PANEL_SEED)
    config=config_for(task,seed)
    random.seed(seed)
    tr_base=lab.BiVote
    batch_base=lab.make_batch
    previous=None; previous_ok=None; latest_batch=None; latest_rng=None
    names=[]; shapes=[]; stages=collections.Counter()
    t0=time.monotonic(); eval_seconds=0.; hash_seconds=0.; io_seconds=0.
    digest_end=None; py_end=None; observed_flips=0; first_native_check=False
    path=directory/"steps.jsonl.gz"
    with gzip.open(path,"wt",compresslevel=3) as log:
        def batch(task_arg,rng,bs):
            nonlocal latest_batch,latest_rng
            x,y=batch_base(task_arg,rng,bs)
            latest_batch=(x,y); latest_rng=rng
            return x,y
        class Observer(tr_base):
            def __init__(self, model,*args,**kw):
                super().__init__(model,*args,**kw)
                assert self.gamma==.98 and self.total==2000 and self.tau==64
                ns={id(v):k for k,v in model.named_modules()}
                names.extend(ns[id(v)] for v in self.layers)
                shapes.extend(list(v.shape) for v in self.state)
                self.observe(model,0,random.Random(seed),None)
            def observe(self,model,step,rng,batch_pair):
                nonlocal previous,previous_ok,eval_seconds,hash_seconds,io_seconds,digest_end,py_end,observed_flips,first_native_check
                assert self.gamma==.98
                st=time.monotonic()
                state=lab._cell_state(model,self,rng,config,step,{})
                digest=fingerprint(state); ph=python_hash(state)
                x=flatten(self); hash_seconds+=time.monotonic()-st
                st=time.monotonic()
                # Native install invariant; no hook writes to live tensors.
                assert all(torch.equal(l.weight.detach(),self._alpha(i)[:,None]*s+self.beta[i][:,None]) for i,(l,s) in enumerate(zip(self.layers,self.state)))
                pred=evaluate_panel(model,panel,verify_native=not first_native_check)
                first_native_check=True
                eval_seconds+=time.monotonic()-st
                # Inference must be read-only in every continuation-relevant field.
                assert fingerprint(lab._cell_state(model,self,rng,config,step,{}))==digest
                assert python_hash(lab._cell_state(model,self,rng,config,step,{}))==ph
                correct=[bool(v) for v in pred["correct"]]
                row=dict(step=step,correct=correct,prediction_hex=pred["prediction_hex"],
                         state_digest=digest,python_rng_digest=ph,batch_digest=None,
                         primary_target=None)
                if previous is None:
                    row["initial_bits_b64"]=b64(np.packbits(x,bitorder="little").tobytes())
                    assert step==0
                else:
                    change=np.flatnonzero(previous!=x).astype("<u4")
                    observed_flips+=len(change)
                    row["changes_b64"]=b64(change.tobytes())
                    row["batch_digest"]=lab._state_digest(dict(x=batch_pair[0],y=batch_pair[1]))
                    births=[i for i,(a,b) in enumerate(zip(previous_ok,correct)) if not a and b]
                    row["primary_target"]=births[0] if births else None
                    stages["all_births"]+=len(births); stages["primary_births"]+=bool(births)
                if step%CP_STRIDE==0 or step==END:
                    st=time.monotonic()
                    torch.save(state,cps/f"{step:04d}.pt")
                    io_seconds+=time.monotonic()-st
                jline(log,row); log.flush()
                previous=x; previous_ok=correct; digest_end=digest; py_end=ph
                if step and step%100==0:
                    print(f"{task}-{seed}: step={step} all={stages['all_births']} primary={stages['primary_births']} EM={sum(correct)}/{len(correct)} wall={time.monotonic()-t0:.1f}",flush=True)
            def finish(self,model,done=0.,**kw):
                super().finish(model,done,**kw)
                self.observe(model,self.step_n,latest_rng,latest_batch)
        with patch.object(lab,"BiVote",Observer),patch.object(lab,"make_batch",batch):
            result=lab.run_cell(task,seed=seed,**CONFIG,
                                checkpoint_path=directory/"native_endpoint.pt",checkpoint_step=END,
                                stop_at_checkpoint=True,state_digest=True)
    native=torch.load(directory/"native_endpoint.pt",map_location="cpu",weights_only=True)
    assert fingerprint(native)==digest_end and python_hash(native)==py_end
    assert observed_flips==result["total_flip_count"]
    assert native["step"]==END and native["config"]==config
    # Native endpoint is redundant with the sparse endpoint, but kept for the independent receipt.
    meta=dict(task=task,seed=seed,panel=panel,names=names,shapes=shapes,
              config=config,gamma=.98,endpoint=END,observed_flips=observed_flips,
              native_endpoint_equal=True,native_result=result,counts=dict(stages),
              elapsed_s=time.monotonic()-t0,evaluation_seconds=eval_seconds,
              hash_seconds=hash_seconds,checkpoint_write_seconds=io_seconds,
              checkpoints={p.name:sha(p) for p in sorted(cps.glob("*.pt"))},
              steps_sha256=sha(path),native_endpoint_sha256=sha(directory/"native_endpoint.pt"))
    put(directory/"trajectory.json",meta)
    return meta

def read_steps(directory):
    with gzip.open(directory/"steps.jsonl.gz","rt") as f:
        return [json.loads(line) for line in f]

def delta(row): return np.frombuffer(base64.b64decode(row["changes_b64"]),dtype="<u4")

def catalogue(root):
    m=verify_manifest(root); cap=collections.Counter(); funnel=collections.Counter(); all_events=[]
    final_batches=0
    for batch in m["batches"]:
        if not all((root/f"{x['task']}-{x['seed']}"/"trajectory.json").exists() for x in batch): break
        final_batches+=1
        for spec in batch:
            task,seed=spec["task"],spec["seed"]; key=f"{task}-{seed}"
            d=root/key; meta=json.loads((d/"trajectory.json").read_text()); rows=read_steps(d)
            assert len(rows)==END+1
            shapes=meta["shapes"]; n=sum(math.prod(s) for s in shapes)
            bits=np.unpackbits(np.frombuffer(base64.b64decode(rows[0]["initial_bits_b64"]),dtype=np.uint8),bitorder="little")[:n].copy()
            active={}; previous=rows[0]["correct"]
            for row in rows[1:]:
                step=row["step"]; ch=delta(row); bits[ch]^=1; now=row["correct"]
                # Link all previously observed births to their first failure.
                for i,(a,b) in enumerate(zip(previous,now)):
                    if a and not b and i in active:
                        event,support,values=active.pop(i)
                        event.update(loss_step=step,age=step-event["fix_step"],r=int(np.count_nonzero(bits[support]!=values)),
                                     horizon_available=step<END)
                births=[i for i,(a,b) in enumerate(zip(previous,now)) if not a and b]
                primary=births[0] if births else None
                assert primary==row["primary_target"]
                allow=primary is not None and cap[step]<m["cap_per_step"]
                if allow: cap[step]+=1
                for i in births:
                    event=dict(id=f"{key}:{step}:{i}",task=task,seed=seed,target_index=i,fix_step=step,
                               loss_step=None,r=None,age=None,m=len(ch),primary_target=i==primary,
                               admitted=(i==primary and allow),horizon_available=False)
                    all_events.append(event); active[i]=(event,ch.copy(),bits[ch].copy())
                previous=now
            funnel["trajectories"]+=1; funnel["commits"]+=END; funnel["panel_transitions"]+=END*len(meta["panel"])
        admitted=[e for e in all_events if e["admitted"]]
        if len(admitted)>=m["minimum_admitted_births"] and sum(e["loss_step"] is not None for e in admitted)>=m["minimum_complete_losses"]: break
    with gzip.open(root/"catalogue.jsonl.gz","wt",compresslevel=6) as f:
        for e in all_events: jline(f,e)
    groups={"all":all_events,"primary_pre_cap":[e for e in all_events if e["primary_target"]],
            "admitted":[e for e in all_events if e["admitted"]]}
    def count_group(events):
        lost=[e for e in events if e["loss_step"] is not None]
        return dict(births=len(events),lost=len(lost),never_lost_censored=len(events)-len(lost),
                    r0=sum(e["r"]==0 for e in lost),r_positive=sum(e["r"]>0 for e in lost),
                    r_distribution=dict(sorted(collections.Counter(e["r"] for e in lost).items())),
                    age_distribution=dict(sorted(collections.Counter(e["age"] for e in lost).items())),
                    empty_delta=sum(e["m"]==0 for e in events),
                    horizon_available=sum(e["horizon_available"] for e in lost),
                    distinct_targets=len({(e["task"],e["seed"],e["target_index"]) for e in events}))
    out=dict(completed_batches=final_batches,**funnel,groups={k:count_group(v) for k,v in groups.items()},
             max_admitted_per_relative_step=max(cap.values(),default=0),
             enough_screened=len(groups["admitted"])>=1000,
             enough_losses=sum(e["loss_step"] is not None for e in groups["admitted"])>=256)
    put(root/"funnel.json",out)
    return out

def cli():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("freeze"); a.add_argument("--root",type=pathlib.Path,required=True); a.add_argument("--gate0",type=pathlib.Path,required=True)
    a=sub.add_parser("capture"); a.add_argument("--root",type=pathlib.Path,required=True); a.add_argument("--task",required=True); a.add_argument("--seed",type=int,required=True)
    a=sub.add_parser("catalogue"); a.add_argument("--root",type=pathlib.Path,required=True)
    args=p.parse_args()
    if args.mode=="freeze": print(json.dumps(manifest(args.root,args.gate0),indent=2))
    if args.mode=="capture": thread_config(); capture(args.root,args.task,args.seed)
    if args.mode=="catalogue": print(json.dumps(catalogue(args.root),indent=2))
if __name__=="__main__": cli()
