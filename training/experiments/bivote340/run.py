"""Pinned BiVote 340M runner. Pilot is deliberately bounded; full is opt-in."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import uuid

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from .. import train as CH
from .stream import DOMAINS, TARGET, BASE, RESIDUAL, Tumbler, sha256

LOCKED_EXPECTED = {"gamma":.98,"tau":64,"eta0":12.,"eta_min":1.5,"ns_steps":3,
                   "lr_shared":.001,"ab_lr_scale":.015,"ab_betas":(.9,.99),
                   "alpha_clamp":(.05,8.),"reset":32,"seed":7}
RECIPE = dict(LOCKED_EXPECTED, margin_gate=True, margin_lo=2., margin_hi=5.,
              margin_eps=.05, margin_rho0=.25, margin_smin=.35,
              fast_sync=False, fast_ns3=False, precision="fp32",
              route_d=False, seed_model=0, total_steps=16384,
              governor_high=.015, governor_low=1e-5)
MILESTONES = (4435,8192,12288,16384)
REAL = dict(layers=12, dim=1536, ctx=1024, heads=24, capacity=1024)
SMALL = dict(layers=2, dim=32, ctx=32, heads=4, capacity=16)
# Byte vocabulary: one scored next byte == one target token.
EVAL_TOKENS_PER_DOMAIN = 8192
SMOKE_EVAL_TOKENS_PER_DOMAIN = 64


def atomic_bytes(p, b):
    p = Path(p)
    tmp = p.with_suffix(p.suffix+".tmp")
    with tmp.open("wb") as f:
        f.write(b); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,p)
    d = os.open(p.parent, os.O_RDONLY)
    try: os.fsync(d)
    finally: os.close(d)


def atomic_torch(p, value):
    p = Path(p)
    tmp = p.with_suffix(p.suffix+".tmp")
    with tmp.open("wb") as f:
        torch.save(value,f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,p)
    d = os.open(p.parent, os.O_RDONLY)
    try: os.fsync(d)
    finally: os.close(d)
    return sha256(p)


def pack(bits):
    return torch.from_numpy(np.packbits(bits.detach().cpu().numpy().reshape(-1), bitorder="little"))


def unpack(b, shape, device):
    return torch.from_numpy(np.unpackbits(b.numpy(), bitorder="little", count=math.prod(shape))
                            .reshape(shape)).to(device)


def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def rng_state():
    return dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                python=random.getstate(), numpy=np.random.get_state())


def restore_rng(s):
    torch.set_rng_state(s["torch"])
    if s["cuda"] is not None: torch.cuda.set_rng_state(s["cuda"])
    random.setstate(s["python"]); np.random.set_state(s["numpy"])


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def world():
    return dist.get_world_size() if dist.is_initialized() else 1


def sync():
    if torch.cuda.is_available(): torch.cuda.synchronize()
    if world()>1: dist.barrier()


def all_sum(t):
    # Local gradients already use the global 12-sequence denominator.
    # At world size one there is nothing to reduce.
    if world()>1: dist.all_reduce(t)
    return t


def gather(value):
    if world()==1: return [value]
    out=[None]*world(); dist.all_gather_object(out,value); return out


class Engine:
    def __init__(self, shape, device, *, rectangular_fold=False):
        self.shape, self.device = dict(shape), device
        self.recipe = dict(RECIPE)
        self.rectangular_fold = rectangular_fold
        CH.CTX = shape["ctx"]
        CH.VOCAB = 256
        torch.manual_seed(RECIPE["seed_model"])
        self.model = CH.Tiny(layers=shape["layers"], dim=shape["dim"],
                             heads=shape["heads"], rotary=True).to(device)
        self.trainer = CH.BiVote(self.model, lr=RECIPE["lr_shared"], gamma=RECIPE["gamma"],
                                tau=RECIPE["tau"], total_steps=None, route_d=False,
                                fast_sync=False, fast_ns3=False)
        if rectangular_fold:
            from .folded import rectangular_ns3
            self.trainer.rectangular_ns3 = rectangular_ns3
        self.trainer.margin_scale=1.
        self.step_n=0; self.tokens=0
        self.assert_recipe()

    def assert_recipe(self):
        t=self.trainer
        if (CH.LOCKED != LOCKED_EXPECTED or self.recipe != RECIPE or self.recipe.get("margin_gate") is not True
            or t.margin_scale is None or not 0.35 <= t.margin_scale <= 1
            or (t.gamma,t.tau,t.eta0,t.eta_min)!=(.98,64,12.,1.5)
            or t.fast_ns3 or t.fast_sync or t.total is not None
            or (t.rectangular_ns3 is not None) != self.rectangular_fold):
            raise RuntimeError("PINNED RECIPE / MARGIN GATE DRIFT")

    def shared(self):
        own={id(m.weight) for m in self.trainer.layers}
        return {n:p for n,p in self.model.named_parameters() if id(p) not in own}

    def step(self, batch):
        self.assert_recipe()
        t=self.trainer; t.begin()
        # Rank-contiguous partition, one sequence per microbatch. Equal unmasked
        # counts: local means divided by global sequence count, then SUM gradients.
        # Allreduce raw dL/dW BEFORE nonlinear NS-3, rounding, and thresholding.
        if batch.shape != (12,self.shape["ctx"]+1) or 12 % world():
            raise ValueError("batch shape or world size")
        rows=12//world(); local=batch[rank()*rows:(rank()+1)*rows]
        mass=torch.zeros((),device=self.device,dtype=torch.float64)
        loss_sum=torch.zeros_like(mass)
        for row in local:
            x=torch.as_tensor(row[None,:],dtype=torch.long,device=self.device)
            loss,rho,_=CH.chunked_margin_gated_loss(self.model,x[:,:-1],x[:,1:])
            (loss/12).backward()
            mass+=rho/12
            loss_sum+=loss.detach().double()/12
        for p in self.model.parameters():
            if p.grad is None: raise RuntimeError("missing gradient")
            all_sum(p.grad)
        rho=float(all_sum(mass)); loss=float(all_sum(loss_sum))
        t.margin_scale=max(.35,min(1.,rho/.25))
        self.assert_recipe()
        before=t.flips
        t.finish(done=self.step_n/RECIPE["total_steps"])
        self.step_n+=1; self.tokens+=12*self.shape["ctx"]
        # Gradients no longer required; release before staging checkpoints/eval.
        t.begin()
        return dict(step=self.step_n,tokens=self.tokens,loss=loss,rho_t=rho,
                    s_t=t.margin_scale,flips=t.flips-before,flips_total=t.flips,
                    batch_sha256=hashlib.sha256(batch.tobytes()).hexdigest())

    def inference(self):
        t=self.trainer
        return dict(shape=self.shape, recipe=self.recipe,
                    packed=[pack(b) for b in t.bits],
                    shapes=[list(b.shape) for b in t.bits],
                    alpha=[a.detach().cpu() for a in t.alpha],
                    beta=[b.detach().cpu() for b in t.beta],
                    shared={n:p.detach().cpu() for n,p in self.shared().items()})

    def model_state(self):
        t=self.trainer
        state = dict(inference=self.inference(), evidence=[e.cpu() for e in t.evid],
                    alpha_0=[a.cpu() for a in t.alpha_0],
                    optimizer=t.opt.state_dict(), eta_mult=t.eta_mult[:],
                    flips=t.flips, margin_scale=t.margin_scale,
                    updater_rng=t.rng.get_state(), step=self.step_n, tokens=self.tokens)
        if self.rectangular_fold: state["evidence_path"]="rectangular-fold"
        return state

    def load(self,state):
        t=self.trainer; inf=state["inference"]
        if inf["shape"]!=self.shape or inf["recipe"]!=RECIPE:
            raise RuntimeError("checkpoint recipe/shape mismatch")
        self.recipe=dict(inf["recipe"])
        with torch.no_grad():
            for n,p in self.shared().items(): p.copy_(inf["shared"][n])
            for i,(a,b) in enumerate(zip(t.alpha,t.beta)):
                t.bits[i]=unpack(inf["packed"][i],inf["shapes"][i],self.device)
                a.copy_(inf["alpha"][i]); b.copy_(inf["beta"][i])
                t.alpha_0[i]=state["alpha_0"][i].to(self.device)
                t.evid[i]=state["evidence"][i].to(self.device)
        t.opt.load_state_dict(state["optimizer"])
        t.eta_mult=state["eta_mult"][:]; t.flips=state["flips"]; t.margin_scale=state["margin_scale"]
        t.rng.set_state(state["updater_rng"]); self.step_n=state["step"]; t.step_n=self.step_n
        self.tokens=state["tokens"]
        t.install()
        self.assert_recipe()

    def signature(self):
        t=self.trainer
        return dict(bits=[digest(pack(b)) for b in t.bits], counters=[digest(e) for e in t.evid],
                    shared=[digest(p) for p in self.shared().values()],
                    alpha=[digest(a) for a in t.alpha], beta=[digest(b) for b in t.beta],
                    eta_mult=t.eta_mult[:], margin_scale=t.margin_scale, flips=t.flips,
                    updater_rng=digest(t.rng.get_state()), step=self.step_n, tokens=self.tokens)

    @torch.no_grad()
    def logits(self,x):
        return self.model(torch.as_tensor(x,dtype=torch.long,device=self.device)).cpu()

    def params(self):
        return dict(model=sum(p.numel() for p in self.model.parameters()),
                    binary=sum(b.numel() for b in self.trainer.bits),
                    vocabulary=self.model.tok.weight.numel(),
                    nonbinary_model=sum(p.numel() for p in self.shared().values()),
                    alpha_beta=sum(a.numel()+b.numel() for a,b in zip(self.trainer.alpha,self.trainer.beta)))



def aggregation_probe(device):
    """Actual collective at production target count, independent toy logits.

    Verifies raw mean gradient equivalence *before* the nonlinear updater.
    This is not a full-size model gradient comparison: the probe isolates
    reduction and gate semantics from GPU kernel rounding differences.
    """
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.d=2
            self.tok=torch.nn.Embedding(256,2,dtype=torch.float64,device=device)
            with torch.no_grad():
                self.tok.weight.zero_(); self.tok.weight[0,0]=8.; self.tok.weight[1,1]=8.
        def hidden(self,x):
            return F.one_hot(x,2).double()
    m=Toy()
    x=torch.zeros((12,1024),dtype=torch.long,device=device)
    y=x.clone(); y[6:]=1
    loss,ref_rho,ref_scale=CH.chunked_margin_gated_loss(m,x,y)
    loss.backward(); reference=m.tok.weight.grad.clone(); m.zero_grad()
    n=12//world(); sl=slice(rank()*n,(rank()+1)*n)
    loss,rho,_=CH.chunked_margin_gated_loss(m,x[sl],y[sl])
    (loss/world()).backward(); all_sum(m.tok.weight.grad)
    global_rho=float(all_sum(torch.tensor(rho/world(),device=device,dtype=torch.float64)))
    err=float((m.tok.weight.grad-reference).abs().max())
    if err>1e-12 or abs(global_rho-ref_rho)>1e-12 or abs(global_rho-.525)>1e-12 or ref_scale!=1:
        raise RuntimeError("global raw-gradient aggregation probe failed")
    _,confident,scale=CH.chunked_margin_gated_loss(m,x,x)
    if abs(confident-.05)>1e-12 or scale!=.35:
        raise RuntimeError("margin compensation probe failed")
    # Exercise the actual nonlinear updater with exactly representable
    # synthetic contributions; both ranks see the same globally summed gradient.
    probe=Engine(dict(layers=1,dim=16,ctx=16,heads=4,capacity=4),device)
    t=probe.trainer
    for i,layer in enumerate(t.layers):
        t.bits[i].zero_(); t.evid[i].fill_(63)
        layer.weight.grad=torch.full_like(layer.weight,-1./world())
        all_sum(layer.weight.grad)
    for p in probe.shared().values(): p.grad=torch.zeros_like(p)
    t.margin_scale=.35; t.finish(done=0.)
    flips=t.flips
    if flips<=0 or not all(bool((e[b==1]==32).all()) for e,b in zip(t.evid,t.bits)):
        raise RuntimeError("threshold/reset probe failed")
    sig=gather(probe.signature())
    if any(s!=sig[0] for s in sig): raise RuntimeError("collective flip divergence")
    return dict(targets=12288,world=world(),device=str(device),raw_grad_max_abs_error=err,
                global_rho=global_rho,high_confidence_rho=confident,
                high_confidence_scale=scale,counter_reset=32,forced_flips=flips)


def broadcast_batch(stream,device,ctx):
    if rank()==0:
        x,labels=stream.next()
        t=torch.from_numpy(x).to(device)
    else:
        t=torch.empty((12,ctx+1),dtype=torch.uint8,device=device); labels=None
    if world()>1: dist.broadcast(t,0)
    return t.cpu().numpy(),labels


def save(eng, stream, out, tag):
    # Each rank's RNG is relevant even if model state is replicated.
    rng=gather(rng_state())
    if rank()==0:
        previous=None
        pointer=out/(tag+".json")
        if tag=="rolling" and pointer.exists():
            previous=out/json.loads(pointer.read_text())["path"]
        p=out/(tag+f"-{eng.step_n:06d}-{uuid.uuid4().hex[:12]}.pt")
        val=dict(model=eng.model_state(),stream=stream.state(),rng=rng,world=world())
        h=atomic_torch(p,val)
        atomic_bytes(pointer, json.dumps(dict(path=p.name,sha256=h,step=eng.step_n)).encode())
        if previous and previous!=p and previous.parent==out and previous.name.startswith("rolling-"):
            previous.unlink(missing_ok=True)
    sync()


def read_checkpoint(out,tag):
    pointer=json.loads((out/(tag+".json")).read_text())
    p=out/pointer["path"]
    if sha256(p)!=pointer["sha256"]: raise RuntimeError("checkpoint SHA256 mismatch")
    val=torch.load(p,map_location="cpu",weights_only=False)  # only load own trusted checkpoint
    if val["world"]!=world(): raise RuntimeError("world size differs from save")
    return val


def reload(eng,stream,out,tag,manifest,fixed):
    saved=read_checkpoint(out,tag)
    old_logits=eng.logits(fixed)
    shape,device=eng.shape,eng.device
    signature=eng.signature()
    fresh=Engine(shape,device,rectangular_fold=eng.rectangular_fold)
    fresh.load(saved["model"])
    diff=float((old_logits-fresh.logits(fixed)).abs().max())
    if diff!=0.: raise RuntimeError(f"logit reload mismatch: {diff}")
    if fresh.signature()!=signature: raise RuntimeError("state reload mismatch")
    if rank()==0:
        stream=Tumbler(manifest,eng.shape["ctx"],capacity=eng.shape["capacity"],state=saved["stream"])
    restore_rng(saved["rng"][rank()])
    return fresh,stream,diff


def bounded_heldout(manifest, tokens_per_domain=EVAL_TOKENS_PER_DOMAIN):
    """Freeze a bounded document-prefix sample in manifest order, no RNG or training data.

    Count only predictable bytes (exclude each document's first byte). Truncate
    the last document exactly at the budget, retaining its predecessor/history.
    Fail closed on a short domain instead of silently changing denominators.
    """
    if tokens_per_domain <= 0:
        raise ValueError("evaluation budget must be positive")
    p=Path(manifest); meta=json.loads(p.read_text())
    result={}
    for key in DOMAINS:
        remaining=tokens_per_domain
        docs=[]
        for entry in meta["held"][key]:
            if not remaining: break
            with (p.parent/entry["path"]).open(encoding="utf-8") as f:
                for line in f:
                    data=json.loads(line).encode("utf-8")
                    n=min(remaining,max(0,len(data)-1))
                    if not n: continue
                    docs.append((hashlib.sha256(data).hexdigest(),data[:n+1]))
                    remaining-=n
                    if not remaining: break
        if remaining:
            raise RuntimeError(f"heldout {key} has only {tokens_per_domain-remaining} of {tokens_per_domain} required target tokens")
        result[key]=docs
    return result


@torch.no_grad()
def evaluate(eng, manifest, tokens_per_domain=EVAL_TOKENS_PER_DOMAIN):
    subset=bounded_heldout(manifest,tokens_per_domain)
    # One rank only; paired target blocks identical by construction. No crossing
    # document edges. First byte unscored. Histories as long as each window permits.
    def score(data, start,end,window):
        left=max(0,end-1-window)
        if left>=start: raise ValueError("target block longer than scoring window")
        xs=torch.as_tensor(list(data[left:end-1]),device=eng.device,dtype=torch.long)[None,:]
        ys=torch.as_tensor(list(data[start:end]),device=eng.device,dtype=torch.long)
        logits=eng.model(xs)[0,start-left-1:]
        return float(F.cross_entropy(logits,ys,reduction="sum"))/math.log(2.)
    res={}
    total_bits=0.; total_bytes=0; paired=[]; edu_window_bits=0.; edu_window_bytes=0
    was_training=eng.model.training
    eng.model.eval()
    try:
        for key in DOMAINS:
            total=short=0.; denom=0
            for doc_hash,data in subset[key]:
                a=b=0.; n=len(data)-1
                for start in range(1,len(data),min(128,eng.shape["ctx"]//2)):
                    end=min(len(data),start+min(128,eng.shape["ctx"]//2))
                    a+=score(data,start,end,eng.shape["ctx"])
                    b+=score(data,start,end,min(512,eng.shape["ctx"]//2 if eng.shape["ctx"]<512 else 512))
                if key=="language":
                    w=min(512,eng.shape["ctx"])
                    for start in range(1,len(data),w):
                        end=min(len(data),start+w)
                        edu_window_bits+=score(data,start,end,w)
                        edu_window_bytes+=end-start
                paired.append(dict(domain=key,document_sha256=doc_hash,
                                   bytes=n,long_bpb=a/n,short_bpb=b/n,difference=(b-a)/n))
                total+=a; short+=b; denom+=n
            res[key]=dict(bits=total,bytes=denom,bpb=total/denom,
                          loss_nats=total*math.log(2.)/denom,short_bpb=short/denom)
            total_bits+=total; total_bytes+=denom
    finally:
        eng.model.train(was_training)
    return dict(domains=res,pooled_bpb=total_bits/total_bytes,
                tokens_per_domain=tokens_per_domain,subset_policy="manifest-order-prefix-v1",paired=paired,
                val_edu_512_nonoverlap=dict(bits=edu_window_bits,bytes=edu_window_bytes,
                                            bpb=edu_window_bits/edu_window_bytes,window=min(512,eng.shape["ctx"])))


def read_journal(path):
    """Recover complete records; discard only a torn, owned last line."""
    if not path.exists(): return {}
    data=path.read_bytes()
    if data and not data.endswith(b"\n"):
        end=data.rfind(b"\n")+1
        with path.open("r+b") as f:
            f.truncate(end); f.flush(); os.fsync(f.fileno())
        data=data[:end]
    previous={}
    for line in data.splitlines():
        r=json.loads(line)
        if "batch_sha256" in r:
            previous[r["step"]]={k:v for k,v in r.items() if k not in ("seconds","replayed")}
    return previous


def journal(path,record,previous=None):
    if rank()==0:
        if previous and "batch_sha256" in record and record["step"] in previous:
            comparable={k:v for k,v in record.items() if k not in ("seconds","replayed")}
            if comparable!=previous[record["step"]]:
                raise RuntimeError("journal replay mismatch at step "+str(record["step"]))
            record["replayed"]=True
        with path.open("a") as f:
            f.write(json.dumps(record,sort_keys=True)+"\n"); f.flush(); os.fsync(f.fileno())


def upload_checkpoint(out,tag,repo):
    from huggingface_hub import HfApi, CommitOperationAdd
    api=HfApi()
    # Publish pointer, payload, and journal in one remote commit.
    # Destination must be chosen by owner; no auto-creation or public upload.
    info=api.repo_info(repo_id=repo,repo_type="model")
    if not info.private: raise RuntimeError("checkpoint destination must be private")
    pointer=out/(tag+".json")
    payload=out/json.loads(pointer.read_text())["path"]
    files=(payload,pointer,out/"journal.jsonl")
    if tag=="final":
        files+=(out/"inference.pt",out/"inference.json")
    api.create_commit(repo_id=repo,repo_type="model",commit_message=f"checkpoint {tag}",
                      operations=[CommitOperationAdd(path_in_repo="bivote340/"+(tag+"-journal.jsonl" if p.name=="journal.jsonl" else p.name),
                                                     path_or_fileobj=str(p)) for p in files])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode",choices=("smoke","pilot","full"),required=True)
    ap.add_argument("--manifest",required=True); ap.add_argument("--out",required=True)
    ap.add_argument("--rectangular-fold",action="store_true",help="experimental fixed-point NS-3 for nonsquare evidence only")
    ap.add_argument("--resume",default=None); ap.add_argument("--checkpoint-repo")
    ap.add_argument("--durable-out",action="store_true",
                    help="confirm --out is on persistent storage (e.g. mounted Google Drive)")
    ap.add_argument("--pilot-steps",type=int,default=30); ap.add_argument("--warmup",type=int,default=10)
    ap.add_argument("--session-hours",type=float,default=12.)
    ap.add_argument("--run-minutes",type=float,default=700.,help="full only: save and stop before session deadline")
    a=ap.parse_args()
    if a.mode=="full" and not (a.checkpoint_repo or a.durable_out):
        ap.error("full needs an off-notebook checkpoint repository or --durable-out on persistent storage")
    if a.mode=="pilot" and not (14<=a.pilot_steps<=100 and 0<=a.warmup<=a.pilot_steps-4): ap.error("bounded pilot must be 14..100 steps")
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if not a.resume and (out/"journal.jsonl").exists(): ap.error("fresh run needs new output directory")
    shape=SMALL if a.mode=="smoke" else REAL
    size=int(os.environ.get("WORLD_SIZE","1"))
    local_rank=int(os.environ.get("LOCAL_RANK","0"))
    if a.mode!="smoke":
        if size not in (1,2) or not torch.cuda.is_available():
            ap.error("production requires one or two CUDA ranks")
        if not 0<=local_rank<torch.cuda.device_count() or "T4" not in torch.cuda.get_device_name(local_rank):
            ap.error("pilot/full config expects T4")
        if size==1: torch.cuda.set_device(local_rank)
    if size>1:
        backend="nccl" if torch.cuda.is_available() else "gloo"
        if backend=="nccl": torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group(backend)
    dev=torch.device("cuda",torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    random.seed(0); np.random.seed(0)
    meta=json.loads(Path(a.manifest).read_text())
    if bool(meta.get("fixture"))!=(a.mode=="smoke"): raise RuntimeError("fixture may only run smoke")
    if a.mode!="smoke":
        from .stage import validate
        validate(meta)
    stream=Tumbler(a.manifest,shape["ctx"],capacity=shape["capacity"]) if rank()==0 else None
    if rank()==0:
        stream.verify_files()
        # Fail before training if the frozen held split cannot support the budget.
        bounded_heldout(a.manifest,SMOKE_EVAL_TOKENS_PER_DOMAIN if a.mode=="smoke" else EVAL_TOKENS_PER_DOMAIN)
    probe=aggregation_probe(dev)
    if rank()==0: print("AGGREGATION_PROBE",json.dumps(probe),flush=True)
    eng=Engine(shape,dev,rectangular_fold=a.rectangular_fold)
    # A fixed heldout byte batch, padded only if very short; no training data.
    first=Path(a.manifest).parent/meta["held"]["language"][0]["path"]
    raw=json.loads(first.open().readline()).encode()
    fixed=np.array(list(raw[:shape["ctx"]]),dtype=np.uint8)[None,:]
    previous=read_journal(out/"journal.jsonl") if rank()==0 and a.resume else {}
    if a.resume:
        if a.resume=="auto":
            tags=[p for p in out.glob("*.json") if p.stem in ("rolling","final","step10") or p.stem.startswith("step-")]
            if not tags: raise RuntimeError("no checkpoint pointers")
            a.resume=max(tags,key=lambda p:json.loads(p.read_text())["step"]).stem
        val=read_checkpoint(out,a.resume)
        if (val["model"].get("evidence_path")=="rectangular-fold") != a.rectangular_fold:
            raise RuntimeError("resume evidence path mismatch; use the original --rectangular-fold setting")
        eng.load(val["model"])
        if rank()==0: stream=Tumbler(a.manifest,shape["ctx"],capacity=shape["capacity"],state=val["stream"])
        restore_rng(val["rng"][rank()])
        journal(out/"journal.jsonl",dict(event="resume",step=eng.step_n))
    if rank()==0: print("RECIPE",json.dumps(RECIPE), "PARAMS",eng.params(),flush=True)
    if a.rectangular_fold and rank()==0: print("EVIDENCE_PATH rectangular-fold",flush=True)
    stop=16 if a.mode=="smoke" else a.pilot_steps if a.mode=="pilot" else RECIPE["total_steps"]
    t0=last_save=time.monotonic(); timing=[]; reload_times=[]; save_times=[]; proof_seconds=0.
    due=10
    while eng.step_n<stop:
        if a.mode=="full" and time.monotonic()-t0>=a.run_minutes*60:
            break  # save the current rolling checkpoint before scoring below
        sync(); ts=time.monotonic()
        batch,labels=broadcast_batch(stream,dev,shape["ctx"])
        rec=eng.step(batch); sync()
        rec["seconds"]=time.monotonic()-ts; rec["domains"]=dict(Counter(labels)) if labels else {}
        journal(out/"journal.jsonl",rec,previous)
        if eng.step_n>a.warmup: timing.append(time.monotonic()-ts)
        if eng.step_n==due:
            sig=gather(eng.signature())
            if any(s!=sig[0] for s in sig): raise RuntimeError("rank divergence")
            sync(); ts=time.monotonic(); save(eng,stream,out,"step10")
            save_times.append(time.monotonic()-ts)
            proof_start=time.monotonic()
            saved=read_checkpoint(out,"step10")
            old_logits=eng.logits(fixed)
            proof=[]
            for _ in range(3):
                batch,_=broadcast_batch(stream,dev,shape["ctx"])
                rec=eng.step(batch); proof.append((rec,eng.signature()))
            # Now discard uninterrupted model and instantiate a fresh one.
            del eng
            if dev.type=="cuda": torch.cuda.empty_cache()
            te=time.monotonic()
            eng=Engine(shape,dev,rectangular_fold=a.rectangular_fold); eng.load(saved["model"]); restore_rng(saved["rng"][rank()])
            diff=float((old_logits-eng.logits(fixed)).abs().max())
            if diff!=0.: raise RuntimeError(f"step10 logit mismatch: {diff}")
            sync(); reload_times.append(time.monotonic()-te)
            if rank()==0: print("STEP10 exact logits",diff,flush=True)
            if rank()==0: stream=Tumbler(a.manifest,shape["ctx"],capacity=shape["capacity"],state=saved["stream"])
            for expected,sig in proof:
                batch,labels=broadcast_batch(stream,dev,shape["ctx"])
                rec=eng.step(batch)
                if rec!=expected or eng.signature()!=sig: raise RuntimeError("continuation mismatch")
                rec["domains"]=dict(Counter(labels)) if labels else {}
                journal(out/"journal.jsonl",rec,previous)
            proof_seconds=time.monotonic()-proof_start
            if rank()==0: print("CONTINUATION exact (3 steps)",flush=True)
        milestone=eng.step_n in MILESTONES
        if eng.step_n%500==0 or time.monotonic()-last_save>=1800 or milestone:
            tag=f"step-{eng.step_n}" if milestone else "rolling"
            save(eng,stream,out,tag)
            if rank()==0 and milestone and a.checkpoint_repo: upload_checkpoint(out,tag,a.checkpoint_repo)
            sync(); last_save=time.monotonic()
    # Persist the requested final weights BEFORE reload or evaluation can fail.
    # A time-budget exit is resumable rolling state, not a completed full run.
    tag="final" if eng.step_n==stop else "rolling"
    sync(); ts=time.monotonic(); save(eng,stream,out,tag)
    if rank()==0:
        artifact=out/("inference.pt" if tag=="final" else "inference-rolling.pt")
        h=atomic_torch(artifact,eng.inference())
        atomic_bytes(artifact.with_suffix(".json"),json.dumps(dict(path=artifact.name,sha256=h,step=eng.step_n)).encode())
        if a.mode=="full" and a.checkpoint_repo: upload_checkpoint(out,tag,a.checkpoint_repo)
    sync(); save_times.append(time.monotonic()-ts)
    tr=time.monotonic()
    eng,stream,diff=reload(eng,stream,out,tag,a.manifest,fixed)
    sync(); reload_times.append(time.monotonic()-tr)
    sync(); ts=time.monotonic()
    ev=evaluate(eng,a.manifest,SMOKE_EVAL_TOKENS_PER_DOMAIN if a.mode=="smoke" else EVAL_TOKENS_PER_DOMAIN) if rank()==0 else None
    sync(); eval_s=time.monotonic()-ts
    if rank()==0:
        ev["step"]=eng.step_n
        atomic_bytes(out/"evaluation.json",json.dumps(ev).encode())
    peaks=gather(torch.cuda.max_memory_allocated() if dev.type=="cuda" else None)
    reserved=gather(torch.cuda.max_memory_reserved() if dev.type=="cuda" else None)
    if rank()==0:
        s=sum(timing)/len(timing) if timing else None
        result=dict(mode=a.mode,aggregation_probe=probe,completed_requested_steps=eng.step_n==stop,step=eng.step_n,tokens=eng.tokens,params=eng.params(),
                    artifact_path=artifact.name,artifact_bytes=artifact.stat().st_size,artifact_sha256=h,
                    evaluation={k:ev[k] for k in ("tokens_per_domain","subset_policy","domains","pooled_bpb")},
                    margin_gate=True,flips=eng.trainer.flips,final_logit_diff=diff,
                    stream_counts=stream.count,stream_shares={k:stream.count[k]/(12*max(1,eng.step_n)) for k in DOMAINS},
                    rounding_marginals={k:stream.extra[k]/max(1,eng.step_n) for k in DOMAINS},
                    crypto_counts=stream.crypto_draws,filter=meta["filter"],
                    seconds_per_step=s,tokens_per_second=12*shape["ctx"]/s if s else None,
                    peak_allocated_bytes=peaks,peak_reserved_bytes=reserved,eval_seconds=eval_s,save_seconds=save_times,reload_seconds=reload_times,continuation_proof_seconds=proof_seconds,
                    measured_step_count=len(timing),wall_seconds=time.monotonic()-t0)
        if s and a.mode=="pilot" and eng.step_n==stop:
            saves=math.ceil(16384/min(500,max(1,math.ceil(1800/s))))+len(MILESTONES)
            hours=(16384*s+saves*save_times[-1]+reload_times[-1]+proof_seconds+eval_s)/3600
            result.update(implied_hours=hours,implied_sessions=math.ceil(hours/a.session_hours),
                          implied_save_count=saves,session_hours_assumption=a.session_hours,
                          overhead_excludes_corpus_preparation_and_offsite_upload=True)
        if a.rectangular_fold: result["evidence_path"]="rectangular-fold"
        atomic_bytes(out/"report.json",json.dumps(result,indent=2).encode())
        print("REPORT",json.dumps(result),flush=True)
    if dist.is_initialized(): dist.destroy_process_group()


if __name__=="__main__":
    main()
