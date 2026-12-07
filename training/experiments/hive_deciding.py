"""Opt-in paired micro-hive experiment. Nothing imports this on the growth path."""
from __future__ import annotations

import argparse
import copy
from itertools import combinations
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics

import numpy as np
import torch
import torch.nn.functional as F

from . import micro_lab as lab, micro_grammar as grammar
from .micro_lab_readability import group_rates, ChannelSummary, fit_linear_probe
from .micro_lab_crosstest import lock_threshold

TASKS = tuple(lab.TASKS)
ALL = TASKS + ('grammar',)
FAST_DISPATCH_CONFIDENCE_MIN = fast_dispatch_confidence_min = .85
ROUTER_BIRTH_ERROR_MAX = router_birth_error_max = .15
HELD_SEED, HELD_N = 777000, 4096
BATCH, GAMMA, TAU = 256, .98, 64
SEEDS = (101, 102, 103)
DEPTH_CAP = 3
REPLAY_N = 500
# Conservative allowance for the small projected parent-router birth,
# inside (not in addition to) the existing .02-unit router reserve.
SUBSUMES_FLOP_CAP = 200_000_000
SUBSUMES_ANCHOR_DROP_MAX = 2.0


def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False)); os.replace(temp, path)


def atomic_save(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    torch.save(obj, temp); os.replace(temp, path)


def example(task, rng):
    if task == 'grammar':
        row = grammar.generate(rng)
        return row.prompt, row.answer, row.agreement_critical
    p, a = lab.mix_mul_example(rng) if task == 'mul' else lab.gen_example(task, rng)
    return lab.mix_prompt(task, p), a, False


def strip(p):
    return p[1:] if p and ord(p[0]) in range(1, 6) else p


def bucket(p):
    # Independent of family marker and target, including ambiguous arithmetic.
    return int.from_bytes(hashlib.sha256(strip(p).encode()).digest()[:8], 'big') % 10


@dataclass(frozen=True)
class Row:
    family: str
    prompt: str
    answer: str
    critical: bool = False


def panel(split, n, *, families=ALL):
    bins = {'cal': {0, 1}, 'anchor': {2}, 'fresh': {3}, 'test': set(range(4, 10))}[split]
    out = []
    for task in families:
        rng = random.Random(HELD_SEED + {'cal': 1, 'anchor': 2, 'fresh': 3, 'test': 0}[split])
        if task == 'mul':
            items = [(lab.mix_prompt(task, f'{a}*{b}'), str(a*b), False) for a in range(100) for b in range(10)]
            rng.shuffle(items)
            out.extend(Row(task, p, a, c) for p,a,c in [v for v in items if bucket(v[0]) in bins][:n])
            continue
        seen = set(); count = 0
        while count < n:
            p,a,c = example(task, rng)
            if bucket(p) not in bins or p in seen: continue
            seen.add(p); out.append(Row(task,p,a,c)); count += 1
    return out


def stressed(rows):
    # Two equally weighted views: marker deletion and neutral arithmetic with
    # shared operands (test partition only). No family labels enter dispatch.
    result = [Row(r.family, strip(r.prompt), r.answer, r.critical) for r in rows]
    pairs = [(a,b) for a in range(100) for b in range(min(a,9)+1) if bucket(f'{a}|{b}') >= 4]
    rng = random.Random(HELD_SEED); rng.shuffle(pairs)
    n = min(len(pairs), sum(r.family == 'mul' for r in rows))
    for a,b in pairs[:n]:
        for task, answer in [('add',a+b),('sub',a-b),('mul',a*b)]:
            result.append(Row(task,f'{a}|{b}',str(answer)))
    return result


def stream(task, rng, overlap=(), fraction=0, replay=None):
    if task == 'mix5':
        fs = [t for t,c in lab.MIX_COUNTS.items() for _ in range(c)]; rng.shuffle(fs)
        return [(t,*example(t,rng)) for t in fs]
    if task in ('adapt','child'):
        # Exactly half new-family examples and half stored old prompts.
        rows = [('grammar', *example('grammar',rng)) for _ in range(BATCH//2)]
        rows += [(r.family,r.prompt,r.answer,r.critical) for r in rng.choices(replay,k=BATCH//2)]
        rng.shuffle(rows); return rows
    k = round(BATCH * fraction) if overlap else 0
    fs = [task]*(BATCH-k) + [overlap[i%len(overlap)] for i in range(k)]; rng.shuffle(fs)
    return [(t,*example(t,rng)) for t in fs]


def batch(rows, device, router=None):
    if router is not None:
        # Prompt-only, masked gather at last real token. No answer or class ID
        # is embedded into the model's inputs (ordinary benchmark markers remain).
        seqs = [lab.enc(p+'=') for _,p,_,_ in rows]
        x = torch.zeros(len(rows), max(map(len,seqs)), dtype=torch.long)
        for i,s in enumerate(seqs): x[i,:len(s)] = torch.tensor(s)
        labels = [int(t=='grammar') if router=='child' else TASKS.index(t) for t,_,_,_ in rows]
        return x.to(device), torch.tensor(labels,device=device), torch.tensor([len(s)-1 for s in seqs],device=device)
    seqs = [lab.enc(p+'='+a)+[lab.NL] for _,p,a,_ in rows]
    x = torch.zeros(len(rows),max(map(len,seqs))-1,dtype=torch.long); y = torch.full_like(x,-100)
    for i,((_,p,_,_),s) in enumerate(zip(rows,seqs)):
        x[i,:len(s)-1] = torch.tensor(s[:-1]); y[i,len(p):len(s)-1] = torch.tensor(s[len(p)+1:])
    return x.to(device), y.to(device), None


def update(model, tr, rows, device, router=None):
    x,y,last = batch(rows,device,router); tr.begin(); logits = model(x)
    if router:
        loss = F.cross_entropy(logits[torch.arange(len(rows),device=device),last,:2 if router=='child' else 5],y)
    else: loss = lab._answer_loss(logits,y)
    if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss; no threshold sweep authorized beyond cap')
    loss.backward(); tr.finish(model, done=(tr.step_n+1)/tr.total)
    return float(loss.detach())


def new_model(dim, seed, total, device):
    torch.manual_seed(seed); model = lab.Tiny(d=dim).to(device)
    return model, lab.BiVote(model, gamma=GAMMA, tau=TAU, total_steps=total, ortho=True, seed=seed)


def restore(path, model, tr, rng, device):
    state = torch.load(path,map_location=device,weights_only=True)
    # RNG states are byte tensors on CPU even when their generator is CUDA.
    state['torch_rng'] = state['torch_rng'].cpu()
    for opt_state in state['optimizer']['state'].values():
        if isinstance(opt_state.get('step'),torch.Tensor): opt_state['step']=opt_state['step'].cpu()
    state['trainer_rng'] = {k:v.cpu() for k,v in state['trainer_rng'].items()}
    lab._restore_cell(state,model,tr,rng,state['config']); return state


def train(out, name, task, dim, seed, total, device, *, initial=None, start_at=0,
          stop_at=None, overlap=(), fraction=0, replay=None, router=None, marks=()):
    """Atomic per-stage checkpoints with exact optimizer, counter and data RNG."""
    end = total if stop_at is None else stop_at
    config = dict(name=name, task=task, dim=dim, seed=seed, total=total, overlap=list(overlap),
                  fraction=fraction, router=router, start_at=start_at, end=end,
                  replay_sha256=hashlib.sha256(repr(replay).encode()).hexdigest() if replay else None)
    path = out/f'{name}.pt'; model,tr = new_model(dim,seed,total,device); rng=random.Random(seed)
    start = start_at; loss = None
    if path.exists():
        state=restore(path,model,tr,rng,device)
        if state['config'] != config: raise ValueError(f'Checkpoint config mismatch: {path}')
        start=state['step']; loss=state['history']['loss']
    elif initial:
        state=restore(initial,model,tr,rng,device)
        if start_at != state['step']: raise ValueError('initial step mismatch')
        # Keep counter/optimizer state. Incremental adaptation changes only the schedule horizon.
    def save(target, step):
        atomic_save(target,lab._cell_state(model,tr,rng,config,step,dict(loss=loss)))
    for step in range(start+1,end+1):
        rows=stream(task,rng,overlap,fraction,replay)
        loss=update(model,tr,rows,device,router)
        if step in marks: save(out/f'{name}-{step}.pt',step)
        if step % 100 == 0 or step==end: save(path,step)
    print(f'{name}: {end} steps loss={loss}',flush=True)
    model.zero_grad(set_to_none=True); model.eval(); return model, path


def load_model(path, dim, device):
    model=lab.Tiny(d=dim).to(device)
    state=torch.load(path,map_location=device,weights_only=True)
    model.load_state_dict(state['model']); model.eval(); return model


def hardware(device):
    import platform
    return {'device':str(device),'torch':str(torch.__version__),'cuda':torch.version.cuda,
            'name':torch.cuda.get_device_name(device) if device.type=='cuda' else platform.machine()}

def profile(device):
    """Profile exact batch-256 forward/backward/NS3/optimizer steps. Torch's
    FLOP counter covers matmul/linear and some pointwise ops, not every kernel."""
    values={}; rng=random.Random(882101); batches=[stream('mix5',rng) for _ in range(3)]
    replay=[Row(*r) for r in batches[0]]
    adapt_batches=[stream('adapt',rng,replay=replay) for _ in range(3)]
    grammar_batches=[stream('grammar',rng) for _ in range(3)]
    for name,d,router,items in [('32',32,'root',batches),('64',64,None,batches),('160',160,None,batches),
                                ('child32',32,'child',adapt_batches),('grammar64',64,None,grammar_batches),('adapt160',160,None,adapt_batches)]:
        model,tr=new_model(d,101,10000,device); measurements=[]; widths=[]
        for rows in items:
            widths.append(batch(rows,device,router)[0].shape[1])
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as p:
                update(model,tr,rows,device,router)
                if device.type=='cuda': torch.cuda.synchronize()
            measurements.append(sum(e.flops for e in p.key_averages()))
        if not min(measurements): raise RuntimeError('FLOP profiler produced zero')
        values[name]={'steps_flops':measurements,'mean_step_flops':statistics.mean(measurements),'widths':widths}
    ratio=values['160']['mean_step_flops']/values['64']['mean_step_flops']
    rr=values['32']['mean_step_flops']/values['64']['mean_step_flops']
    # B1 matches C's gross body + root-router training budget, including G0.
    gross=6*1900+500*rr
    return dict(torch=torch.__version__,device=str(device),hardware=hardware(device),batch=BATCH,gamma=GAMMA,tau=TAU,
                measurements=values,ratio_160_to_64=ratio,ratio_router_to_64=rr,
                ratio_child_to_64=values['child32']['mean_step_flops']/values['64']['mean_step_flops'],
                ratio_grammar_to_64=values['grammar64']['mean_step_flops']/values['64']['mean_step_flops'],
                ratio_adapt_to_64=values['adapt160']['mean_step_flops']/values['64']['mean_step_flops'],
                b1_steps=math.floor(gross/ratio),a_matched_steps=math.floor(10000/ratio),
                b1_target_64_steps=gross,flop_convention='torch profiler attributed arithmetic FLOPs; excludes unsupported operators and calibration fitting')


def fwd_cost(dim,t):
    # FLOPs for 3 blocks and tied vocabulary head, matmul convention 2/MAC.
    return 2*(3*(12*t*dim*dim+2*t*t*dim)+t*dim*lab.VOCAB)


@torch.no_grad()
def solve(model,prompts, *, decode=True, activity=False, classes=None):
    """Batched length buckets; actual charged forwards, no teacher forcing.
    Activity is read during the first answer forward; no extra specialist pass."""
    n=len(prompts); answers=['']*n; costs=np.zeros(n); features=np.zeros((n,120)); probs=np.zeros((n,classes or 1))
    buckets=defaultdict(list); device=next(model.parameters()).device
    for i,p in enumerate(prompts): buckets[len(p)].append(i)
    captured={}; handles=[]
    if activity:
        for i,b in enumerate(model.blocks):
            def hook(_m,args,i=i): captured[i]=group_rates(args[0]).cpu()
            handles.append(b.fc2.register_forward_pre_hook(hook))
    try:
        for ids0 in buckets.values():
            for start in range(0,len(ids0),128):
                ids=ids0[start:start+128]; cur=torch.tensor([lab.enc(prompts[i]+'=') for i in ids],device=device)
                logits=model(cur)[:,-1]; costs[ids]+=fwd_cost(model.d,cur.shape[1]);
                if activity:
                    rates=torch.stack([captured[j] for j in range(3)],dim=2); summary=ChannelSummary(); summary.reset(len(ids),3)
                    for token in rates.unbind(dim=1): summary.update(token)
                    features[ids]=summary.features()[0].numpy()
                if classes: probs[ids]=logits[:,:classes].cpu().numpy()
                if not decode: continue
                # Remove hooks after prefill for this batch by ignoring subsequent capture.
                live=list(ids); seq=[[] for _ in ids]; slot=list(range(len(ids)))
                for step in range(14):
                    nxt=logits.argmax(-1).cpu().tolist(); keep=[]
                    for j,t in enumerate(nxt):
                        if t!=lab.NL: seq[slot[j]].append(t); keep.append(j)
                    if step==13 or not keep: break
                    cur=torch.cat([cur[keep],torch.tensor([nxt[j] for j in keep],device=device)[:,None]],1)
                    slot=[slot[j] for j in keep]; live=[ids[j] for j in slot]
                    logits=model(cur)[:,-1]; costs[live]+=fwd_cost(model.d,cur.shape[1])
                for i,s in zip(ids,seq): answers[i]=bytes(s).decode('ascii','replace')
    finally:
        for handle in handles: handle.remove()
    return answers,features,probs,costs


def flags(model, rows):
    ans,_,_,cost=solve(model,[r.prompt for r in rows]); return np.array([a==r.answer for a,r in zip(ans,rows)]),cost


def probe_fit(model, family, rows):
    prompts=[r.prompt for r in rows]; ans,feat,_,_=solve(model,prompts,activity=True)
    correct=np.array([a==r.answer for a,r in zip(ans,rows)]); anchor=np.array([r.family==family for r in rows])
    # Deliberate misroutes are positives independent of lucky correct answers.
    y=(~anchor | ~correct).astype(int)
    # Underfit smoke cells may have no correct anchors; still fit a task
    # rejection probe rather than an all-positive classifier.
    if not (anchor & correct).any(): y=(~anchor).astype(int)
    fit=fit_linear_probe(feat,y,np.arange(len(y)),2); scores=fit(feat)[:,1]
    # Existing threshold code caps false flags among correct anchor answers.
    threshold=lock_threshold(scores,anchor & correct if (anchor & correct).any() else anchor)
    return fit,threshold,dict(threshold=threshold,positives=int(y.sum()),deliberate_misroutes=int((~anchor).sum()),
                              anchor_n=int(anchor.sum()),anchor_flags=int(((scores>threshold)&anchor).sum()),
                              flags=int((scores>threshold).sum()),n=len(y),correct_anchor_n=int((anchor&correct).sum()))


def thaw_probe(state):
    @torch.no_grad()
    def predict(features):
        x=(torch.from_numpy(features).double()-state['mean'])/state['std']
        return (x@state['weight']+state['bias']).softmax(-1).numpy()
    predict.frozen_state=state
    return predict

def softmax(x):
    z=np.exp(x-x.max(axis=1,keepdims=True)); return z/z.sum(axis=1,keepdims=True)


def temperature(logits,labels):
    return min((.25,.5,.75,1.,1.5,2.,3.,4.),key=lambda t:-np.log(softmax(logits/t)[np.arange(len(labels)),labels].clip(1e-20)).mean())


class Index:
    """Append-only snapshots. Projector is frozen, and snapshots are immutable
    values; selecting an earlier version never edits the active dispatch table."""
    def __init__(self, seed):
        self.projector=np.random.default_rng(seed).choice([-1.,1.],size=(256,32))/math.sqrt(32)
        self.projector.flags.writeable=False; self.versions=[tuple((t,1) for t in TASKS)]
        self.active=0; self.incubating=False; self.coordinates={}; self.parents=[()]
    def coordinate(self,prompts):
        return np.array([np.bincount(list(p.encode()),minlength=256) for p in prompts])@self.projector
    def birth(self, family, certified, verified, anchors=()):
        if self.incubating: raise RuntimeError('only one incubation slot')
        self.incubating=True
        try:
            if not certified or not verified: return False
            leaves=self.versions[self.active]+((family,2),)
            if max(d for _,d in leaves)>DEPTH_CAP or len(set(t for t,_ in leaves))!=len(leaves): raise ValueError('invalid index')
            if anchors:
                center=self.coordinate(anchors).mean(axis=0); center.flags.writeable=False
                self.coordinates[family]=center
            self.versions.append(leaves); self.parents.append(self.parents[self.active]); self.active=len(self.versions)-1; return True
        finally: self.incubating=False
    def rollback(self, version):
        if not 0<=version<len(self.versions): raise ValueError('invalid version')
        self.active=version
    def subsumes(self, leaves, remeasure, replay, *, parent=None, certify=lambda: True):
        """Publish one immutable hierarchy snapshot only after *all* checks.

        The active index remains unchanged during callbacks; a staged Hive
        runs the candidate routing separately. Do not short-circuit audits.
        """
        candidate=tuple(leaves); old=self.versions[self.active]
        if tuple(t for t,_ in candidate)!=tuple(t for t,_ in old) or any(not 1<=d<=DEPTH_CAP for _,d in candidate): return False
        affected=[t for t,d in candidate if (t,d) not in old]
        groups=self.parents[self.active]
        if parent is not None:
            name,children=parent; children=tuple(children)
            if len(children)!=2 or set(children)!=set(affected) or any(t in c for _,c in groups for t in children): return False
            if any(dict(candidate)[t]!=dict(old)[t]+1 for t in children): return False
            groups=groups+((name,children),)
        checks=[bool(remeasure(t)) for t in affected]+[bool(replay(t,candidate)) for t in affected]
        checks.append(bool(certify()))
        if not affected or not all(checks): return False
        self.versions.append(candidate); self.parents.append(groups); self.active=len(self.versions)-1; return True

    def staged(self):
        """Private copy; neither append nor coordinate writes touch live index."""
        shadow=copy.copy(self); shadow.versions=list(self.versions); shadow.parents=list(self.parents); shadow.coordinates=dict(self.coordinates)
        return shadow


def inverse_valid(family,p,a):
    """Check candidate against its proposed family, never gold family/answer.
    An ambiguous neutral expression may validate two distinct answers."""
    p=strip(p)
    try:
        if family in ('add','sub','mul'):
            x,y=map(int,p.split('|')); z=int(a)
            return (z-y==x if family=='add' else z+y==x if family=='sub' else z==x*y if y==0 else z%y==0 and z//y==x)
        if family=='copyrev': return a==p[2:] if p.startswith('C:') else a[::-1]==p[2:] if p.startswith('R:') else False
        if family=='logic':
            if p.startswith('P'): return int(a)==p[1:].count('1')%2
            for op,fn in [('&',lambda x,y:x&y),('|',lambda x,y:x|y),('^',lambda x,y:x^y)]:
                if op in p:
                    x,y=p.split(op); return len(a)==6 and int(a,2)==fn(int(x,2),int(y,2))
    except (ValueError,TypeError): pass
    return False


class Hive:
    def __init__(self,cells,g0,root,cal,seed, frozen=None):
        self.cells=cells; self.g0=g0; self.root=root; self.index=Index(seed); self.child=None; self.novelty=[]; self.parent_routers={}
        rows=cal+[Row(r.family,strip(r.prompt),r.answer,r.critical) for r in cal]
        self.probes={}; self.calibration={}
        for t in TASKS:
            center=self.index.coordinate([r.prompt for r in cal if r.family==t]).mean(axis=0)
            center.flags.writeable=False; self.index.coordinates[t]=center
        if frozen is not None:
            self.probes={t:(thaw_probe(v['state']),v['threshold']) for t,v in frozen['probes'].items()}
            self.scout=thaw_probe(frozen['scout']); self.temp=frozen['temp']; self.calibration=frozen['calibration']; return
        for t,model in cells.items():
            fit,thr,record=probe_fit(model,t,rows); self.probes[t]=(fit,thr); self.calibration[t]=record
        p=[r.prompt for r in rows]; _,feat,_,_=solve(g0,p,decode=False,activity=True)
        labels=np.array([TASKS.index(r.family) for r in rows]); self.scout=fit_linear_probe(feat,labels,np.arange(len(rows)),5)
        _,_,logits,_=solve(root,p,decode=False,classes=5); self.temp=temperature(logits,labels)
        self.calibration['root_temperature']=self.temp
    def frozen(self):
        return dict(probes={t:dict(state=f.frozen_state,threshold=th) for t,(f,th) in self.probes.items()},scout=self.scout.frozen_state,temp=self.temp,calibration=self.calibration)
    def route(self,prompts):
        # Only prompts enter this method. No label/answer parameter exists.
        n=len(prompts); p=list(prompts); _,_,logits,cost=solve(self.root,p,decode=False,classes=5)
        parts={'root':float(cost.sum()),'G0_scout':0.,'specialist':0.,'runner_up':0.,'G0_witness':0.,'child':0.,'probe_matmul':0.}
        if self.index.parents[self.index.active]: parts['subsumes_parent']=0.
        prob=softmax(logits/self.temp); order=np.argsort(-prob,axis=1); first=order[:,0].copy(); second=order[:,1].copy()
        low=np.flatnonzero(prob.max(axis=1)<fast_dispatch_confidence_min); trace=[['root'] for _ in p]
        if len(low):
            _,feat,_,c=solve(self.g0,[p[i] for i in low],decode=False,activity=True); cost[low]+=c+2*120*5; parts['G0_scout']+=float(c.sum()); parts['probe_matmul']+=len(low)*2*120*5
            rank=np.argsort(-self.scout(feat),axis=1); first[low]=rank[:,0]; second[low]=rank[:,1]; order[low]=rank
            for i in low: trace[i].append('G0:scout')
        if self.child is not None and ('grammar',2) in self.index.versions[self.index.active]:
            _,_,l,c=solve(self.child,p,decode=False,classes=2); cost+=c; parts['child']+=float(c.sum())
            new=softmax(l/self.child_temp)[:,1]>=.5; second[new]=first[new]; first[new]=5
            for i in range(n): trace[i].append('child:new' if new[i] else 'child:old')
        table=[t for t,_ in self.index.versions[self.index.active]]
        chosen=[table[i] for i in first]; runner=[table[i] for i in second]
        # The frozen root still produces its original slots. Only the active
        # index can map two slots into a parent which genuinely re-ranks or
        # rejects the child routes. Both primary and runner-up traverse it.
        for parent,leaves in self.index.parents[self.index.active]:
            ids=[i for i in range(n) if chosen[i] in leaves or runner[i] in leaves]
            if not ids: continue
            predictions=self.parent_routers[parent].predict(self.index,[p[i] for i in ids])
            amount=ProjectedParent.forward_flops()*len(ids); cost[ids]+=ProjectedParent.forward_flops(); parts['subsumes_parent']+=amount
            for i,decision in zip(ids,predictions):
                original=(chosen[i],runner[i]); ranked=[table[j] for j in order[i]]
                chosen[i],runner[i]=parent_dispatch(original,ranked,leaves,int(decision))
                trace[i].append(f'subsumes:{parent}:{leaves[decision] if decision<2 else "reject"}')
        initial=['']*n; final=['']*n; rejected=np.zeros(n,dtype=bool); ranswer={}; rreject={}
        for family in set(chosen):
            ids=[i for i,t in enumerate(chosen) if t==family]; ans,feat,_,c=solve(self.cells[family],[p[i] for i in ids],activity=True); cost[ids]+=c+2*120*2; parts['probe_matmul']+=len(ids)*2*120*2
            fit,thr=self.probes[family]; reject=fit(feat)[:,1]>thr; parts['specialist']+=float(c.sum())
            for i,a,b in zip(ids,ans,reject):
                initial[i]=final[i]=a; rejected[i]=b; trace[i].append(f'{family}:{"reject" if b else "accept"}')
        for family in set(runner[i] for i in np.flatnonzero(rejected)):
            ids=[i for i in np.flatnonzero(rejected) if runner[i]==family]; ans,feat,_,c=solve(self.cells[family],[p[i] for i in ids],activity=True); cost[ids]+=c+2*120*2; parts['runner_up']+=float(c.sum()); parts['probe_matmul']+=len(ids)*2*120*2
            fit,thr=self.probes[family]; reject=fit(feat)[:,1]>thr
            for i,a,b in zip(ids,ans,reject): ranswer[i]=a; rreject[i]=b; trace[i].append(f'{family}:{"reject" if b else "accept"}')
        witness=[]; novelty=[]; fallback=np.zeros(n,dtype=bool); g0_delivery=np.zeros(n,dtype=bool)
        for i in np.flatnonzero(rejected):
            a,b=initial[i],ranswer[i]
            if rreject[i]: witness.append(i); novelty.append(i)
            elif a==b: final[i]=b
            else: witness.append(i)  # disagreement always receives a third witness
        if witness:
            ans,_,_,c=solve(self.g0,[p[i] for i in witness]); cost[witness]+=c; parts['G0_witness']+=float(c.sum())
            nov=set(novelty)
            for i,a in zip(witness,ans):
                trace[i].append('G0:witness'); fallback[i]=True
                va=inverse_valid(chosen[i],p[i],initial[i]); vb=inverse_valid(runner[i],p[i],ranswer[i]); vg=any(inverse_valid(t,p[i],a) for t in (chosen[i],runner[i]))
                if i in nov:
                    # No gold family lookup; G0 may answer only when its answer
                    # validates under at least one candidate's inverse test.
                    final[i]=a if vg else ''; g0_delivery[i]=vg
                    trace[i].append('G0:deliver' if vg else 'novelty:withhold')
                elif a==ranswer[i] or a==initial[i]: final[i]=a; g0_delivery[i]=True
                elif vb and not va: final[i]=ranswer[i]
                elif va and not vb: final[i]=initial[i]
                else: final[i]=ranswer[i]  # accepted runner-up wins unresolved tie
        assert math.isclose(sum(parts.values()),float(cost.sum()),rel_tol=1e-12)

        return dict(initial=initial,final=final,chosen=chosen,runner=runner,trace=trace,rejected=rejected,cost=cost,parts=parts,fallback=fallback,g0_delivery=g0_delivery,novelty=[p[i] for i in novelty])



class ProjectedParent:
    """Born once in the already frozen 32-coordinate prompt space.

    The three-way head is two child leaves plus hard-negative rejection.
    No specialist/old router weight is updated. A learned lightweight head
    (rather than a fourth Tiny body) fits the shared router reservation.
    """
    def __init__(self,state):
        self.state=state
    @staticmethod
    def forward_flops(): return 2*256*32+2*32*3
    def predict(self,index,prompts):
        x=torch.from_numpy(index.coordinate(prompts)).double()
        with torch.no_grad():
            return (((x-self.state['mean'])/self.state['std'])@self.state['weight']+self.state['bias']).argmax(1).numpy()
    @classmethod
    def fit(cls,index,rows,leaves,seed,steps):
        x=torch.from_numpy(index.coordinate([r.prompt for r in rows])).double()
        y=torch.tensor([leaves.index(r.family) if r.family in leaves else 2 for r in rows])
        mean=x.mean(0); std=x.std(0,unbiased=False).clamp_min(1e-8); x=(x-mean)/std
        w=torch.zeros(32,3,dtype=torch.float64,requires_grad=True); b=torch.zeros(3,dtype=torch.float64,requires_grad=True)
        opt=torch.optim.Adam([w,b],lr=.05); rng=np.random.default_rng(seed)
        groups=[np.flatnonzero(y.numpy()==c) for c in range(3)]
        if any(not len(g) for g in groups): raise ValueError('parent requires both children and hard negatives')
        for _ in range(steps):
            ids=np.concatenate([rng.choice(g,BATCH//3+(c==2),replace=True) for c,g in enumerate(groups)]); rng.shuffle(ids)
            opt.zero_grad(); loss=F.cross_entropy(x[ids]@w+b,y[ids]); loss.backward(); opt.step()
        state=dict(mean=mean.detach(),std=std.detach(),weight=w.detach(),bias=b.detach(),steps=steps,n=len(rows),
                   estimated_flops=2*len(rows)*256*32+steps*BATCH*6*32*3)
        if state['estimated_flops']>SUBSUMES_FLOP_CAP: raise RuntimeError('Projected parent exceeded reserved training cap')
        return cls(state)
    def resident_bytes(self): return sum(v.numel()*v.element_size() for v in self.state.values() if isinstance(v,torch.Tensor))


def parent_dispatch(original,ranked,leaves,decision):
    """Route two ordered root proposals through a real parent without labels.

    A rejection substitutes the next outside-root candidate, never an oracle
    leaf. If both root proposals collapse into the same parent, the other
    child is the genuine runner-up. Primary/runner-up must remain distinct.
    """
    result=[]
    for t in original:
        if t not in leaves:
            choices=[t]
        elif decision<2:
            choices=[leaves[decision],leaves[1-decision]]
        else:
            choices=[u for u in ranked if u not in leaves]
        choices += [u for u in ranked if u not in leaves]
        result.append(next(u for u in choices if u not in result))
    return tuple(result)


def choose_overlap_pair(overlap):
    """Deterministically prefer a live earned edge on shared arithmetic support.

    If overlap was retired, still stage a real candidate, but eligibility
    must fail so it cannot silently revive a killed feature.
    """
    def priority(pair):
        a,b=pair; edges=int(b in overlap[a]['earned'])+int(a in overlap[b]['earned'])
        live=not(overlap[a]['revoked'] or overlap[b]['revoked']) and sum(v['revoked'] for v in overlap.values())<3
        return (bool(edges and live),bool(edges),a in ('add','sub','mul') and b in ('add','sub','mul'),edges)
    pair=max(combinations(TASKS,2),key=priority)
    return pair,priority(pair)[0]


def common_hard_rows(split,n):
    """Matched arithmetic surfaces under distinct markers, including the
    non-group arithmetic sibling as a near-identical hard negative.
    """
    bins={'cal':{0,1},'anchor':{2},'fresh':{3}}[split]
    pairs=[(a,b) for a in range(10,100) for b in range(1,10)
           if bucket(f'{a}|{b}') in bins and len({a+b,a-b,a*b})==3]
    random.Random(HELD_SEED+41).shuffle(pairs)
    return [Row(t,lab.mix_prompt(t,f'{a}{dict(add="+",sub="-",mul="*")[t]}{b}'),str(ans))
            for a,b in pairs[:n] for t,ans in [('add',a+b),('sub',a-b),('mul',a*b)]]


def same_routes(a,b):
    return all(a[k]==b[k] for k in ('trace','chosen','runner','initial','final')) and np.array_equal(a['cost'],b['cost'])


def trace_digest(route):
    return hashlib.sha256(json.dumps({k:route[k] for k in ('trace','chosen','runner','initial','final')},sort_keys=True).encode()).hexdigest()


def subsumes_event(hive,overlap,cal,cn,seed,steps,out,profile,replay=None):
    if hive.index.incubating: raise RuntimeError('only one incubation slot')
    hive.index.incubating=True
    try:
        return _subsumes_event(hive,overlap,cal,cn,seed,steps,out,profile,replay)
    finally:
        hive.index.incubating=False


def _subsumes_event(hive,overlap,cal,cn,seed,steps,out,profile,replay):
    """Real gated Suite 2b transaction; no deciding label enters dispatch.

    Fit in calibration, audit marked child anchors and hard near-neighbor
    negatives, replay *every* live leaf through the actual frozen root.
    The candidate is reachable only in a private index until all gates pass.
    """
    leaves,eligible=choose_overlap_pair(overlap); name='parent-'+'-'.join(leaves)
    ix=hive.index; prior=ix.active; old=ix.versions[prior]; siblings=[t for t,_ in old if t not in leaves]
    # Reuse the exact stored specialist replay reservoir, but respect the
    # non-deciding hash partitions: fit only 0/1, audit only 3.
    fit_replay=[r for r in (replay or []) if bucket(r.prompt) in (0,1)]
    audit_replay=list(dict.fromkeys(r for r in (replay or []) if bucket(r.prompt)==3))
    fitrows=cal+common_hard_rows('cal',cn)+fit_replay
    fitrows+= [Row(r.family,strip(r.prompt),r.answer,r.critical) for r in fitrows if r.family not in leaves and strip(r.prompt)!=r.prompt]
    path=out/'subsumes_router.pt'
    if path.exists():
        saved=torch.load(path,map_location='cpu',weights_only=True)
        if saved['leaves']!=list(leaves) or saved['state']['steps']!=steps or saved.get('fit_digest')!=hashlib.sha256(repr(fitrows).encode()).hexdigest(): raise ValueError('subsumes checkpoint mismatch')
        parent=ProjectedParent(saved['state'])
    else:
        parent=ProjectedParent.fit(ix,fitrows,leaves,seed,steps)
        atomic_save(path,dict(leaves=list(leaves),state=parent.state,fit_digest=hashlib.sha256(repr(fitrows).encode()).hexdigest()))
    equiv=parent.state['estimated_flops']/profile['measurements']['64']['mean_step_flops']
    # Distinct non-deciding partitions. The audit includes every live sibling,
    # matched arithmetic positives/negatives, and stripped outsider negatives.
    anchors=panel('fresh',cn,families=tuple(t for t,_ in old))
    hard=common_hard_rows('fresh',cn)
    negatives=[r for r in anchors+hard if r.family not in leaves]
    negatives += [Row(r.family,strip(r.prompt),r.answer,r.critical) for r in negatives if strip(r.prompt)!=r.prompt]
    targets=[r for r in anchors+hard if r.family in leaves]
    direct=list(dict.fromkeys(targets+negatives))
    assert not {strip(r.prompt) for r in fitrows}&{strip(r.prompt) for r in direct}
    labels=np.array([leaves.index(r.family) if r.family in leaves else 2 for r in direct]); pred=parent.predict(ix,[r.prompt for r in direct]); errs=pred!=labels
    class_checks={}
    for c,label in enumerate((*leaves,'reject')):
        mask=labels==c; errors=int(errs[mask].sum()); count=int(mask.sum()); class_checks[label]=dict(N=count,errors=errors,error=errors/count,passed=errors/count<=router_birth_error_max)
    # Every sibling (including the new Grammar branch if admitted) is replayed
    # on its own anchors plus marked shared-surface and stripped hard negatives.
    audit=list(dict.fromkeys(anchors+hard+negatives+audit_replay))
    audit_lookup={r:i for i,r in enumerate(audit)}
    assert not {strip(r.prompt) for r in fitrows}&{strip(r.prompt) for r in audit}
    prompts=[r.prompt for r in audit]; baseline=hive.route(prompts)
    candidate=tuple((t,d+int(t in leaves)) for t,d in old)
    shadow=copy.copy(hive); shadow.index=ix.staged(); shadow.parent_routers=dict(hive.parent_routers); shadow.parent_routers[name]=parent
    assert shadow.index.subsumes(candidate,lambda _:True,lambda *_:True,parent=(name,leaves))
    staged=shadow.route(prompts); anchor_checks={}; replay_checks={}
    for t,_ in old:
        ids=[i for i,r in enumerate(anchors) if r.family==t]
        base_hits=sum(baseline['final'][i]==audit[i].answer for i in ids); cand_hits=sum(staged['final'][i]==audit[i].answer for i in ids)
        drop=100*(base_hits-cand_hits)/len(ids)
        before_errors=sum(baseline['chosen'][i]!=t for i in ids); after_errors=sum(staged['chosen'][i]!=t for i in ids)
        anchor_checks[t]=dict(N=len(ids),before_hits=base_hits,after_hits=cand_hits,drop_pp=drop,before_route_errors=before_errors,after_route_errors=after_errors,
            passed=drop<=SUBSUMES_ANCHOR_DROP_MAX and 100*(after_errors-before_errors)/len(ids)<=SUBSUMES_ANCHOR_DROP_MAX and (t not in leaves or after_errors/len(ids)<=router_birth_error_max))
        replay_ids=[i for i,r in enumerate(audit) if r.family==t]
        root_paths=sum(staged['trace'][i][0]=='root' for i in replay_ids)
        leaf_paths=int(sum(bool(staged['chosen'][i]==t or (staged['runner'][i]==t and staged['rejected'][i])) for i in replay_ids))
        # Count only actually evaluated leaf paths, not merely a proposed runner.
        parent_paths=sum(any(x.startswith(f'subsumes:{name}:') for x in staged['trace'][i]) for i in replay_ids)
        child_paths=int(sum(bool(any(x.startswith(f'subsumes:{name}:') for x in staged['trace'][i]) and (staged['chosen'][i]==t or (staged['runner'][i]==t and staged['rejected'][i]))) for i in replay_ids))
        rehearsal_ids=[audit_lookup[r] for r in audit_replay if r.family==t]
        rehearsal_root=sum(staged['trace'][i][0]=='root' for i in rehearsal_ids)
        rehearsal_leaf=sum(bool(staged['chosen'][i]==t or (staged['runner'][i]==t and staged['rejected'][i])) for i in rehearsal_ids)
        stored_ok=(replay is None or t=='grammar' or (len(rehearsal_ids)>0 and rehearsal_root==len(rehearsal_ids) and rehearsal_leaf>0))
        passed=root_paths==len(replay_ids) and leaf_paths>0 and (t not in leaves or child_paths>0) and stored_ok
        replay_checks[t]=dict(N=len(replay_ids),root_paths=root_paths,evaluated_leaf_paths=leaf_paths,parent_paths=parent_paths,evaluated_child_paths=child_paths if t in leaves else 0,stored_replay_N=len(rehearsal_ids),stored_replay_root_paths=rehearsal_root,stored_replay_leaf_paths=rehearsal_leaf,passed=bool(passed))
    # Hard negatives must not be falsely accepted by the parent; check each
    # outsider separately, rather than allowing easy negatives to mask one.
    hard_checks={}
    for t in sorted({r.family for r in negatives}):
        ids=[i for i,r in enumerate(direct) if r.family==t]; wrong=int(errs[ids].sum()); count=len(ids)
        audit_ids=[audit_lookup[r] for r in dict.fromkeys(negatives) if r.family==t]
        before_false=sum(baseline['chosen'][i] in leaves for i in audit_ids); after_false=sum(staged['chosen'][i] in leaves for i in audit_ids)
        hard_checks[t]=dict(N=count,false_accepts=wrong,error=wrong/count,root_N=len(audit_ids),root_false_before=before_false,root_false_after=after_false,
            passed=wrong/count<=router_birth_error_max and 100*(after_false-before_false)/len(audit_ids)<=SUBSUMES_ANCHOR_DROP_MAX and after_false/len(audit_ids)<=router_birth_error_max)
    reasons=[]
    if not eligible: reasons.append('no live earned overlap edge')
    for group,checks in [('parent certificate',class_checks),('anchor',anchor_checks),('root replay',replay_checks),('hard negative',hard_checks)]:
        reasons.extend(f'{group}:{t}' for t,v in checks.items() if not v['passed'])
    complete=ix.subsumes(candidate,lambda t:anchor_checks[t]['passed'],lambda t,_:replay_checks[t]['passed'],
                        parent=(name,leaves),certify=lambda:not reasons)
    if complete:
        hive.parent_routers[name]=parent
        center=np.mean([ix.coordinates[t] for t in leaves],axis=0); center.flags.writeable=False; ix.coordinates[name]=center
    active=ix.active
    # Rollback proof is actual full-route re-execution. Failed candidate
    # never becomes live; successful candidate is restored after proof.
    ix.rollback(prior); rolled=hive.route(prompts); identical=same_routes(baseline,rolled)
    if not identical: raise AssertionError('subsumes rollback changed prior route/answer/cost')
    ix.rollback(active)
    if complete:
        live=hive.route(prompts); assert same_routes(staged,live), 'published candidate differs from certified shadow'
    else:
        live=rolled; assert active==prior
    audit_cost=float(sum(baseline['cost'])+sum(staged['cost'])+sum(rolled['cost'])+(sum(live['cost']) if complete else 0)+len(direct)*parent.forward_flops())
    event=dict(status='completed_cleanly' if complete else 'failed_rolled_back',parent=name,children=list(leaves),siblings=siblings,eligible_overlap=bool(eligible),
        prior_index=prior,candidate_index=prior+1,active_index=ix.active,committed=complete,rollback_identical=identical,
        parent_steps=steps,parent_fit_rows=len(fitrows),parent_fit_replay_rows=len(fit_replay),stored_replay_audit_rows=len(audit_replay),matched_surface_rows=len(hard),parent_training_flops=parent.state['estimated_flops'],parent_training_64_equivalents=equiv,parent_resident_bytes=parent.resident_bytes(),
        routing_error_max=router_birth_error_max,anchor_drop_max_pp=SUBSUMES_ANCHOR_DROP_MAX,certificate=class_checks,anchor_remeasure=anchor_checks,
        root_replay=replay_checks,hard_negatives=hard_checks,failed_checks=reasons,audit_N=len(audit),audit_inference_flops=audit_cost,
        prior_trace_sha256=trace_digest(baseline),candidate_trace_sha256=trace_digest(staged),rollback_trace_sha256=trace_digest(rolled),active_trace_sha256=trace_digest(live))
    atomic_json(out/'subsumes_event.json',event)
    atomic_json(out/'subsumes_traces.json',dict(rows=[r.__dict__ for r in audit],prior=baseline['trace'],candidate=staged['trace'],rollback=rolled['trace'],active=live['trace']))
    print('SUITE 2b SUBSUMES:',json.dumps({k:event[k] for k in ('status','children','prior_index','active_index','failed_checks','rollback_identical')}),flush=True)
    return event

def score(rows,answers):
    ok=np.array([a==r.answer for r,a in zip(rows,answers)]); by={}
    for t in dict.fromkeys(r.family for r in rows):
        mask=np.array([r.family==t for r in rows]); h=int(ok[mask].sum()); n=int(mask.sum()); by[t]={'hits':h,'N':n,'em':100*h/n}
    crit=np.array([r.critical for r in rows]); return dict(by_family=by,macro_em=statistics.mean(x['em'] for x in by.values()),hits=int(ok.sum()),N=len(rows),critical_hits=int(ok[crit].sum()),critical_N=int(crit.sum())),ok


def routed_metrics(hive, rows, ref_cost):
    route=hive.route([r.prompt for r in rows]); metrics,ok=score(rows,route['final']); _,base=score(rows,route['initial'])
    wrong=np.array([r.family!=c for r,c in zip(rows,route['chosen'])]); R=int((~base&ok).sum()); H=int((base&~ok).sum()); N=len(rows)
    metrics.update(R=R,H=H,N=N,net_gain=100*(R-H)/N,harm=100*H/N,routing_errors=int(wrong.sum()),routing_error=float(wrong.mean()),
        escalations=int(route['rejected'].sum()),wasted_escalations=int((route['rejected']&~wrong).sum()),correct_cell_traffic=int((~wrong).sum()),
        fallback_n=int(route['fallback'].sum()),fallback_rate=float(route['fallback'].mean()),g0_delivery_rate=float(route['g0_delivery'].mean()),novelty_n=len(route['novelty']),
        inference_flops=float(route['cost'].sum()),inference_components=route['parts'],inference_ratio=float(route['cost'].sum()/ref_cost.sum()),
        literal_prefill_ratio=float(route['cost'].sum()/sum(fwd_cost(64,len(r.prompt)+1) for r in rows)),
        old_to_new_misroutes=sum(r.family!='grammar' and c=='grammar' for r,c in zip(rows,route['chosen'])))
    return metrics,route


def inventory(model, name):
    d=model.d; body=sum(m.weight.numel() for m in model.qlinears()); rows=sum(m.weight.shape[0] for m in model.qlinears()); other=sum(p.numel() for p in model.parameters())-body
    return dict(name=name,dim=d,body_weights=body,packed_body_bytes=math.ceil(body/8),route_a_scale_bias_bytes=rows*8,
                token_embedding_bytes=lab.VOCAB*d*4,position_embedding_bytes=lab.CTX*d*4,embedding_bytes=(lab.VOCAB+lab.CTX)*d*4,norm_bytes=(other-(lab.VOCAB+lab.CTX)*d)*4,
                head_bytes=0,head='tied token embedding; routers select logits',materialized_model_bytes=sum(p.numel()*p.element_size() for p in model.parameters())+sum(b.numel()*b.element_size() for b in model.buffers()),
                packed_total_bytes=math.ceil(body/8)+rows*8+other*4)


def evaluate_plain(model,rows):
    ans,_,_,cost=solve(model,[r.prompt for r in rows]); result,_=score(rows,ans); result['inference_flops']=float(cost.sum()); return result,cost


def classify(x,passed,killed): return 'kill' if killed(x) else 'pass' if passed(x) else 'gray'


def decisions(s1,s2,s3):
    c=s1['C']; margin1=c['macro_em']-s1['B1']['macro_em']; margin2=c['macro_em']-s1['B2']['macro_em']; sub=c['by_family']['sub']['em']; ret=s3['C_retention_drop']; adv=s3['retention_advantage']
    return dict(overall=classify(c['macro_em'],lambda x:x>=90,lambda x:x<84),subtraction=classify(sub,lambda x:x>=80,lambda x:x<72),
        margin_B1=classify(margin1,lambda x:x>=5,lambda x:x<=0),margin_B2=classify(margin2,lambda x:x>=2,lambda x:x< -2),
        depth1_compute=classify(c['inference_ratio'],lambda x:x<=1.35,lambda x:x>2.5),
        overlap='kill' if s2['overlap_revoked']>=3 or s2['overlap_gain']<1 else 'pass',
        escalation=classify((s2['C']['net_gain'],s2['C']['harm']),lambda x:x[0]>=3 and x[1]<=2,lambda x:x[0]<=0 or x[1]>4),
        child_router=classify(s3['child_error'],lambda x:x<=.15,lambda x:x>.25),
        retention=classify((ret,adv),lambda x:x[0]<=1 and x[1]>=5,lambda x:x[0]>2 or x[1]<=0),
        depth2_compute=classify(s3['C']['inference_ratio'],lambda x:x<=1.45,lambda x:x>2.5))


def run_seed(root,seed,device,prof,smoke):
    out=root/f'seed-{seed}'; out.mkdir(parents=True,exist_ok=True); result=out/'result.json'
    if result.exists(): return json.loads(result.read_text())
    total=20 if smoke else 10000; cell=10 if smoke else 1900; root_steps=10 if smoke else 500; child_steps=5 if smoke else 300
    # Keep enough steps for B1 checkpoint in smoke; full checkpoint locked by profiling.
    b1=max(1,math.floor(total*prof['b1_steps']/10000)) if smoke else prof['b1_steps']
    n=12 if smoke else HELD_N; cn=12 if smoke else 256
    cal=panel('cal',cn,families=TASKS); test=panel('test',n,families=TASKS); anc=panel('anchor',cn,families=TASKS); fresh=panel('fresh',cn,families=TASKS)
    stress=stressed(test); new=panel('test',n,families=('grammar',)); newcal=panel('cal',cn,families=('grammar',))
    rr=prof['ratio_router_to_64']; ratio=prof['ratio_160_to_64']; ledger=[]
    def charge(name,steps,mult=1,group='suite1'):
        ledger.append(dict(name=name,steps=steps,dim64_step_equivalents=steps*mult,units=steps*mult/10000,group=group))
    A,_=train(out,'A','mix5',64,seed,total,device); charge('A',total)
    B,bpath=train(out,'B2','mix5',160,seed,total,device,marks=(b1,)); charge('B2',total,ratio); charge('B1 checkpoint within B2 (not additional)',b1,ratio,'checkpoint only')
    B1=load_model(out/f'B2-{b1}.pt',160,device)
    G,_=train(out,'G0','mix5',64,seed,cell,device); charge('C G0',cell)
    rootrouter,_=train(out,'root','mix5',32,seed,root_steps,device,router='root'); charge('C fast/root router',root_steps,rr)
    disjoint={}; cells={}; overlap_info={}; revoked=0
    # Pilot prefix shared by the overlap and disjoint twins. Both receive the
    # same total updates; no training of overlap after seeing deciding panels.
    prefix=max(1,math.floor(cell*.9)); remain=cell-prefix
    for t in TASKS:
        pilot,pp=train(out,f'{t}-prefix',t,64,seed,cell,device,stop_at=prefix); charge(f'C {t} common prefix',prefix)
        pilot_fit,pilot_thr,_=probe_fit(pilot,t,cal)
        scores={}
        for u in TASKS:
            rows=[r for r in anc if r.family==u]
            answer,feat,_,_=solve(pilot,[r.prompt for r in rows],activity=True)
            correct=np.array([a==r.answer for a,r in zip(answer,rows)])
            scores[u]=float((correct & (pilot_fit(feat)[:,1]<=pilot_thr)).mean()*100)
        eligible=[u for u in sorted(TASKS,key=lambda u:-scores[u]) if u!=t and scores[u]>=scores[t]-2][:2]
        weak=min((u for u in TASKS if u!=t),key=lambda u:scores[u]); overlaps=tuple(dict.fromkeys(eligible+[weak]))
        d,dp=train(out,f'{t}-disjoint',t,64,seed,cell,device,initial=pp,start_at=prefix); disjoint[t]=d; charge(f'paired disjoint {t} suffix',remain,group='overlap control')
        # 5% of total examples are overlap; schedule over the final 10% steps.
        candidate,cp=train(out,f'{t}-overlap',t,64,seed,cell,device,initial=pp,start_at=prefix,overlap=overlaps,fraction=min(1,.05*cell/remain)); charge(f'C {t} overlap suffix',remain)
        own=[r for r in anc if r.family==t]; dacc=float(flags(d,own)[0].mean()*100); oacc=float(flags(candidate,own)[0].mean()*100)
        revoke=dacc-oacc>2; revoked+=int(revoke); cells[t]=d if revoke else candidate
        overlap_info[t]=dict(pilot_accuracy=scores,earned=overlaps,fraction=.05,disjoint_anchor=dacc,overlap_anchor=oacc,revoked=revoke,
            fresh_retained_accuracy=float(flags(cells[t],[r for r in fresh if r.family==t])[0].mean()*100))
    if revoked>=3: cells=dict(disjoint)
    # Audit every selected retained anchor on an independent fourth partition.
    for t in TASKS:
        overlap_info[t]['deployed_fresh_accuracy']=float(flags(cells[t],[r for r in fresh if r.family==t])[0].mean()*100)
    frozen_path=out/'calibration_probes.pt'
    frozen=torch.load(frozen_path,map_location='cpu',weights_only=True) if frozen_path.exists() else None
    hive=Hive(cells,G,rootrouter,cal,seed,None if frozen is None else frozen['C'])
    control=Hive(disjoint,G,rootrouter,cal,seed,None if frozen is None else frozen['disjoint'])
    if frozen is None: atomic_save(frozen_path,{'C':hive.frozen(),'disjoint':control.frozen()})
    atomic_json(out/'calibration.json',dict(environment=str(device),torch=torch.__version__,operating_points=hive.calibration,control=control.calibration,
        fast_dispatch_confidence_min=fast_dispatch_confidence_min,router_birth_error_max=router_birth_error_max,split='sha256 canonical prompt buckets 0,1'))
    s1={}; s1['A'],ref=evaluate_plain(A,test); s1['B1'],_=evaluate_plain(B1,test); s1['B2'],_=evaluate_plain(B,test); s1['C'],r1=routed_metrics(hive,test,ref)
    s1['C']['margin_B1']=s1['C']['macro_em']-s1['B1']['macro_em']; s1['C']['margin_B2']=s1['C']['macro_em']-s1['B2']['macro_em']
    s2={}; s2['A'],ref2=evaluate_plain(A,stress); s2['B1'],_=evaluate_plain(B1,stress); s2['B2'],_=evaluate_plain(B,stress); s2['C'],r2=routed_metrics(hive,stress,ref2); s2['disjoint'],_=routed_metrics(control,stress,ref2)
    s2.update(overlap_gain=100*(s2['C']['hits']-s2['disjoint']['hits'])/s2['C']['N'],overlap_macro_gain=s2['C']['macro_em']-s2['disjoint']['macro_em'],overlap_revoked=revoked,overlap=overlap_info)
    # Replay access is identical: store the first 500 actual anchor-training
    # examples (first two batches of the shared prefix), not held-panel rows.
    replay=[]
    for t in TASKS:
        rng=random.Random(seed)
        old=stream(t,rng)+stream(t,rng)
        replay.extend(Row(*r) for r in old[:REPLAY_N])
    atomic_json(out/'replay.json',[r.__dict__ for r in replay])
    child_mult=prof['ratio_child_to_64']; grammar_mult=prof['ratio_grammar_to_64']; adapt_mult=prof['ratio_adapt_to_64']
    birth_steps=8 if smoke else math.floor(1800/grammar_mult)
    if not smoke and child_steps*child_mult>200: raise RuntimeError('Child router step-300 certification exceeds its reserved .02 units')
    child,childpath=train(out,'child','child',32,seed,child_steps,device,replay=replay,router='child'); charge('C child router (reserved allocation)',200 if not smoke else child_steps*child_mult,1,'suite2b'); ledger[-1].update(actual_steps=child_steps,actual_dim64_step_equivalents=child_steps*child_mult)
    grammar_model,_=train(out,'grammar','grammar',64,seed,birth_steps,device); charge('C grammar birth',birth_steps,grammar_mult,'suite2b')
    childcal=cal+newcal; _,_,logits,_=solve(child,[r.prompt for r in childcal],decode=False,classes=2); labels=np.array([int(r.family=='grammar') for r in childcal]); ct=temperature(logits,labels)
    # Balanced old vs new certification so a trivial old-only router cannot pass.
    newids=np.flatnonzero(labels==1)
    oldgroups=[[i for i,r in enumerate(childcal) if r.family==t] for t in TASKS]
    oldids=[group[j] for j in range(max(map(len,oldgroups))) for group in oldgroups if j<len(group)][:len(newids)]
    ids=np.concatenate([oldids,newids]); pred=softmax(logits/ct).argmax(axis=1); child_error=float((pred[ids]!=labels[ids]).mean())
    hive.child=child; hive.child_temp=ct; hive.cells['grammar']=grammar_model
    gramfit,gramthr,gramrec=probe_fit(grammar_model,'grammar',childcal); hive.probes['grammar']=(gramfit,gramthr)
    # Child verifies its own routing on unseen calibration prompts, before registering.
    verification=panel('anchor',cn,families=('grammar',))
    _,_,verify_logits,_=solve(child,[r.prompt for r in verification],decode=False,classes=2)
    self_verification_error=float((softmax(verify_logits/ct).argmax(axis=1)!=1).mean())
    admitted=hive.index.birth('grammar',child_error<=router_birth_error_max, self_verification_error<=router_birth_error_max, [r.prompt for r in newcal])
    atomic_save(out/'grammar_probe.pt',dict(state=gramfit.frozen_state,threshold=gramthr))
    atomic_json(out/'birth_calibration.json',dict(child_error=child_error,temperature=ct,admitted=admitted,self_verification_error=self_verification_error,probe=gramrec,step=child_steps,router_birth_error_max=router_birth_error_max))
    # Compare immutable version 0 before and after publication, on fixed prompts.
    active=hive.index.active; hive.index.rollback(0); roll=hive.route([r.prompt for r in test])['trace']; assert roll==r1['trace']; hive.index.rollback(active)
    event=subsumes_event(hive,overlap_info,childcal,cn,seed,5 if smoke else 300,out,prof,replay=replay)
    parent_equiv=event['parent_training_64_equivalents']
    if not smoke and child_steps*child_mult+parent_equiv>200: raise RuntimeError('Combined child and regroup parent exceeded the .02 router reserve')
    ledger.append(dict(name='C subsumes parent router (within .02 reservation)' if not smoke else 'C subsumes parent router',group='suite2b reservation detail' if not smoke else 'suite2b',steps=event['parent_steps'],estimated_matmul_flops=event['parent_training_flops'],dim64_step_equivalents=parent_equiv,units=parent_equiv/10000,additional_units=parent_equiv/10000 if smoke else 0.))
    adapt_steps=max(1,math.floor((birth_steps*grammar_mult+(200 if not smoke else child_steps*child_mult+parent_equiv))/adapt_mult))
    adapted,_=train(out,'B2-adapt','adapt',160,seed,total+adapt_steps,device,initial=bpath,start_at=total,replay=replay); charge('B2 incremental replay adaptation',adapt_steps,adapt_mult,'suite2b')
    allrows=test+new; _,ref3=evaluate_plain(A,allrows); s3={'A':evaluate_plain(A,allrows)[0],'B1':evaluate_plain(B1,allrows)[0],'B2':evaluate_plain(adapted,allrows)[0]}; s3['C'],r3=routed_metrics(hive,allrows,ref3)
    # End-to-end unlabeled test: both old/new birth discrimination and
    # six-family dispatch error are measured independently of admission.
    _,_,test_logits,_=solve(child,[r.prompt for r in allrows],decode=False,classes=2)
    test_labels=np.array([int(r.family=='grammar') for r in allrows]); test_pred=softmax(test_logits/ct).argmax(axis=1)
    s3['child_unlabeled_test_error']=float((test_pred!=test_labels).mean()); s3['child_unlabeled_old_to_new']=int(((test_labels==0)&(test_pred==1)).sum())
    def old_macro(m): return statistics.mean(m['by_family'][t]['em'] for t in TASKS)
    cdrop=s1['C']['macro_em']-old_macro(s3['C']); bdrop=s1['B2']['macro_em']-old_macro(s3['B2']); s3.update(child_error=child_error,self_verification_error=self_verification_error,child_certification_n=len(ids),child_admitted=admitted,child_step=child_steps,
        C_retention_drop=cdrop,B2_retention_drop=bdrop,retention_advantage=bdrop-cdrop,rollback_identical=True,index_versions=[list(v) for v in hive.index.versions],subsumes=event,parents_by_version=hive.index.parents)
    atomic_json(out/'route_traces.json',{'suite1':r1['trace'],'suite2a':r2['trace'],'suite2b':r3['trace']})
    atomic_json(out/'index.json',{'versions':[list(v) for v in hive.index.versions],'coordinates':{k:v.tolist() for k,v in hive.index.coordinates.items()},'active':hive.index.active,'parents_by_version':hive.index.parents,'projector_sha256':hashlib.sha256(hive.index.projector.tobytes()).hexdigest()})
    atomic_json(out/'novelty.json',{'suite1':r1['novelty'],'suite2a':r2['novelty'],'suite2b':r3['novelty']})
    objects=[inventory(m,name) for name,m in [('A',A),('B1',B1),('B2',B),('B2-adapt',adapted),('G0',G),('fast/root',rootrouter),('child',child)]+[(t,m) for t,m in cells.items()]]
    objects += [dict(name=f'{t} probe',resident_bytes=(120*2+2+240)*8,features=120) for t in hive.cells] + [dict(name='G0 scout probe',resident_bytes=(120*5+5+240)*8),dict(name='frozen coordinate projector',resident_bytes=hive.index.projector.nbytes),dict(name='index',versions=s3['index_versions'],coordinate_bytes=sum(c.nbytes for c in hive.index.coordinates.values()))]
    if event['committed']: objects.append(dict(name=event['parent'],resident_bytes=event['parent_resident_bytes'],dim=32,head='projected 3-way parent router',body_weights=0))
    for name,fit in [(f'C {t} probe',f) for t,(f,_) in hive.probes.items()]+[(f'disjoint {t} probe',f) for t,(f,_) in control.probes.items()]+[('C scout',hive.scout),('disjoint scout',control.scout)]:
        fs=fit.frozen_state; est=6*fs['n']*fs['weight'].numel()*fs['closure_calls']; ledger.append(dict(name=name,group='calibration',steps=fs['closure_calls'],estimated_matmul_flops=est,dim64_step_equivalents=est/prof['measurements']['64']['mean_step_flops'],units=est/prof['measurements']['64']['mean_step_flops']/10000))
    residents={}
    byname={o['name']:o for o in objects}
    for key, names in [('A',['A']),('B1',['B1']),('B2',['B2']),('B2-adapt',['B2-adapt']),('C_depth1',['G0','fast/root',*TASKS]),('C_depth2',['G0','fast/root',*TASKS]+(['grammar','child'] if admitted else []))]:
        body=[byname[name] for name in names]; probes=[]
        if key.startswith('C_'):
            probes=[byname[f'{t} probe'] for t in TASKS]+[byname['G0 scout probe'],byname['frozen coordinate projector']]
            if key=='C_depth2' and admitted: probes.append(byname['grammar probe'])
        extra=sum(v['resident_bytes'] for v in probes)+(32*8*(6 if key=='C_depth2' and admitted else 5) if key.startswith('C_') else 0)
        if key=='C_depth2' and event['committed']: extra+=event['parent_resident_bytes']+32*8
        residents[key]=dict(bodies_and_routers=names+([event['parent']] if key=='C_depth2' and event['committed'] else []),packed_payload_bytes=sum(v['packed_total_bytes'] for v in body)+extra,materialized_payload_bytes=sum(v['materialized_model_bytes'] for v in body)+extra,probe_and_index_numeric_payload_bytes=extra)
    data=dict(seed=seed,smoke=smoke,decision_status='illustrative only' if smoke else 'per-seed diagnostics',b1_checkpoint=b1,suite1=s1,suite2a=s2,suite2b=s3,decisions=decisions(s1,s2,s3),training_ledger=ledger,resident_inventory=objects,resident_totals=residents,
        inference_ledger={name:{arm:{'flops':v['inference_flops'],'components':v.get('inference_components',{'body':v['inference_flops']})} for arm,v in suite.items() if isinstance(v,dict) and 'inference_flops' in v} for name,suite in [('suite1',s1),('suite2a',s2),('suite2b',s3)]},
        calibration_counts={t:sum(r.family==t for r in cal) for t in TASKS},threshold_sweep_units=0,
        escalation_budget_58pct={'extra_specialist_forwards_per_100':58,'max_third_witness_forwards_per_100':58,'wasted_correct_cell_per_100':[11,13.4],'projected_incremental_solve_equivalents':[.58,1.16]})
    data['inference_ledger']['suite2b']['subsumes_audit']={'flops':event['audit_inference_flops'],'components':{'parent_certificate_root_replay_and_rollback':event['audit_inference_flops']}}
    atomic_json(result,data); return data


def paired_summary(results):
    measures={'C_minus_A':lambda r:r['suite1']['C']['macro_em']-r['suite1']['A']['macro_em'],
              'subtraction_C_minus_B1':lambda r:r['suite1']['C']['by_family']['sub']['em']-r['suite1']['B1']['by_family']['sub']['em'],
              'subtraction_C_minus_B2':lambda r:r['suite1']['C']['by_family']['sub']['em']-r['suite1']['B2']['by_family']['sub']['em'],
              'C_minus_B1':lambda r:r['suite1']['C']['margin_B1'],'C_minus_B2':lambda r:r['suite1']['C']['margin_B2'],
              'overlap_gain':lambda r:r['suite2a']['overlap_gain'],'retention_advantage':lambda r:r['suite2b']['retention_advantage'],
              'net_escalation':lambda r:r['suite2a']['C']['net_gain'],
              'escalation_harm':lambda r:r['suite2a']['C']['harm'],
              'C_retention_drop':lambda r:r['suite2b']['C_retention_drop'],
              'B2_retention_drop':lambda r:r['suite2b']['B2_retention_drop'],
              'depth1_compute_minus_one':lambda r:r['suite1']['C']['inference_ratio']-1,
              'depth2_compute_minus_one':lambda r:r['suite2b']['C']['inference_ratio']-1}
    out={}
    for name,fn in measures.items():
        vals=[fn(r) for r in results]; mean=statistics.mean(vals); sd=statistics.stdev(vals) if len(vals)>1 else None
        out[name]=dict(per_seed=vals,mean=mean,sd=sd,ci95=[mean-4.30265273*sd/math.sqrt(3),mean+4.30265273*sd/math.sqrt(3)] if len(vals)==3 else None)
    return out


def aggregate_decisions(results):
    if len(results)!=3: raise ValueError('three paired seeds required')
    def avg(fn): return statistics.mean(fn(r) for r in results)
    em=lambda r,a:r['suite1'][a]['macro_em']
    s1={a:{'macro_em':avg(lambda r:em(r,a))} for a in ('C','B1','B2')}
    s1['C'].update(by_family={'sub':{'em':avg(lambda r:r['suite1']['C']['by_family']['sub']['em'])}},inference_ratio=avg(lambda r:r['suite1']['C']['inference_ratio']))
    s2={'C':{k:avg(lambda r:r['suite2a']['C'][k]) for k in ('net_gain','harm')},'overlap_revoked':max(r['suite2a']['overlap_revoked'] for r in results),'overlap_gain':avg(lambda r:r['suite2a']['overlap_gain'])}
    s3={k:avg(lambda r:r['suite2b'][k]) for k in ('child_error','C_retention_drop','retention_advantage')}
    s3['C']={'inference_ratio':avg(lambda r:r['suite2b']['C']['inference_ratio'])}
    verdict=decisions(s1,s2,s3)
    # Birth admission is per seed; a killed child in any seed cannot be deployed.
    if any(r['suite2b']['child_error']>.25 for r in results): verdict['child_router']='kill'
    elif not all(r['suite2b']['child_admitted'] for r in results): verdict['child_router']='gray'
    return verdict

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',type=Path,required=True); p.add_argument('--device',choices=['cpu','cuda'],default='cpu'); mode=p.add_mutually_exclusive_group(required=True); mode.add_argument('--profile-only',action='store_true'); mode.add_argument('--smoke',action='store_true'); mode.add_argument('--deciding',action='store_true'); args=p.parse_args()
    torch.set_num_threads(1); device=torch.device(args.device); root=args.output; root.mkdir(parents=True,exist_ok=True)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('GPU required; refusing silent CPU fallback')
    path=root/'flop_profile.json'
    if path.exists():
        prof=json.loads(path.read_text())
        if prof.get('hardware')!=hardware(device): raise ValueError('Profile environment mismatch; use a fresh directory')
    else: prof=profile(device); atomic_json(path,prof)
    print('PROFILE',json.dumps(prof),flush=True)
    if args.profile_only:return
    if args.deciding and 300*prof['ratio_child_to_64']+SUBSUMES_FLOP_CAP/prof['measurements']['64']['mean_step_flops']>200: raise RuntimeError('Profiled step-300 child and projected-parent cap exceed .02 units; stop before deciding training')
    config=dict(protocol_version=2,smoke=args.smoke,seeds=[SEEDS[0]] if args.smoke else list(SEEDS),device=str(device),torch=torch.__version__,hardware=hardware(device),fast_dispatch_confidence_min=fast_dispatch_confidence_min,router_birth_error_max=router_birth_error_max)
    cp=root/'run_config.json'
    if cp.exists() and json.loads(cp.read_text())!=config: raise ValueError('run configuration mismatch; use separate output dirs')
    atomic_json(cp,config)
    results=[run_seed(root,s,device,prof,args.smoke) for s in config['seeds']]
    atomic_json(root/'summary.json',dict(profile=prof,results=results,paired=paired_summary(results),aggregate_decisions=None if args.smoke else aggregate_decisions(results)))


if __name__=='__main__': main()
