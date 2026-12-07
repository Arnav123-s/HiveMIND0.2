import math
import random

import numpy as np
import torch

from training.experiments import hive_deciding as h


def test_panels_are_disjoint_even_when_markers_removed():
    splits=[h.panel(s,20) for s in ('cal','anchor','fresh','test')]
    groups=[{h.strip(r.prompt) for r in rows} for rows in splits]
    assert all(not x&y for i,x in enumerate(groups) for y in groups[i+1:])
    assert len(h.panel('test',4096,families=('mul',))) < 1000
    assert all(int(h.strip(r.prompt).split('|')[1])<10 for r in splits[-1] if r.family=='mul')
    stress=h.stressed(splits[-1]); assert not groups[0]&{r.prompt for r in stress}


def test_router_inputs_do_not_use_answer_or_family():
    rows=h.stream('mix5',random.Random(1)); x,y,last=h.batch(rows,'cpu','root')
    changed=[(t,p,'deliberately false answer',c) for t,p,_,c in rows]
    x2,y2,last2=h.batch(changed,'cpu','root')
    assert torch.equal(x,x2) and torch.equal(last,last2) and torch.equal(y,y2)
    assert all(x[i,last[i]]==ord('=') for i in range(len(rows)))


def test_versioned_index_atomic_regroup_and_rollback():
    ix=h.Index(71); root=ix.versions[0]; original=ix.coordinate(['1|2']).copy()
    assert not ix.birth('grammar',False,True,['a child'])
    assert ix.active==0 and len(ix.versions)==1
    assert ix.birth('grammar',True,True,['a child'])
    v1=ix.versions[1]; assert len(v1)==6
    ix.rollback(0); assert ix.versions[ix.active]==root
    ix.rollback(1); assert ix.versions[ix.active]==v1
    candidate=[(t,3 if t in ('add','sub') else d) for t,d in v1]
    assert not ix.subsumes(candidate,lambda t: True,lambda t,table: t!='sub')
    assert ix.active==1 and len(ix.versions)==2
    measured=[]; replayed=[]
    assert ix.subsumes(candidate,lambda t: measured.append(t) or True,lambda t,table: replayed.append(t) or True)
    assert set(measured)==set(replayed)=={'add','sub'}
    assert np.array_equal(original,ix.coordinate(['1|2']))
    assert not ix.subsumes([(t,4) for t,d in v1],lambda t: True,lambda *a:True)


def test_inventory_and_inverse_check():
    for dim,w in [(32,36864),(64,147456),(160,921600)]:
        model=h.lab.Tiny(dim); item=h.inventory(model,'body'); assert item['body_weights']==w and item['packed_body_bytes']==w//8
        assert item['head_bytes']==0
    assert h.inverse_valid('add','1|2','3') and not h.inverse_valid('sub','1|2','3')
    assert h.inverse_valid('mul','10|2','20') and not h.inverse_valid('mul','10|2','21')


def test_resume_same_binary_state(tmp_path):
    torch.set_num_threads(1); cpu=torch.device('cpu')
    a,ap=h.train(tmp_path,'all','add',64,101,3,cpu)
    _,part=h.train(tmp_path,'part','add',64,101,3,cpu,stop_at=1)
    b,bp=h.train(tmp_path,'tail','add',64,101,3,cpu,initial=part,start_at=1)
    assert all(torch.equal(x,y) for x,y in zip(a.state_dict().values(),b.state_dict().values()))
    assert all(torch.equal(x,y) for x,y in zip(torch.load(ap,weights_only=True)['trainer']['state'],torch.load(bp,weights_only=True)['trainer']['state']))


def test_probe_has_deliberate_misroute_positive():
    torch.set_num_threads(1); model=h.lab.Tiny(64); rows=h.panel('cal',4,families=h.TASKS)
    probe,threshold,rec=h.probe_fit(model,'add',rows)
    assert rec['deliberate_misroutes']==16 and rec['positives']>=16
    assert math.isfinite(threshold)
    assert probe.frozen_state['weight'].shape==(120,2)


def test_kill_precedes_pass():
    assert h.classify(1,lambda x: True,lambda x: True)=='kill'
    assert h.fast_dispatch_confidence_min==.85 and h.router_birth_error_max==.15


def test_parent_dispatch_changes_actual_primary_and_runner():
    rank=['add','sub','mul','logic','copyrev']; leaves=('add','sub')
    assert h.parent_dispatch(('add','sub'),rank,leaves,1)==('sub','add')
    assert h.parent_dispatch(('add','sub'),rank,leaves,2)==('mul','logic')
    assert h.parent_dispatch(('add','mul'),rank,leaves,2)==('mul','logic')
    assert h.parent_dispatch(('grammar','add'),rank,leaves,2)==('grammar','mul')


def test_matched_hard_negatives_are_genuine_and_split_disjoint():
    train=h.common_hard_rows('cal',12); audit=h.common_hard_rows('fresh',12)
    assert len(train)==len(audit)==36
    assert not {h.strip(r.prompt) for r in train}&{h.strip(r.prompt) for r in audit}
    for i in range(0,len(audit),3):
        group=audit[i:i+3]
        assert {r.family for r in group}=={'add','sub','mul'}
        assert len({h.strip(r.prompt) for r in group})==1
        assert len({r.answer for r in group})==3


def test_index_parent_gate_runs_every_callback_before_publication():
    ix=h.Index(1); old=ix.versions[0]; seen=[]
    candidate=tuple((t,d+int(t in ('add','sub'))) for t,d in old)
    def check(t):
        assert ix.active==0 and len(ix.versions)==1
        seen.append(('anchor',t)); return t!='add'
    def replay(t,table):
        assert ix.active==0 and table==candidate
        seen.append(('replay',t)); return True
    assert not ix.subsumes(candidate,check,replay,parent=('p',('add','sub')))
    assert seen==[('anchor','add'),('anchor','sub'),('replay','add'),('replay','sub')]
    assert ix.parents==[()] and ix.versions==[old]
    assert ix.subsumes(candidate,lambda _:True,lambda *_:True,parent=('p',('add','sub')))
    assert ix.parents[ix.active]==(('p',('add','sub')),)
    ix.rollback(0); assert ix.parents[ix.active]==()
    ix.rollback(1); assert ix.parents[ix.active]==(('p',('add','sub')),)


def test_real_cascade_subsumes_success_and_failure(tmp_path,monkeypatch):
    """Use controlled model outputs, but real Hive.route and event gates.

    Smoke separately runs actual trained weights. Here an intentionally bad
    parent must fail and an accurately classifying parent must commit.
    """
    def rows(split,n,families=h.TASKS):
        return [h.Row(t,h.lab.MIX_MARKERS[t]+f'{t}:{split}{i}','ok') for t in families for i in range(n)]
    monkeypatch.setattr(h,'panel',rows)
    monkeypatch.setattr(h,'common_hard_rows',lambda *args:[])
    def family(p): return h.strip(p).split(':')[0]
    root=object()
    def solve(model,prompts,**kwargs):
        n=len(prompts); logits=np.zeros((n,kwargs.get('classes') or 1))
        if model is root:
            for i,p in enumerate(prompts):
                j=h.TASKS.index(family(p)); logits[i,j]=20; logits[i,(j+1)%5]=5
        return ['ok']*n,np.zeros((n,120)),logits,np.ones(n)
    monkeypatch.setattr(h,'solve',solve)
    overlap={t:{'earned':('sub',) if t=='add' else ('add',),'revoked':False} for t in h.TASKS}
    profile={'measurements':{'64':{'mean_step_flops':5e9}}}
    for good in (False,True):
        class ControlledParent(h.ProjectedParent):
            def predict(self,index,prompts):
                return np.array([('add','sub').index(family(p)) if family(p) in ('add','sub') else 2 for p in prompts]) if good else np.zeros(len(prompts),dtype=int)
        monkeypatch.setattr(h.ProjectedParent,'fit',classmethod(lambda cls,*args:ControlledParent({'estimated_flops':1,'steps':5})))
        hive=h.Hive.__new__(h.Hive); hive.index=h.Index(7); hive.root=root; hive.g0=object(); hive.child=None; hive.temp=1.
        hive.parent_routers={}; hive.cells={t:object() for t in h.TASKS}; hive.probes={t:(lambda x:np.zeros((len(x),2)),.5) for t in h.TASKS}
        hive.index.coordinates={t:np.zeros(32) for t in h.TASKS}
        dest=tmp_path/str(good); dest.mkdir()
        event=h.subsumes_event(hive,overlap,rows('cal',4),4,7,5,dest,profile)
        assert event['committed']==good and event['rollback_identical']
        assert event['prior_trace_sha256']==event['rollback_trace_sha256']
        assert event['candidate_trace_sha256']!=event['prior_trace_sha256']
        assert set(event['root_replay'])==set(h.TASKS)
        assert all(r['root_paths']==r['N'] for r in event['root_replay'].values())
        assert hive.index.active==int(good) and len(hive.index.versions)==1+int(good)
        assert bool(hive.parent_routers)==good and not hive.index.incubating
        assert bool(event['failed_checks'])!=good
        route=hive.route([rows('fresh',1)[0].prompt])
        assert any(t.startswith('subsumes:') for t in route['trace'][0])==good
