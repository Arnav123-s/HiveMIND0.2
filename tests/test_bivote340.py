import random
from collections import Counter

import numpy as np
import pytest
import torch

from training.experiments.bivote340.stream import counts, BASE, RESIDUAL, DOMAINS
from training.experiments.bivote340.run import Engine, REAL, SMALL, RECIPE
from training.experiments import train as CH


def test_systematic_marginals():
    rng=random.Random(117)
    n=100000
    totals=np.zeros(5,dtype=int)
    extras=np.zeros(5,dtype=int)
    for _ in range(n):
        c=np.array(counts(rng))
        assert np.all((c>=BASE)&(c<=np.array(BASE)+1))
        totals+=c; extras+=c-BASE
    target=np.array(RESIDUAL)/100
    np.testing.assert_allclose(extras/n,target,atol=.006)
    print("marginals", extras/n, "shares", totals/(12*n))


def test_production_shape():
    CH.CTX=1024
    with torch.device("meta"):
        m=CH.Tiny(layers=12,dim=1536,heads=24,rotary=True)
    assert m.heads==24 and m.ctx==1024 and m.d//m.heads==64
    assert sum(p.numel() for p in m.parameters())==340208640
    assert sum(l.weight.numel() for l in m.qlinears())==339738624
    assert m.tok.weight.numel()==393216


class Toy(torch.nn.Module):
    """Independent per-position logits for exact gradient aggregation checks."""
    def __init__(self):
        super().__init__()
        self.d=2
        self.tok=torch.nn.Embedding(256,2,dtype=torch.float64)
        with torch.no_grad():
            self.tok.weight.zero_()
            self.tok.weight[0,0]=8
            self.tok.weight[1,1]=8
    def hidden(self,x):
        return torch.nn.functional.one_hot(x,2).to(torch.float64)


def test_global_step_size_gate_mean_and_partition():
    # All targets correct and confident in first half, all wrong in second.
    # A real-sized 12288 target step; nonlinearity is applied to global mean,
    # not to independently thresholded device updates.
    m=Toy()
    x=torch.zeros((12,1024),dtype=torch.long)
    y=x.clone(); y[6:]=1
    loss,rho,scale=CH.chunked_margin_gated_loss(m,x,y)
    loss.backward(); full=m.tok.weight.grad.clone()
    assert rho==pytest.approx(.525)
    assert scale==1.
    m.zero_grad()
    rs=[]
    for a,b in ((x[:6],y[:6]),(x[6:],y[6:])):
        l,r,s=CH.chunked_margin_gated_loss(m,a,b)
        (l/2).backward(); rs.append(r)
    assert rs[0]==pytest.approx(.05) and rs[1]==pytest.approx(1.)
    torch.testing.assert_close(m.tok.weight.grad,full,rtol=1e-12,atol=1e-12)
    _,rho,s=CH.chunked_margin_gated_loss(m,x,x)
    assert rho==pytest.approx(.05) and s==pytest.approx(.35)
    print("real-token gate",rs,rho,s, "max grad error",
          float((m.tok.weight.grad-full).abs().max()))


def test_margin_fail_closed():
    e=Engine(SMALL,torch.device("cpu"))
    e.trainer.margin_scale=None
    with pytest.raises(RuntimeError,match="MARGIN GATE"): e.assert_recipe()


def test_counter_threshold_reset_and_gate(monkeypatch):
    e=Engine(SMALL,torch.device("cpu")); t=e.trainer
    # On-grid states, force opposite votes at threshold.  NS3 identity
    # isolates counter/gate behavior (production NS3 covered by golden tests).
    monkeypatch.setattr(CH,"ns3",lambda g,*_:g)
    for i,m in enumerate(t.layers):
        t.bits[i].zero_(); t.evid[i].fill_(63); m.weight.grad=-torch.ones_like(m.weight)
    for p in e.shared().values(): p.grad=torch.zeros_like(p)
    t.margin_scale=.35
    t.finish(done=0.)
    for b,c in zip(t.bits,t.evid):
        assert torch.all(b==1) and torch.all(c==32)
    # 1 step of leak, no windowed counters; stochastic rounding confines
    # 32*(1-.35*.02) to {31,32}. No threshold crossing in same direction.
    for m in t.layers: m.weight.grad=torch.zeros_like(m.weight)
    t.finish(done=0.)
    for b,c in zip(t.bits,t.evid):
        assert torch.all(b==1) and torch.all((c==31)|(c==32))


def _collective_worker(rank, rendezvous, out):
    # Real Gloo SUM, not a mock of all_reduce. Same fixture in both worlds.
    from training.experiments.bivote340 import run
    torch.set_num_threads(2)
    if rendezvous is not None:
        torch.distributed.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        m=Toy()
        x=torch.zeros((12,8),dtype=torch.long)
        y=x.clone(); y[6:]=1
        rows=12//run.world()
        sl=slice(rank*rows,(rank+1)*rows)
        loss,rho,_=CH.chunked_margin_gated_loss(m,x[sl],y[sl])
        (loss/run.world()).backward()
        grad=run.all_sum(m.tok.weight.grad)
        gate=run.all_sum(torch.tensor(rho/run.world(),dtype=torch.float64))
        global_loss=run.all_sum(loss.detach()/run.world())
        probe=run.aggregation_probe(torch.device("cpu"))
        torch.save(dict(grad=grad,gate=gate,loss=global_loss,probe=probe),out/f"rank{rank}.pt")
    finally:
        if torch.distributed.is_initialized(): torch.distributed.destroy_process_group()


def test_single_rank_matches_actual_two_rank_aggregation(tmp_path):
    single=tmp_path/"single"; single.mkdir()
    dual=tmp_path/"dual"; dual.mkdir()
    _collective_worker(0,None,single)
    torch.multiprocessing.spawn(_collective_worker,args=((tmp_path/"gloo-init").as_uri(),dual),nprocs=2,join=True)
    expected=torch.load(single/"rank0.pt",weights_only=True)
    for rank in range(2):
        actual=torch.load(dual/f"rank{rank}.pt",weights_only=True)
        for key in ("grad","gate","loss"):
            torch.testing.assert_close(actual[key],expected[key],rtol=1e-12,atol=1e-12)
        assert actual["probe"]["world"]==2 and expected["probe"]["world"]==1
        assert actual["probe"]["forced_flips"]==expected["probe"]["forced_flips"]>0
        assert actual["probe"]["counter_reset"]==expected["probe"]["counter_reset"]==32


def test_bounded_heldout_fixed_target_budget(tmp_path):
    import json
    from training.experiments.bivote340 import run

    # Multi-document, multi-shard, multibyte data; skip empty/one-byte docs;
    # truncate the final document. A later shard must never be opened.
    held={}
    documents=["", "x", "é"*1000, "abcde"*1000, "z"*5000]
    for domain in DOMAINS:
        files=[]
        for i,rows in enumerate((documents[:3],documents[3:])):
            path=tmp_path/f"{domain}-{i}.jsonl"
            path.write_text("".join(json.dumps(row)+"\n" for row in rows))
            files.append(dict(path=path.name))
        held[domain]=files+[dict(path="must-not-read.jsonl")]
    manifest=tmp_path/"manifest.json"
    manifest.write_text(json.dumps(dict(held=held)))
    first=run.bounded_heldout(manifest)
    random.seed(917); np.random.seed(63); torch.manual_seed(22)
    second=run.bounded_heldout(manifest)
    assert first==second and set(first)==set(DOMAINS)
    for docs in first.values():
        assert len(docs)==3
        assert sum(len(data)-1 for _,data in docs)==run.EVAL_TOKENS_PER_DOMAIN==8192
        assert docs[-1][1]==b"z"*(8192-1999-4999+1)
    held["crypto"]=held["crypto"][:1]
    manifest.write_text(json.dumps(dict(held=held)))
    with pytest.raises(RuntimeError,match="heldout crypto has only 1999 of 8192"):
        run.bounded_heldout(manifest)


def test_final_checkpoint_survives_scoring_failure(tmp_path, monkeypatch):
    import json
    import sys
    from training.experiments.bivote340 import fixture, run
    from training.experiments.bivote340.stream import sha256
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    fixture.main(tmp_path/"corpus")
    manifest=tmp_path/"corpus"/"prepared"/"manifest.json"
    out=tmp_path/"run"
    def fail_scoring(eng, manifest, tokens_per_domain):
        assert eng.step_n==16
        state=run.read_checkpoint(out,"final")
        assert state["model"]["step"]==16
        receipt=json.loads((out/"inference.json").read_text())
        assert receipt["step"]==16 and sha256(out/receipt["path"])==receipt["sha256"]
        # Actual scoring uses precisely the fixture budget on every domain.
        ev=original_evaluate(eng,manifest,tokens_per_domain)
        assert all(v["bytes"]==tokens_per_domain for v in ev["domains"].values())
        assert ev["pooled_bpb"]==pytest.approx(sum(v["bits"] for v in ev["domains"].values())/(5*tokens_per_domain))
        raise RuntimeError("simulated scoring failure")
    original_evaluate=run.evaluate
    monkeypatch.setattr(run,"evaluate",fail_scoring)
    monkeypatch.setattr(sys,"argv",["run","--mode","smoke","--manifest",str(manifest),"--out",str(out)])
    with pytest.raises(RuntimeError,match="simulated scoring failure"):
        run.main()
    assert run.read_checkpoint(out,"final")["model"]["step"]==16
