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
