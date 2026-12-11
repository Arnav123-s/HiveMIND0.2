"""Locked §2.3 / Appendix A Ref8 data-only separation test.

Span-count bootstrapping is algebraically identical to the reference loops;
all fit bytes, suffix/tie rules, bootstrap draws and thresholds are unchanged.
"""
from collections import Counter
import random
from . import gates

CTX,SPANS,TARGETS=8,32,1024
T=200_000; BOOT=2000; BOOT_SEED=12
TAU_POINT=.25; TAU_UPPER=.50

class Ref8:
    def __init__(self,fit):
        self.best=[]
        for k in range(CTX+1):
            cnt=Counter(fit[i-k:i+1] for i in range(k,len(fit)))
            best={}
            for gram,c in cnt.items():
                ctx,nxt=gram[:k],gram[k]; old=best.get(ctx)
                if old is None or c>old[1] or (c==old[1] and nxt<old[0]): best[ctx]=(nxt,c)
            self.best.append({ctx:v[0] for ctx,v in best.items()})
    def predict(self,c):
        for k in range(CTX,-1,-1):
            p=self.best[k].get(c[len(c)-k:] if k else b'')
            if p is not None: return p
        return 0

def hits(model,stream,spans):
    return [[model.predict(stream[t-CTX:t])==stream[t] for t in span] for span in spans]

# Rounded outputs as printed by the locked appendix, including the power check.
REFERENCE={
 'B2':(.3726,0.,0.,'PASS'), "A'":(.6254,1.,1.,'FAIL'),
 'gutenberg/austen-sense.txt':(.4022,.117,.163,'PASS'), 'gutenberg/bible-kjv.txt':(.2576,-.455,-.344,'PASS'),
 'gutenberg/chesterton-brown.txt':(.3114,-.242,-.170,'PASS'), 'gutenberg/chesterton-thursday.txt':(.3450,-.109,-.037,'PASS'),
 'gutenberg/edgeworth-parents.txt':(.4075,.138,.209,'PASS'), 'gutenberg/melville-moby_dick.txt':(.3326,-.158,-.079,'PASS'),
 'gutenberg/milton-paradise.txt':(.2659,-.422,-.332,'PASS'), 'gutenberg/whitman-leaves.txt':(.2742,-.389,-.296,'PASS'),
 'MIX50':(.6070,.927,.992,'FAIL')}

def run(fixture):
    a,b=fixture.streams['A'],fixture.streams['B']; spans=fixture.panels['A']; L=len(a)
    emma=fixture.docs[fixture.roles['A']['shard_id']]; sense=fixture.streams['D'];
    gates.require(len(a[:T])==len(b[:T])==len(b[T:2*T])==len(emma[L:L+T])==T,'separation fit budget')
    fa=hits(Ref8(a[:T]),a,spans); fb=hits(Ref8(b[:T]),a,spans)
    s=[[x and not y for x,y in zip(aa,bb)] for aa,bb in zip(fa,fb)]
    at_risk=[sum(x) for x in s]; full=list(range(SPANS))
    sources={'B2':b[T:2*T],"A'":emma[L:L+T]}
    elig=[m['shard_id'] for m in fixture.manifest['shards_in_upstream_manifest_order'] if m['structurally_eligible']]
    gates.require(elig[:3]==[fixture.roles[x]['shard_id'] for x in 'ABD'],'D pinned first eligible')
    for name in elig[2:]: sources[name]=fixture.docs[name][:T]
    em2=emma[L+T:L+T+T//2]; se2=sense[:T//2]
    gates.require(len(em2)==len(se2)==T//2,'power fit source too short')
    sources['MIX50']=b''.join(em2[i:i+4096]+se2[i:i+4096] for i in range(0,T//2,4096))[:T]
    cov={}
    for name,fit in sources.items():
        gates.require(len(fit)==T,'unequal fit budget')
        h=hits(Ref8(fit),a,spans)
        cov[name]=[sum(x and y for x,y in zip(hs,ss)) for hs,ss in zip(h,s)]
    rng=random.Random(BOOT_SEED); boots=[[rng.randrange(SPANS) for _ in range(SPANS)] for _ in range(BOOT)]
    indices=[full]+boots
    def k(name,idx):
        den=sum(at_risk[j] for j in idx)
        gates.require(den>0,'separation resample lacks at-risk targets: UNASSESSED')
        return sum(cov[name][j] for j in idx)/den
    den=[k("A'",idx)-k('B2',idx) for idx in indices]
    p5=sorted(den[1:])[int(.05*BOOT)]
    gates.require(p5>0 and all(x!=0 for x in den),'D separation denominator unidentified: UNASSESSED')
    rows={}
    for name in sources:
        sig=[(k(name,ix)-k('B2',ix))/d for ix,d in zip(indices,den)]
        up=sorted(sig[1:])[int(.95*BOOT)]
        rows[name]={'kappa':k(name,full),'sigma':sig[0],'upper95':up,'verdict':gates.PASS if sig[0]<=TAU_POINT and up<=TAU_UPPER else gates.FAIL}
    totals={'fit_on_A':sum(map(sum,fa)),'fit_on_B':sum(map(sum,fb)),'at_risk':sum(at_risk)}
    rounded={name:(round(r['kappa'],4),round(r['sigma'],3),round(r['upper95'],3),r['verdict']) for name,r in rows.items()}
    reference_match=totals=={'fit_on_A':18942,'fit_on_B':17567,'at_risk':4351} and round(den[0],4)==.2528 and round(p5,4)==.2234 and rounded==REFERENCE
    d=fixture.roles['D']['shard_id']; status=gates.PASS if reference_match and rows[d]['verdict']==gates.PASS and rows['MIX50']['verdict']==gates.FAIL else gates.FAIL
    receipt={'status':status,'reference_match':reference_match,'fit_budget':T,'bootstrap_count':BOOT,'bootstrap_seed':BOOT_SEED,
             'totals':totals,'denominator':den[0],'denominator_bootstrap_p5':p5,'rows':rows,'rounded_reference':rounded,'pinned_D':d,
             'D_sigma':rows[d]['sigma'],'power_failed_as_required':rows['MIX50']['verdict']==gates.FAIL,'at_risk_per_span':at_risk,'coverage_hits_per_span':cov}
    print('§2.3 Ref8 totals:',totals,'denominator',round(den[0],4),'boot 5%',round(p5,4),flush=True)
    for name,r in rounded.items(): print(name,*r,flush=True)
    print('§2.3 reference match / D separation / power:',reference_match,status,receipt['power_failed_as_required'],flush=True)
    return receipt
