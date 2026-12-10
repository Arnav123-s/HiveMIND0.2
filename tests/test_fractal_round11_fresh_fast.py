"""Exactness checks for measurement-only native acceleration."""
from random import Random

from training.fractal import round9, round9_codec, round11_allocate as allocator
from training.fractal.round6_part_b import Option
from training.fractal.round11_fresh_fast import (
    _python_extension, accelerated_allocator, counting_candidates,
)


def test_native_hybrid_integer_price_matches_original():
    rng = Random(112026)
    native = _python_extension().hybrid_bits
    for population in (0,1,2,3,10,20,50,100,170,220,225):
        for _ in range(50):
            d=sum(1<<i for i in rng.sample(range(225),population))
            b=rng.getrandbits(31)
            count=rng.randrange(257)
            assert native(b,d,count,16)==round9_codec.hybrid_bits(b,d,count,16)
            assert native(0,d,count,16)==round9_codec.hybrid_bits(0,d,count,16)


def test_native_candidate_all_histories_match_exact_original_in_each_mode():
    fixture=round9.streams()["S1"][:12]
    for persistent in (False,True):
        for force_single in (False,True):
            orig=allocator.counting_candidates(fixture,persistent_boundary=persistent,force_single=force_single)
            fast=counting_candidates(fixture,persistent_boundary=persistent,force_single=force_single)
            assert orig.rows==fast.rows


def test_native_fixed_table_dp_full_width_cost_and_ties():
    rng=Random(115)
    labels=tuple("jagged" if i%5==0 else "parity" for i in range(32))
    tables={"Frozen3":(15,)*3,"Frozen24":(15,)*24}
    for k in range(3):
        rows=tuple(tuple(Option(name,"0"*rng.randint(4,60),tuple(range(score)))
                         for name,score in [("raw",5),("fallback2",3),("Frozen3",5),
                                            ("CodedFrozen24",5),("fallback0",1),
                                            ("KT3",5),("KT3",5),("KT3",5)]) for _ in labels)
        n=1; priced=[]
        for f in labels:
            counts={}
            if f=="jagged":
                counts={i:Option("StreamKT24", "0"*rng.randint(3,50),tuple(range(5)))
                        for i in range(n) if rng.randrange(5)}
                n*=2
            priced.append(counts)
        for budget in (500,750,1000):
            orig=allocator.solve(rows,labels,tables,budget,counting=allocator.CountingCandidates(priced),min_score=153)
            with accelerated_allocator():
                fast=allocator.solve(rows,labels,tables,budget,counting=allocator.CountingCandidates(priced),min_score=153)
            assert fast==orig


def test_native_improved_large_history_prices_match_original():
    from training.fractal import round10_codec, round7_codec, round11_codec
    fixture=round9.streams()["S1"]
    fast=counting_candidates(fixture,persistent_boundary=True)
    previous=[]
    rng=Random(116)
    ntested=0
    for slot,(label,grid) in enumerate(fixture):
        if label!="jagged":
            continue
        n=1<<len(previous)
        histories={0,n-1,*[rng.randrange(n) for _ in range(25)]}
        symbols=tuple(round10_codec.context_symbols(grid,24))
        boundary,_=round7_codec.transform(grid)
        for h in histories:
            prior=round11_codec.fresh_weights()
            bw=round11_codec.fresh_boundary_weights()
            for j,old in enumerate(previous):
                if h & (1<<j):
                    for c,d in round10_codec.context_symbols(old,24):
                        prior[c][d]+=2
                    round11_codec.advance_boundary(bw,round7_codec.transform(old)[0])
            expected=round11_codec.counting_candidate(boundary,symbols,prior,
                         persistent_boundary_weights=bw)
            actual=fast[slot].get(h)
            assert (actual.record if actual is not None else None)==(
                expected if 3<=len(expected)<=258 else None)
            ntested+=1
        previous.append(grid)
    assert ntested>200
