"""K8: chronological and frozen bank-only audit. Python >=3.10, stdlib only."""
from __future__ import annotations
import argparse, collections, copy, csv, hashlib, json, random, statistics, time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.request import urlopen

TOTAL, CUT = 5_000_000, 4_000_000
BUCKETS, SLOTS, GROUPS, KEYS, RADIUS = 4096, 8, 4, 8, 5
BOOKS = [
    ("War and Peace", "https://raw.githubusercontent.com/GITenberg/War-and-Peace_2600/master/2600-0.txt"),
    ("Moby Dick", "https://raw.githubusercontent.com/GITenberg/Moby-Dick--Or-The-Whale_2701/master/2701-0.txt"),
    ("The Count of Monte Cristo", "https://raw.githubusercontent.com/GITenberg/The-Count-of-Monte-Cristo_1184/master/1184-0.txt"),
]

def address(suffix: int) -> int:
    h = 2166136261
    for shift in (24,16,8,0):
        h = ((h ^ ((suffix >> shift) & 255)) * 16777619) & 0xffffffff
    return h % BUCKETS

def served_frequencies(freq, memory):
    """Exact integer 3/4 mixture, no rounding or learned parameters."""
    assert len(freq) == 256 and all(isinstance(x, int) and x >= 0 for x in freq)
    total = sum(freq)
    assert total > 0
    if memory is None:
        return tuple(freq), total
    out = list(freq)
    out[memory] += 3 * total
    return tuple(out), 4 * total

@dataclass
class Group:
    label: int
    keys: list[int] = field(default_factory=list)
    pos: int = 0
    neg: int = 0
    raw_neg: int = 0
    outside_diag: int = 0
    active_at: int | None = None
    disabled_at: int | None = None
    active_hits: int = 0
    protected_correct: int = 0
    def matches(self, key):
        return any((key ^ k).bit_count() <= RADIUS for k in self.keys)
    @property
    def active(self):
        return self.active_at is not None and self.disabled_at is None

class Bank:
    def __init__(self):
        self.buckets = [dict() for _ in range(BUCKETS)]
        self.full = 0
        self.bytes90 = None
        self.reject = collections.Counter()
        self.strike_loss = 0
        self.disagreements = 0

    def query(self, key):
        suffix = key & 0xffffffff
        groups = self.buckets[address(suffix)].get(suffix)
        if not groups:
            return None, False
        selected = None
        for g in groups.values():
            if g.active and g.matches(key):
                if selected is not None:
                    return None, True
                selected = g
        return selected, False

    def observe(self, key, label, collection, byte_offset):
        suffix = key & 0xffffffff
        b = self.buckets[address(suffix)]
        gs = b.get(suffix)
        if collection:
            if gs is None:
                if len(b) == SLOTS:
                    self.reject["bucket"] += 1
                    return
                gs = b[suffix] = {}
                if len(b) == SLOTS:
                    self.full += 1
                    if self.bytes90 is None and 10 * self.full >= 9 * BUCKETS:
                        self.bytes90 = byte_offset
            g = gs.get(label)
            if g is None:
                if len(gs) == GROUPS:
                    self.reject["label_group"] += 1
                    return
                g = gs[label] = Group(label)
            if len(g.keys) == KEYS:
                self.reject["frozen_keys"] += 1
            else:
                g.keys.append(key)
            return
        if not gs:
            return
        for g in gs.values():
            # Independently verifying the final frozen union, not a changing subset.
            if len(g.keys) != KEYS:
                continue
            same = g.label == label
            # Disabled groups are never mutated for service; raw/outside counters
            # are independent diagnostic-only tallies, to expose negative starvation.
            match = g.matches(key)
            if not same:
                g.raw_neg += 1
                if not match:
                    g.outside_diag += 1
            if g.disabled_at is not None:
                continue
            if g.active and match:
                g.active_hits += 1
            if same and match:
                g.pos += 1
            elif not same:
                if match:
                    g.disabled_at = byte_offset
                    if g.active_at is not None:
                        self.strike_loss += g.protected_correct
                    continue
                g.neg += 1
            if g.active_at is None and g.pos >= 8 and g.neg >= 8:
                g.active_at = byte_offset

    def groups(self):
        for b in self.buckets:
            yield from b.items()

def fraction(a,b):
    return a/b if b else None

def km_median(observations):
    """(duration, event) pairs; event before censor on equal duration."""
    if not observations:
        return None
    counts = collections.defaultdict(lambda:[0,0])
    for duration,event in observations:
        counts[duration][0 if event else 1] += 1
    survival, risk = 1.0, len(observations)
    for duration,(events,censored) in sorted(counts.items()):
        survival *= 1 - events/risk
        if survival <= 0.5:
            return duration
        risk -= events+censored
    return None

def bank_summary(bank, source_labels, horizon):
    suffixes = list(bank.groups())
    all_groups = [g for _,gs in suffixes for g in gs.values()]
    frozen = [g for g in all_groups if len(g.keys)==KEYS]
    activated = [g for g in all_groups if g.active_at is not None]
    disabled_after = [g for g in activated if g.disabled_at is not None]
    clean = [(s,gs) for s,gs in suffixes if source_labels[s].bit_count()==1]
    insufficient = sum(not any(g.outside_diag >=8 for g in gs.values()) for _,gs in suffixes)
    no_raw = sum(not any(g.raw_neg >=8 for g in gs.values()) for _,gs in suffixes)
    clean_blocked = sum(any(len(g.keys)==KEYS and g.pos>=8 and g.neg<8
                            and g.disabled_at is None for g in gs.values()) for _,gs in clean)
    duration = lambda g: (g.disabled_at if g.disabled_at is not None else horizon)-g.active_at
    med = lambda xs: statistics.median(xs) if xs else None
    return dict(bytes_to_90pct_full=bank.bytes90, buckets_full=bank.full,
        fraction_buckets_full=bank.full/BUCKETS, occupied_suffixes=len(suffixes),
        suffixes_ever_active=sum(any(g.active_at is not None for g in gs.values()) for _,gs in suffixes),
        fraction_suffixes_ever_active=fraction(sum(any(g.active_at is not None for g in gs.values()) for _,gs in suffixes),len(suffixes)),
        groups=len(all_groups), groups_frozen=len(frozen), groups_ever_active=len(activated),
        groups_active_at_end=sum(g.active for g in all_groups),
        groups_vetoed_before_activation=sum(g.disabled_at is not None and g.active_at is None for g in all_groups),
        groups_disabled_after_activation=len(disabled_after),
        first_active_byte=min((g.active_at for g in activated),default=None),
        fraction_suffixes_lt8_outside_negatives=fraction(insufficient,len(suffixes)),
        fraction_suffixes_lt8_raw_negatives=fraction(no_raw,len(suffixes)),
        fraction_frozen_groups_lt8_outside_negatives=fraction(sum(g.outside_diag<8 for g in frozen),len(frozen)),
        clean_suffixes=len(clean), fraction_clean_suffixes=fraction(len(clean),len(suffixes)),
        clean_suffixes_blocked_only_by_negatives=clean_blocked,
        fraction_clean_suffixes_blocked_only_by_negatives=fraction(clean_blocked,len(clean)),
        median_active_survival_km_verification_hits=km_median([(g.active_hits,g.disabled_at is not None) for g in activated]),
        median_active_survival_km_bytes=km_median([(duration(g),g.disabled_at is not None) for g in activated]),
        median_disabled_only_verification_hits=med([g.active_hits for g in disabled_after]),
        median_disabled_only_bytes=med([duration(g) for g in disabled_after]),
        previously_correct_serves_of_later_disabled_groups=bank.strike_loss,
        capacity_rejections=dict(bank.reject), distinct_observed_suffixes=len(source_labels))

class Audit:
    def __init__(self, base):
        self.base=base
        self.q=self.hits=self.errors=self.overrides=self.wrong=self.first_n=self.first_wrong=0
        self.disagreements=0
    def add(self,g,disagree,label):
        self.q+=1
        self.disagreements+=disagree
        if g is None:
            return
        self.hits+=1
        self.errors+=g.label!=label
        if g.label!=self.base:
            self.overrides+=1
            self.wrong+=g.label!=label
            if self.first_n<10000:
                self.first_n+=1
                self.first_wrong+=g.label!=label
    def summary(self):
        return dict(queries=self.q, hits=self.hits, errors=self.errors,
            coverage=fraction(self.hits,self.q), false_accept_rate=fraction(self.errors,self.hits),
            false_accepts_per_10000_hits=(10000*self.errors/self.hits if self.hits else None),
            disagreements=self.disagreements, unigram_base_byte=self.base,
            proxy_actual_overrides=self.overrides, proxy_wrong_overrides=self.wrong,
            proxy_false_override_rate=fraction(self.wrong,self.overrides),
            proxy_first_10000_overrides=self.first_n, proxy_first_10000_wrong=self.first_wrong,
            proxy_false_overrides_per_10000=(10000*self.wrong/self.overrides if self.overrides else None))

def books(cache):
    cache.mkdir(parents=True,exist_ok=True)
    docs, metadata=[],[]
    remaining=TOTAL
    for i,(name,url) in enumerate(BOOKS):
        path=cache/f"book{i}.txt"
        if not path.exists():
            with urlopen(url,timeout=60) as response:
                path.write_bytes(response.read())
        data=path.read_bytes()
        used=data[:remaining]
        docs.append(used)
        metadata.append(dict(name=name,url=url,source_bytes=len(data),used_bytes=len(used),
            source_sha256=hashlib.sha256(data).hexdigest(),used_sha256=hashlib.sha256(used).hexdigest()))
        remaining-=len(used)
        if not remaining:
            break
    if remaining:
        raise ValueError("Insufficient real corpus bytes")
    return docs,metadata

def real_records(docs):
    offset=0
    mask=(1<<128)-1
    for doc in docs:
        if len(doc)>16:
            key=int.from_bytes(doc[:16],"big")
            for i in range(16,len(doc)):
                target=doc[i]
                yield offset+i+1,key,target
                key=((key<<8)|target)&mask
        offset+=len(doc)

class D1:
    def __init__(self,seed):
        rng=random.Random(seed)
        self.pi=list(range(256));rng.shuffle(self.pi)
        self.signatures={(c,k):rng.randbytes(8) for c in range(256) for k in range(5)}
    def record(self,rng,regime,novel=False,noise=.05):
        c=rng.randrange(256);k=4 if novel else rng.randrange(4);j=rng.randrange(2)
        suffix=(5*c+k).to_bytes(4,"big")
        context=self.signatures[c,k]+bytes([j,2*regime])+rng.randbytes(2)+suffix
        y=self.pi[c]^(128*j)^(85*regime)
        if rng.random()<noise:
            y ^= rng.choice((128,85,128^85))
        # Record includes the genuinely random irrelevant prefix (not in key).
        row=rng.randbytes(15)+context+bytes([y])
        assert len(row)==32
        return int.from_bytes(row[15:31],"big"),row[31]
    def records(self,seed):
        rng=random.Random(seed+10000)
        for i in range(TOTAL//32):
            key,label=self.record(rng,int(i>=TOTAL//64))
            yield (i+1)*32,key,label
    def probes(self,seed,n=100000):
        rng=random.Random(seed+20000)
        for _ in range(n):
            novel=rng.random()<0.2
            key,label=self.record(rng,rng.randrange(2),novel)
            yield key,label

def run(records, seed, name, metadata, probes=None):
    start=time.monotonic()
    rng=random.Random(seed+30000)
    bank=Bank(); frozen=None
    history={}; hist=collections.Counter(); late=None; held=None
    queries=0; first_coverage=[]
    for offset,key,label in records:
        if offset>CUT and frozen is None:
            frozen=copy.deepcopy(bank)
            base=min(hist,key=lambda label:(-hist[label],label))
            late,held=Audit(base),Audit(base)
        suffix=key&0xffffffff
        history[suffix]=history.get(suffix,0)|(1<<label)
        if offset<=CUT:
            hist[label]+=1
        else:
            g,d=frozen.query(key)
            held.add(g,d,label)
        g,d=bank.query(key)
        if offset>CUT:
            late.add(g,d,label)
        if g is not None and g.label==label:
            g.protected_correct+=1
        bank.observe(key,label,bool(rng.getrandbits(1)),offset)
        queries+=1
    assert frozen is not None
    result=dict(stream=name,source_bytes=TOTAL,queries=queries,seed=seed,metadata=metadata,
                **bank_summary(bank,history,TOTAL),late_online=late.summary(),
                heldout_frozen=held.summary())
    if probes is not None:
        mixed=Audit(held.base)
        for key,label in probes:
            g,d=frozen.query(key);mixed.add(g,d,label)
        result["heldout_mixed_80_20"]=mixed.summary()
    result["runtime_seconds"]=round(time.monotonic()-start,2)
    return result

def tests():
    # Full key radius + exact suffix, all duplicate slots count; pre-freeze
    # observations, same-label misses and collection negatives do not certify.
    bank=Bank(); key=123; safe=key^(0x3f<<32); near=key^(0x1f<<32)
    for i in range(7): bank.observe(key,7,True,i)
    for i in range(20): bank.observe(key,7,False,10+i)
    g=next(iter(bank.groups()))[1][7]
    assert g.pos==0 and len(g.keys)==7
    bank.observe(key,7,True,31)
    bank.observe(safe,7,True,32)
    assert g.keys==[key]*8
    for i in range(8): bank.observe(near,7,False,40+i)
    for i in range(7): bank.observe(safe,8,False,50+i)
    assert not g.active and g.pos==8 and g.neg==7
    bank.observe(safe,8,False,58)
    assert g.active and bank.query(near)[0] is g and bank.query(key^1)[0] is None
    bank.observe(near,8,True,59)
    assert g.active
    bank.observe(near,8,False,60)
    assert not g.active and g.disabled_at==60 and g.active_hits==1
    for i in range(10): bank.observe(key,7,False,61+i)
    assert not g.active
    # Disagreement abstains even if one group matches more keys.
    b=Bank(); b.buckets[address(key)][key]={1:Group(1,[key]*8,active_at=1),
                                               2:Group(2,[key]*8,active_at=1)}
    assert b.query(key)==(None,True)
    b=Bank()
    collisions=[s for s in range(100000) if address(s)==0][:9]
    assert len(collisions)==9
    for s in collisions: b.observe(s,0,True,1)
    assert len(b.buckets[0])==8 and b.reject["bucket"]==1
    for y in range(1,5): b.observe(collisions[0],y,True,2)
    assert b.reject["label_group"]==1
    f=[1]*256; out,total=served_frequencies(f,42)
    assert sum(out)==total==1024 and out[42]==769 and max(range(256),key=out.__getitem__)==42
    assert served_frequencies(f,None)==(tuple(f),256)
    assert km_median([(1,True),(2,False)])==1 and km_median([(0,False)]) is None
    print("Unit checks passed",flush=True)

def write_results(results,dest):
    dest.mkdir(parents=True,exist_ok=True)
    (dest/"results.json").write_text(json.dumps(results,indent=2)+"\n")
    rows=[]
    for r in results:
        row={k:v for k,v in r.items() if not isinstance(v,(dict,list))}
        for section in ("late_online","heldout_frozen","heldout_mixed_80_20","capacity_rejections"):
            for k,v in r.get(section,{}).items(): row[f"{section}.{k}"]=v
        rows.append(row)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (dest/"results.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fields);writer.writeheader();writer.writerows(rows)

def main(dest=Path("k8-results"),cache=Path("k8-cache"),seed=101):
    tests()
    docs,metadata=books(cache)
    d1=D1(seed)
    results=[]
    for name,records,meta,probes in [
        ("real_gutenberg",real_records(docs),metadata,None),
        ("synthetic_d1_1bit_5pct",d1.records(seed),{"record_bytes":32,"noise_probability":.05,
            "regime_switch_bytes":2_500_000,"subtype_flag":1,"regime_flag":2,"generator_seed":seed},d1.probes(seed))]:
        print("Running",name,flush=True)
        result=run(records,seed,name,meta,probes)
        results.append(result)
        write_results(results,dest)
        print(json.dumps(result,indent=2),flush=True)
    return results

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=Path("k8-results"))
    p.add_argument("--cache",type=Path,default=Path("k8-cache"))
    p.add_argument("--seed",type=int,default=101)
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test: tests()
    else: main(args.output,args.cache,args.seed)
