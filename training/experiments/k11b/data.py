"""Locked K11 corpus, exact occurrence receipts and K9 integer reservoir.

v5 samples the FULL raw D train prefix, not the prior 9-byte eligibility view.
Natural ambiguous continuations remain genuine per-occurrence labels.
"""
import array
import collections
import hashlib
import json
import random
import struct
import sys
import zipfile
from pathlib import Path
from . import gates
from training.experiments import core_k11_pin_corpus as pin

HERE=Path(__file__).resolve().parent.parent
MANIFEST_SHA='dd2fdfc4775366a6f7d9cea56849091088f2c2961c2a7bac6a8fbb51843a120a'
CERT_SHA='0a6571a138aee9d5334f788408e8d79267962d49f75076eecb802b8445a1a8cf'
SPEC_SHA='b52eea05c752d2a31f957922238f5d41a75a55b4d0b97106b284dc5417882a53'
TRAINER_SHA='69cf564a4bfaafc946ae0b0ec2c9b75ce4cad8742d0e8d00a9f8029f65cf7553'
CTX=8; WIDTH=9; BATCH=64; STEPS=400; TOTAL=800; CAP=4096; N_OCC=STEPS*BATCH; EVERY=16
BANK_RNG_OFFSET=900000; D_RNG_OFFSET=910000; P_RNG_OFFSET=920000
EMPTY_HASH=hashlib.sha256(b'').hexdigest()


def sha(x): return hashlib.sha256(x).hexdigest()
def jbytes(o): return (json.dumps(o,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
def write_json(p,o):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_bytes(jbytes(o)); tmp.replace(p)
def load_json(p): return json.loads(Path(p).read_text())

def audit_window(doc,begin,w):
    gates.require(len(w)==WIDTH and begin>=0 and begin+WIDTH<=len(doc),'document window boundary')
    for prefix in range(1,WIDTH):
        gates.require(w[:prefix]==doc[begin:begin+prefix] and w[prefix]==doc[begin+prefix], 'causal provenance mismatch')
    return CTX


def u64_digest(values):
    h=hashlib.sha256()
    for n in values: h.update(struct.pack('<Q',n))
    return h.hexdigest()

def verify_locked_files():
    for name,digest in [('core_k11_corpus_manifest.json',MANIFEST_SHA),('core_k11_disjointness.json',CERT_SHA),('K12_V5_K11B.md',SPEC_SHA),('micro_lab.py',TRAINER_SHA)]:
        gates.require(sha((HERE/name).read_bytes())==digest,'locked file hash mismatch: '+name)


class Fixture:
    def __init__(self, archive, package_xml=None, *, all_shards=True):
        verify_locked_files()
        self.manifest=load_json(HERE/pin.MANIFEST_FILENAME); self.cert=load_json(HERE/pin.CERTIFICATE_FILENAME)
        gates.require(self.cert['manifest_sha256']==MANIFEST_SHA,'corpus receipt chain')
        raw=Path(archive).read_bytes()
        gates.require(sha(raw)==self.manifest['corpus']['archive']['sha256']==pin.ARCHIVE_SHA256,'archive SHA-256 mismatch')
        gates.require(pin.git_blob_sha1(raw)==pin.ARCHIVE_GIT_BLOB,'archive Git blob mismatch')
        if package_xml is not None:
            xd=Path(package_xml).read_bytes(); gates.require(sha(xd)==pin.XML_SHA256 and pin.git_blob_sha1(xd)==pin.XML_GIT_BLOB,'package metadata mismatch')
        self.docs={}; self.member_receipts=[]
        import io
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            gates.require(z.testzip() is None,'ZIP CRC mismatch')
            entries=[e for e in z.infolist() if e.filename.startswith('gutenberg/') and e.filename.endswith('.txt') and not e.is_dir()]
            expected=self.manifest['shards_in_upstream_manifest_order']
            gates.require([e.filename for e in entries]==[m['shard_id'] for m in expected], 'corpus member order mismatch')
            gates.require(len({e.filename for e in z.infolist()})==len(z.infolist()),'duplicate ZIP member')
            for e,m in zip(entries,expected):
                d=z.read(e); digest=sha(d)
                gates.require(len(d)==m['bytes'] and digest==m['sha256'] and f'{e.CRC:08x}'==m['zip_crc32_hex'], 'shard hash/size mismatch: '+e.filename)
                self.docs[e.filename]=d
                self.member_receipts.append({'shard_id':e.filename,'bytes':len(d),'sha256':digest})
            readme=z.read('gutenberg/README'); gates.require(sha(readme)==self.manifest['corpus']['upstream_readme']['sha256'],'README hash mismatch')
        self.roles=self.manifest['roles']; self.streams={}; self.cuts={}; self.panels={}; self.panel_offsets={}; self.panel_set={}
        for a,r in self.roles.items():
            doc=self.docs[r['shard_id']]; lo,hi=r['member_range']; s=doc[lo:hi]
            gates.require(sha(s)==r['stream_sha256'] and sha(doc)==r['upstream_document_sha256'],'role stream/source mismatch')
            cut=r['train_range_stream_local'][1]; n=len(s)
            gates.require(cut==pin.train_cut(n) and r['heldout_reserve_range_stream_local']==[cut,n], 'cut mismatch')
            self.streams[a]=s; self.cuts[a]=cut
            layout=self.cert['reference_old_v2_context_and_panel_audit']['roles'][a]['panel_spans']
            gates.require(layout==pin.panel_spans(n),'panel offsets differ from K11 receipt')
            self.panels[a]=[list(range(*sp['target_range'])) for sp in layout]
            self.panel_offsets[a]=[t-CTX for span in self.panels[a] for t in span]
            self.panel_set[a]=set(self.panel_offsets[a]); gates.require(len(self.panel_set[a])==32768,'panel overlap')
            gates.require(all(cut<=i and i+WIDTH<=n for i in self.panel_offsets[a]), 'train/eval overlap or boundary crossing')
        gates.require(len({r['shard_id'] for r in self.roles.values()})==3,'source document overlap')
        gates.require(len({r['upstream_document_sha256'] for r in self.roles.values()})==3,'duplicate source content')
        ab=self.streams['A']+self.streams['B']; gates.require(sha(ab)==self.manifest['AB_source']['sha256'] and len(self.streams['A'])==len(ab)//2,'A/B source or reset mismatch')
        self.panel_hashes={a:sha(self.payloads(a+'_eval',self.panel_offsets[a])) for a in ('A','B','D')}

    def pool(self, role):
        if role.endswith('_eval'):
            return self.panel_offsets[role[0]]
        return range(self.cuts[role]-CTX)

    def materialize(self, role, offset):
        a=role[0]; s=self.streams[a]; limit=self.cuts[a]
        allowed=offset in self.panel_set[a] if role.endswith('_eval') else 0<=offset and offset+WIDTH<=limit
        gates.require(type(offset) is int and allowed,'ineligible occurrence (wrong source/cut/reset)')
        return s[offset:offset+WIDTH]

    def payloads(self, role, offsets):
        return b''.join(self.materialize(role,i) for i in offsets)

    def audit(self, role, offsets, payload):
        """Independent source reread; exact every supervised prefix target.

        An occurrence includes document ID + window start + relative reset,
        target offset; equality of prefixes across occurrences is not a failure.
        """
        gates.require(len(payload)==len(offsets)*WIDTH,'batch byte length mismatch')
        a=role[0]; info=self.roles[a]; doc=self.docs[info['shard_id']]; origin=info['member_range'][0]; cut=self.cuts[a]
        for j,i in enumerate(offsets):
            if role.endswith('_eval'):
                gates.require(i in self.panel_set[a] and i>=cut,'evaluation offset not registered')
            else: gates.require(0<=i and i+WIDTH<=cut,'train window crosses split/cut')
            begin=origin+i; w=payload[j*WIDTH:(j+1)*WIDTH]
            gates.require(begin+WIDTH<=info['member_range'][1],'document boundary')
            audit_window(doc,begin,w)
        return len(offsets)*CTX

    def labels(self, a): return bytes(self.streams[a][i+CTX] for i in self.panel_offsets[a])

    def source_receipt(self):
        return {'archive_sha256':pin.ARCHIVE_SHA256,'manifest_sha256':MANIFEST_SHA,'certificate_sha256':CERT_SHA,
                'shards':self.member_receipts,'panel_payload_hashes':self.panel_hashes,'raw_D_train_starts':len(self.pool('D')),
                'D_payload_filter_used':False,'natural_ambiguous_targets_retained':True}


def sample_offsets(rng,pool,n=BATCH):
    return [pool[rng.randrange(len(pool))] for _ in range(n)]


def reference_plan(fixture,seed):
    """Independently reconstruct K9's tapes using integer occurrence indexes."""
    ordinary=random.Random(seed)
    A=[sample_offsets(ordinary,fixture.pool('A')) for _ in range(STEPS)]
    boundary_rng=ordinary.getstate()
    B=[sample_offsets(ordinary,fixture.pool('B')) for _ in range(STEPS)]
    c_rng=random.Random(seed+D_RNG_OFFSET); p_rng=random.Random(seed+P_RNG_OFFSET)
    C=[sample_offsets(c_rng,fixture.pool('D')) for _ in range(STEPS)]
    P=[sample_offsets(p_rng,fixture.pool('A_eval')) for _ in range(STEPS)]
    occ={'R':sum(A,[]),'C':sum(C,[]),'P':sum(P,[])}
    bank_rng=random.Random(seed+BANK_RNG_OFFSET); indices=[]; decisions=[]
    for idx in range(N_OCC):
        if idx<CAP: indices.append(idx); decisions.append(idx)
        else:
            r=bank_rng.randrange(idx+1); decisions.append(r)
            if r<CAP: indices[r]=idx
    tape=[{'tick':tick,'slots':[bank_rng.randrange(CAP) for _ in range(BATCH)]} for tick in range(EVERY,STEPS+1,EVERY)]
    role={'R':'A','C':'D','P':'A_eval'}
    bank_hashes={'N':EMPTY_HASH}; bank_offsets={}; offset_hashes={}; extra_hashes={}
    for arm in role:
        slots=[occ[arm][i] for i in indices]; bank_offsets[arm]=slots; offset_hashes[arm]=u64_digest(slots)
        raw=fixture.payloads(role[arm],slots); bank_hashes[arm]=sha(raw)
        extra_hashes[arm]=[sha(b''.join(raw[i*WIDTH:(i+1)*WIDTH] for i in row['slots'])) for row in tape]
    A_hashes=[sha(fixture.payloads('A',x)) for x in A]; B_hashes=[sha(fixture.payloads('B',x)) for x in B]
    tape_hash=u64_digest([v for row in tape for v in row['slots']])
    return {'seed':seed,'A_offsets':A,'B_offsets':B,'C_occurrences':C,'P_occurrences':P,'A_batch_hashes':A_hashes,'B_batch_hashes':B_hashes,
            'ordinary_tape_hash':u64_digest(sum(A,[])+sum(B,[])), 'ordinary_payload_hash':sha(b''.join(bytes.fromhex(x) for x in A_hashes+B_hashes)),
            'reservation_decisions_hash':u64_digest(decisions),'bank_hashes':bank_hashes,'bank_offsets':bank_offsets,'bank_offsets_hashes':offset_hashes,
            'draw_tape':tape,'draw_tape_hashes':{'N':EMPTY_HASH,'R':tape_hash,'C':tape_hash,'P':tape_hash},'extra_payload_hashes':extra_hashes,
            'boundary_data_rng_hash':sha(repr(boundary_rng).encode()), 'D_raw_pool':len(fixture.pool('D'))}


class Bank:
    """K9 Algorithm R, synchronous immutable raw slots with independent RNG."""
    def __init__(self, fixture, role, seed, *, audit_decisions=True):
        self.fixture=fixture; self.role=role; self.rng=random.Random(seed+BANK_RNG_OFFSET)
        self.buf=bytearray(CAP*WIDTH); self.offsets=array.array('Q',[0])*CAP
        self.seen=0; self.frozen=False; self.draws=0
        self.decisions=[] if audit_decisions else None

    def add_batch(self, offsets, payload):
        gates.require(not self.frozen and len(payload)==len(offsets)*WIDTH,'bank update invalid')
        # Product-path verification: exact original context+next-byte payload.
        for i,start in enumerate(offsets):
            w=payload[i*WIDTH:(i+1)*WIDTH]
            gates.require(w==self.fixture.materialize(self.role,start),'unverified bank example')
            k=self.seen; self.seen+=1
            slot=k if k<CAP else self.rng.randrange(k+1)
            if self.decisions is not None: self.decisions.append(slot)
            if slot<CAP:
                self.buf[slot*WIDTH:(slot+1)*WIDTH]=w; self.offsets[slot]=start

    def freeze(self):
        gates.require(self.seen==N_OCC,'incomplete reservoir')
        self.frozen=True

    def draw(self):
        gates.require(self.frozen,'draw from live bank')
        slots=[self.rng.randrange(CAP) for _ in range(BATCH)]; self.draws+=BATCH
        return slots,[self.offsets[i] for i in slots],b''.join(self.buf[i*WIDTH:(i+1)*WIDTH] for i in slots)

    def receipt(self):
        gates.require(self.frozen,'bank not frozen')
        # Actual Python allocations and explicit transient replay staging. Whole
        # process peak separately covers allocator/workspace/other objects.
        rnd=self.rng.getstate(); rng_bytes=sys.getsizeof(self.rng)+sys.getsizeof(rnd)+sys.getsizeof(rnd[1])+sum(sys.getsizeof(x) for x in rnd[1])
        persistent=sys.getsizeof(self)+sys.getsizeof(self.__dict__)+sys.getsizeof(self.buf)+sys.getsizeof(self.offsets)+rng_bytes
        # Conservative peak for draw staging: list of 64 refs/ints, sliced
        # bytearray elements, joined bytes, CPU int64 tensor (64*9*8).
        staging=sys.getsizeof([0]*BATCH)*2+2*BATCH*sys.getsizeof(0)+BATCH*sys.getsizeof(bytearray(WIDTH))+sys.getsizeof(bytes(BATCH*WIDTH))+BATCH*WIDTH*8
        return {'hash':sha(self.buf),'offset_hash':u64_digest(self.offsets),'reservation_decisions_hash':None if self.decisions is None else u64_digest(self.decisions),
                'occurrences':self.seen,'capacity':CAP,'distinct_payloads':len({bytes(self.buf[i*WIDTH:(i+1)*WIDTH]) for i in range(CAP)}),
                'byte_histogram':[self.buf.count(i) for i in range(256)],'payload_bytes':len(self.buf),
                'persistent_python_allocated_bytes':persistent,'replay_batch_staging_bound_bytes':staging,'allocated_bytes_with_staging_bound':persistent+staging}
