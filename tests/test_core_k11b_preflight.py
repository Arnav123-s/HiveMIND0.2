"""Executable locked v5 acceptance traces and actual corpus pins (stdlib)."""
import json, os, unittest
from pathlib import Path
from training.experiments.k11b import gates as g, data
from training.experiments import core_k11_pin_corpus as pin


def planted(M=10000,N=500,R=9000,C=1000,P=None,b0=1000):
    P=M if P is None else P
    values={'N':N,'R':R,'C':C,'P':P}
    rows={}
    for arm,v in values.items():
        rows[arm]=[]
        for state in g.STATES:
            t,p,n=g.clock(arm,state)
            rows[arm].append(dict(state=state,ordinary_b_tick=t,phase=p,optimizer_b_updates=n,A=v if type(v) is int else v.get(state,v['default']),B=b0+2000,D=2000))
    tape=[{'tick':i*16,'slots':[j for j in range(64)]} for i in range(1,26)]
    draws={'N':[],'R':tape,'C':[dict(tick=r['tick'],slots=list(r['slots'])) for r in tape],'P':[dict(tick=r['tick'],slots=list(r['slots'])) for r in tape]}
    extras={a:[{'before':f'{i}a','after':f'{i}b','change_count':100} for i in range(25)] for a in ('R','C','P')}
    res={a:{'wall':g.PASS,'memory':g.PASS} for a in g.ARMS}
    return dict(boundary={'A':M,'B':b0,'D':1000},rows=rows,draws=draws,extras=extras,d_status=g.PASS,resources=res,updates={a:400 if a=='N' else 425 for a in g.ARMS})

def reduce(**kw): return g.reduce_seed(**kw)


class LockedV5(unittest.TestCase):
    def test_01_textbook_trace_and_generic_boost(self):
        for c in (1000,4500): self.assertEqual(reduce(**planted(C=c))['promotion'],'PASS')

    def test_02_locked_section_4_3_trace_3_KILL(self):
        # Actual §2.4 tie/§4.3 Trace 3 with passing P and other auxiliaries.
        r=reduce(**planted(N=6000,R=8500,C=8450))
        self.assertEqual(r['P_detect'],g.PASS)
        self.assertEqual(r['R_minus_N'],g.PASS)
        self.assertEqual(r['promotion'],'KILL')
        self.assertIn('KILL: not A-specific',r['observed_kills']['R'])
        self.assertEqual(r['summary_decisions']['399+']['R']['q'],100)
        print('LOCKED §4.3 Trace 3 (0.5-point tie, P eligible): KILL: not A-specific',flush=True)

    def test_03_attack_ceiling_saturation_INCONCLUSIVE(self):
        r=reduce(**planted(M=18942,N=947,C=18941,R=18942,P=18942))
        self.assertEqual(r['summary_decisions']['399+']['R']['q'],190)
        self.assertEqual(r['summary_decisions']['mean']['R']['q'],3031)
        self.assertEqual(r['P_detect'],g.FAIL)
        self.assertEqual(r['R_minus_N'],g.PASS)
        self.assertEqual(r['R_minus_C'],g.INC)
        self.assertEqual(r['promotion'],g.INC)
        self.assertNotIn('KILL: not A-specific',r['observed_kills']['R'])
        print('ATTACK ceiling (M=18942,N=947,C=18941,R=18942): INCONCLUSIVE; q_mean=3031, q_trough=190',flush=True)
        # The attack also illustrates a near-ceiling 0.5-point gap. Unlike
        # §4.3's eligible tie, this cannot have passing capped-P observations.
        x=reduce(**planted(N=5000,C=9950,R=10000))
        self.assertEqual(x['promotion'],g.INC)

    def test_04_harmful_C_and_small_L(self):
        n={'default':500,'400-':9900,'400+':9900}; c={'default':1000,'400-':9000}; r={'default':9000,'400-':9960}
        x=reduce(**planted(N=n,C=c,R=r))
        self.assertEqual(x['summary_decisions']['400-']['R']['q'],100)
        self.assertEqual(x['summary_decisions']['400-']['R']['G1'],g.PASS)
        self.assertEqual(x['promotion'],'KILL')
        self.assertIn('KILL: not A-specific',x['observed_kills']['R'])
        self.assertEqual(g.g2_terms(18942,18802,18802,'400-')['q'],140)
        self.assertEqual(g.g2_terms(18942,947,18941,'400-')['q'],190)

    def test_05_sawtooth_and_B_cliff(self):
        r=reduce(**planted(R={'default':9000,'400-':1000}))
        self.assertIn('KILL: transient only',r['observed_kills']['R'])
        p=planted(); p['rows']['R'][0]['B']=p['boundary']['B']+400
        r=reduce(**p); self.assertEqual(r['B_gates']['R'],{'mean':g.PASS,'worst':g.FAIL}); self.assertIn('KILL: cost (B_worst)',r['observed_kills']['R'])

    def test_06_swap_and_provenance(self):
        doc=(data.HERE/'CORE_K1.md').read_bytes(); w1,w2=doc[1:10],doc[6:15]
        self.assertEqual((w1[0],w2[0],w1[1],w2[1]),(32,32,67,75))
        self.assertEqual(data.audit_window(doc,1,w1),8); self.assertEqual(data.audit_window(doc,6,w2),8)
        with self.assertRaisesRegex(ValueError,'provenance mismatch'): data.audit_window(doc,1,w1[:1]+b'K'+w1[2:])
        z=g.occurrence_score(bytes([67,75]),bytes([75,75]),bytes([67,67]))
        self.assertEqual((z['net_loss'],z['gross_loss'],z['gross_gain'],z['frozen_cohort']),(0,1,1,0))
        weighted=g.occurrence_score(bytes([67,67,75]),bytes([75]*3),bytes([67]*3)); self.assertEqual(weighted['net_loss'],1)
        rev=g.occurrence_score(bytes([75,67]),bytes([75,75]),bytes([67,67])); self.assertEqual(z,rev)
        self.assertEqual(g.occurrence_score(b'CK',b'KK',b'CC')['net_loss'],0)

    def test_07_rotation_missing_double_and_slot_mismatch(self):
        p=planted(); original=reduce(**p)
        for shift in range(16):
            q=planted()
            for a in g.ARMS: q['rows'][a]=q['rows'][a][shift:]+q['rows'][a][:shift]
            self.assertEqual(original,reduce(**q))
        p=planted(); p['rows']['R']=[r for r in p['rows']['R'] if r['state']!='400-']
        with self.assertRaisesRegex(ValueError,'missing endpoint'): reduce(**p)
        p=planted(); p['rows']['R'].append(p['rows']['R'][-1])
        with self.assertRaisesRegex(ValueError,'duplicate'): reduce(**p)
        p=planted(); p['draws']['C'][0]['slots'][0]=99
        with self.assertRaisesRegex(ValueError,'differing slot'): reduce(**p)
        p=planted(); p['rows']['R'][-2]['optimizer_b_updates']+=1
        with self.assertRaisesRegex(ValueError,'misclocked'): reduce(**p)

    def test_08_C_B_gate_P_per_tick_and_floors(self):
        p=planted(N=6000,R=8500,C=8450)
        for row in p['rows']['C']: row['B']=p['boundary']['B']+1799
        r=reduce(**p); self.assertEqual(r['R_minus_C'],g.INC); self.assertEqual(r['R_minus_N'],g.PASS)
        for row in p['rows']['C']: row['B']=p['boundary']['B']+1800
        r=reduce(**p); self.assertEqual(r['promotion'],'KILL')
        # C is near but not at ceiling; P overshoots M at one state and
        # undershoots at another. Clip first, not after summing.
        p=planted(N=5000,R=10000,C=9850,P={'default':10000,'385+':9900,'386+':11000})
        r=reduce(**p); self.assertEqual(r['P_detect'],g.FAIL); self.assertEqual(r['R_minus_C'],g.INC)

    def test_09_p_clipping_and_unassessed(self):
        p=planted(N=5000,R=10000,C=9900,P={'default':10000,'385+':9900,'386+':11000})
        r=reduce(**p); self.assertEqual(r['P_detect'],g.FAIL); self.assertEqual(r['R_minus_C'],g.INC)
        m=r['summary_decisions']['mean']; self.assertGreaterEqual(m['P_raw']-m['R']['H'],m['R']['q']); self.assertEqual(m['P_detect'],g.FAIL)
        p=planted(N=9900,R=10000,C=9000); r=reduce(**p); self.assertEqual(r['G1']['R']['mean'],g.UNKNOWN); self.assertNotEqual(r['promotion'],g.PASS)

    def test_10_cpu_timing_unanimous_split_and_direct_bank(self):
        exp={'ordinary_tape_hash':'ord','bank_hashes':{'N':'n','R':'r','C':'c'},'draw_tape_hashes':{'N':'n','R':'x','C':'x'}}
        def blocks(charged):
            out=[]
            for i,order in enumerate(g.CPU_ORDERS,1):
                env=dict(runner_environment='github-hosted',os='Linux',vcpu=4,ram_bytes=16_000_000_000,image='ubuntu-24.04',image_version='1',cpu_model='test',binary='pin',thread_settings='2',job_id='job',boot_id='boot',runner_id='runner')
                ls=[]
                for j,a in enumerate(order):
                    W=1000 if a=='N' else charged[i-1] if a=='R' else 1075
                    k=0 if a=='N' else 25
                    start=j*10000; astop=start+2000; bstart=astop+100; bend=bstart+W-k
                    intervals=[] if a=='N' else [dict(kind='allocate',start_ns=start,end_ns=start+k,occurrences=0)]+[dict(kind='insert',start_ns=start+k,end_ns=start+k,occurrences=64) for _ in range(400)]+[dict(kind='freeze',start_ns=start+k,end_ns=start+k,occurrences=0)]
                    ls.append(dict(execution_environment=dict(python='3.12',torch='2.5.1+cpu',device='CPU',cpu_threads=4,interop_threads=1,binary='pin',deterministic=True,tf32=False),arm=a,seed=101,pid=10*i+j,a_updates=400,b_updates=400 if a=='N' else 425,boundary_hash='same',warmup_reset=True,research_probes=False,memory_peak_verified=True,job_id='job',boot_id='boot',runner_id='runner',ordinary_tape_hash='ord',bank_hash=exp['bank_hashes'][a],draw_tape_hash=exp['draw_tape_hashes'][a],bank_occurrences=0 if a=='N' else 25600,bank_events=0 if a=='N' else 402,bank_intervals=intervals,bank_ns=k,b_ns=W-k,a_end_ns=astop,b_started_ns=bstart,b_ended_ns=bend,peak_host_bytes=3_000_000_000,started_ns=start,ended_ns=(j+1)*10000-1))
                out.append(dict(block=i,seed=101,order=order,complete=True,target_class_verified=True,environment=env,lifecycles=ls))
            return out
        for ratios,want in [([1130]*6,g.FAIL),([1075]*6,g.PASS),([1075]*5+[1130],g.UNKNOWN)]:
            self.assertEqual(g.valid_cpu_blocks(blocks(ratios),exp)[0]['R']['wall'],want)
        bad=blocks([1075]*6); bad[0]['lifecycles'][1]['bank_ns']=-1
        self.assertEqual(g.valid_cpu_blocks(bad,exp)[0]['R']['wall'],g.UNKNOWN)
        self.assertEqual(g.valid_cpu_blocks(blocks([1075]*6)[:-1],exp)[0]['R']['wall'],g.UNKNOWN)


class ActualCorpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive=Path(os.environ['K11B_ARCHIVE']); cls.xml=Path(os.environ['K11B_PACKAGE_XML'])
        cls.fx=data.Fixture(cls.archive,cls.xml)

    def test_11_all_pinned_archive_and_shards_match_manifest(self):
        m,c=pin.register(self.archive.read_bytes(),self.xml.read_bytes())
        self.assertEqual(pin.json_bytes(m),(data.HERE/pin.MANIFEST_FILENAME).read_bytes())
        self.assertEqual(pin.json_bytes(c),(data.HERE/pin.CERTIFICATE_FILENAME).read_bytes())
        self.assertEqual(len(self.fx.member_receipts),18)
        self.assertEqual(self.fx.source_receipt()['raw_D_train_starts'],588886)
        print('CORPUS PIN: archive SHA-256 + Git blob, metadata, all 18 document shard hashes, A/B/D stream hashes and certificate: PASS',flush=True)

    def test_12_occurrence_and_matched_bank_receipts(self):
        fx=self.fx; plan=data.reference_plan(fx,101)
        for arm,role,key in [('R','A','A_offsets'),('C','D','C_occurrences'),('P','A_eval','P_occurrences')]:
            bank=data.Bank(fx,role,101)
            for offsets in plan[key]:
                payload=fx.payloads(role,offsets)
                fx.audit(role,offsets,payload)
                bank.add_batch(offsets,payload)
            bank.freeze(); rec=bank.receipt()
            self.assertEqual(rec['hash'],plan['bank_hashes'][arm]); self.assertEqual(rec['offset_hash'],plan['bank_offsets_hashes'][arm]); self.assertEqual(rec['reservation_decisions_hash'],plan['reservation_decisions_hash'])
            for i,row in enumerate(plan['draw_tape']):
                slots,offsets,w=bank.draw(); self.assertEqual(slots,row['slots']); self.assertEqual(data.sha(w),plan['extra_payload_hashes'][arm][i]); fx.audit(role,offsets,w)
        offsets=[0]; w=fx.payloads('A',offsets)
        bad=w[:1]+bytes([(w[1]+1)%256])+w[2:]
        with self.assertRaisesRegex(ValueError,'provenance mismatch'): fx.audit('A',offsets,bad)
        self.assertEqual(fx.audit('A_eval',fx.panel_offsets['A'],fx.payloads('A_eval',fx.panel_offsets['A'])),32768*8)
        print('MATCHED BANKS: raw D pool; R/C/P Algorithm R and exact shared slot tape; occurrence provenance: PASS',flush=True)

if __name__=='__main__': unittest.main()
