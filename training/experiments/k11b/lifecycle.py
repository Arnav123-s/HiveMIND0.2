"""Isolated T4 arm lifecycles, unscored width profiler, target-CPU product timing."""
import gc
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path
from . import data, gates, preflight, trainer

ROLE={'R':'A','C':'D','P':'A_eval'}
KEY={'R':'A_offsets','C':'C_occurrences','P':'P_occurrences'}

def ns(): return time.monotonic_ns()
def elapsed(start): return ns()-start

def ledger(path,row):
    fields={'step':None,'loss':None,'bpb':None,'s/step':None,'flips_total':None,'Colab_units':None,'within_job_CPU_bank_timing':None,'final_verdict':None}
    fields.update(row)
    with Path(path).open('a',encoding='utf-8') as f: f.write(json.dumps(fields,separators=(',',':'),allow_nan=False)+'\n')


def environment(torch,device):
    # platform.platform() can fork uname -p, invalidating the single-process
    # CPU peak even after the timed work. os.uname is a direct system call.
    if device=='cpu':
        system=os.uname()
        host=f'{system.sysname}-{system.release}-{system.machine}'
    else:
        host=platform.platform()
    return {'python':sys.version,'torch':str(torch.__version__),'cuda':str(torch.version.cuda),
            'device':torch.cuda.get_device_name(0) if device=='cuda' else 'CPU','deterministic':torch.are_deterministic_algorithms_enabled(),
            'cpu_threads':torch.get_num_threads(),'interop_threads':torch.get_num_interop_threads(),'CUBLAS_WORKSPACE_CONFIG':os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
            'platform':host,'binary':preflight.fingerprint()[0], 'tf32':torch.backends.cuda.matmul.allow_tf32}


def product_bank(fx,arm,seed,a_offsets,a_payload,bank,aux):
    if arm=='R': bo,buf=a_offsets,a_payload
    else: bo=data.sample_offsets(aux,fx.pool(ROLE[arm])); buf=fx.payloads(ROLE[arm],bo)
    bank.add_batch(bo,buf)
    return bo,buf


def check_bank(bank,plan,arm,research):
    if bank is None: return {'hash':data.EMPTY_HASH,'occurrences':0,'payload_bytes':0,'allocated_bytes_with_staging_bound':0}
    receipt=bank.receipt(); gates.require(receipt['hash']==plan['bank_hashes'][arm] and receipt['offset_hash']==plan['bank_offsets_hashes'][arm],'actual bank differs from reference Algorithm R')
    if research: gates.require(receipt['reservation_decisions_hash']==plan['reservation_decisions_hash'],'reservoir decision mismatch')
    return receipt


def make_panels(fx,tr,audit=True):
    panels={}
    for a in ('A','B','D'):
        offsets=fx.panel_offsets[a]; payload=fx.payloads(a+'_eval',offsets)
        if audit: fx.audit(a+'_eval',offsets,payload)
        panels[a]=tr.tensor(payload)
    return panels


def probe_full(tr,panels):
    before=tr.digest(); result={}
    for a,x in panels.items(): result[a]=tr.evaluate(x)
    gates.require(tr.digest()==before,'evaluation mutated full training state')
    return result


def probe_sentinel(tr,panels):
    before=tr.digest(); out=tr.evaluate(panels['A'][:4096],bpb=False)[0]
    gates.require(tr.digest()==before,'sentinel probe mutated training state')
    return out


def full_metrics(fx,readings,baseline):
    out={}
    for a,(pred,bpb) in readings.items():
        z=gates.occurrence_score(fx.labels(a),pred,baseline[a][0])
        out[a]=dict(z,bpb=bpb,pred_sha256=data.sha(pred),frozen_cohort_label='biased against valid alternative continuations; not evidence')
    return out


def state_row(fx,arm,tick,label,readings,boundary,actual_updates):
    t,p,u=gates.clock(arm,label); gates.require(t==tick and actual_updates-400==u,'endpoint physical optimizer clock')
    metrics=full_metrics(fx,readings,boundary)
    return {'state':label,'ordinary_b_tick':t,'phase':p,'optimizer_b_updates':actual_updates-400,
            **{a:metrics[a]['correct'] for a in metrics},'metrics':metrics}


def next_update_replay(tr,fx,bank,shared,state_hash):
    from training.experiments.k11b import data
    outcomes=[]
    for _ in range(2):
        tr.restore(shared); gates.require(tr.digest()==state_hash,'restore/install mismatch')
        offs=data.sample_offsets(tr.data_rng,fx.pool('B')); raw=fx.payloads('B',offs); fx.audit('B',offs,raw)
        info=tr.update(raw,401,prediction=True)
        outcomes.append({'offsets':offs,'payload_hash':data.sha(raw),'model_hash':tr.digest(),'loss':info['loss'],'prediction_hex':info['prediction_hex']})
    gates.require(outcomes[0]==outcomes[1],'next-update restore replay mismatch')
    tr.restore(shared); gates.require(tr.digest()==state_hash,'final restore mismatch')
    return outcomes[0]


def t4_arm(fx,torch,seed,dim,arm,dest,shared_dir):
    """All 400 A and 400 B ordinary updates per isolated process; research probes uncharged."""
    dest=Path(dest); dest.mkdir(parents=True,exist_ok=False); shared_dir=Path(shared_dir); shared_dir.mkdir(parents=True,exist_ok=True)
    started=ns(); torch.cuda.reset_peak_memory_stats(); tr=trainer.Trainer(torch,seed,dim,'cuda')
    plan=data.reference_plan(fx,seed); log=dest/'watch-ledger.jsonl'; audit_ns=probe_ns=io_ns=research_bank_ns=0; A_ns=B_ns=K_ns=0; bank_events=0
    aud_targets=0; ordinary_actual=[]; draws=[]; extras=[]; endpoint=[]; sentinel=[]; full_sentinel=[]
    def write(row):
        nonlocal io_ns
        st=ns(); ledger(log,{'seed':seed,'arm':arm,**row}); io_ns+=elapsed(st)
    def audit(role,offs,raw):
        nonlocal audit_ns,aud_targets
        st=ns(); aud_targets+=fx.audit(role,offs,raw); audit_ns+=elapsed(st)
    aux=random.Random(seed+(data.D_RNG_OFFSET if arm=='C' else data.P_RNG_OFFSET)) if arm in ('C','P') else None
    bank=None
    if arm!='N': st=ns(); bank=data.Bank(fx,ROLE[arm],seed); K_ns+=elapsed(st); bank_events+=1
    for tick in range(1,401):
        st=ns(); offs=data.sample_offsets(tr.data_rng,fx.pool('A')); raw=fx.payloads('A',offs); dt=elapsed(st); ordinary_actual.extend(offs)
        audit('A',offs,raw); gates.require(offs==plan['A_offsets'][tick-1] and data.sha(raw)==plan['A_batch_hashes'][tick-1],'ordinary A changed')
        st=ns(); info=tr.update(raw,tick); dt+=elapsed(st); A_ns+=dt
        if bank:
            st=ns(); bo,bw=product_bank(fx,arm,seed,offs,raw,bank,aux); K_ns+=elapsed(st); bank_events+=1
            audit(ROLE[arm],bo,bw); gates.require(bo==plan[KEY[arm]][tick-1],'bank occurrence sequence changed')
        write({'kind':'update','stage':'A','step':tick,'ordinary_b_tick':None,'s/step':dt/1e9,'batch_hash':data.sha(raw),'offset_hash':data.u64_digest(offs),**info})
    if bank: st=ns(); bank.freeze(); K_ns+=elapsed(st); bank_events+=1
    st=ns(); bank_rec=check_bank(bank,plan,arm,True); research_bank_ns+=elapsed(st)
    data.write_json(dest/'bank.json',bank_rec)
    # Full shared state, independently reproduced A prefix each arm.
    gates.require(data.sha(repr(tr.data_rng.getstate()).encode())==plan['boundary_data_rng_hash'],'ordinary data RNG at A boundary changed')
    state_hash=tr.digest(); shared_path=shared_dir/'A-full.pt'; boundary_path=shared_dir/'boundary.json'
    st=ns()
    if not shared_path.exists():
        shared=tr.snapshot(); torch.save(shared,shared_path)
    else:
        shared=torch.load(shared_path,map_location='cpu',weights_only=False)
    tr.restore(shared); gates.require(tr.digest()==state_hash,'A fork differs from identical full checkpoint')
    io_ns+=elapsed(st)
    # Panel audit independent of product bank; repeated evaluations read-only.
    st=ns(); panels=make_panels(fx,tr,True); audit_ns+=elapsed(st); aud_targets+=3*32768*8
    st=ns(); boundary=probe_full(tr,panels); repeat=probe_full(tr,panels); probe_ns+=elapsed(st)
    gates.require(boundary==repeat,'nonzero no-training churn')
    boundary_counts={a:sum(x==y for x,y in zip(fx.labels(a),boundary[a][0])) for a in boundary}
    boundary_receipt=dict(hash=state_hash,counts=boundary_counts,pred_hashes={a:data.sha(x[0]) for a,x in boundary.items()},bpb={a:x[1] for a,x in boundary.items()})
    if boundary_path.exists(): gates.require(data.load_json(boundary_path)==boundary_receipt,'paired boundary mismatch')
    else: data.write_json(boundary_path,boundary_receipt)
    st=ns(); replay=next_update_replay(tr,fx,bank,shared,state_hash); probe_ns+=elapsed(st); del shared
    data.write_json(dest/'fork-audit.json',dict(boundary=boundary_receipt,zero_churn=True,restore_and_replay_exact=True,replay=replay))
    labelA=fx.labels('A')[:4096]; baseA=boundary['A'][0][:4096]; sent_M=sum(x==y for x,y in zip(labelA,baseA))
    for tick in range(1,401):
        st=ns(); offs=data.sample_offsets(tr.data_rng,fx.pool('B')); raw=fx.payloads('B',offs); dt=elapsed(st); ordinary_actual.extend(offs)
        audit('B',offs,raw); gates.require(offs==plan['B_offsets'][tick-1] and data.sha(raw)==plan['B_batch_hashes'][tick-1],'ordinary B changed')
        st=ns(); info=tr.update(raw,400+tick); dt+=elapsed(st); B_ns+=dt
        write({'kind':'update','stage':'B','step':400+tick,'ordinary_b_tick':tick,'extra':False,'s/step':dt/1e9,'batch_hash':data.sha(raw),'offset_hash':data.u64_digest(offs),**info})
        if tick==400:
            st=ns(); pre=probe_full(tr,panels); probe_ns+=elapsed(st); endpoint.append(state_row(fx,arm,tick,'400-',pre,boundary,tr.actual_updates)); write({'kind':'endpoint','step':800,'state':'400-','bpb':{a:v[1] for a,v in pre.items()},'flips_total':tr.tr.total_flip_count})
        if bank and tick%16==0:
            st=ns(); slots,bo,bw=bank.draw(); dt=elapsed(st); audit(ROLE[arm],bo,bw)
            row={'tick':tick,'slots':slots}; draws.append(row); idx=tick//16-1
            gates.require(row==plan['draw_tape'][idx] and data.sha(bw)==plan['extra_payload_hashes'][arm][idx],'slot tape/extra payload changed')
            st=ns(); before=tr.digest(); probe_ns+=elapsed(st)
            st=ns(); info=tr.update(bw,400+tick,extra=True); dt+=elapsed(st); B_ns+=dt
            st=ns(); after=tr.digest(); probe_ns+=elapsed(st)
            extra=dict(tick=tick,before=before,after=after,change_count=info['change_count'],slots=slots,bank_hash=bank_rec['hash'],payload_hash=data.sha(bw),offset_hash=data.u64_digest(bo),
                       payload_multiset_hash=data.sha(b''.join(sorted(bw[i:i+9] for i in range(0,len(bw),9)))))
            extras.append(extra); write({'kind':'update','stage':'B','step':400+tick,'ordinary_b_tick':tick,'extra':True,'s/step':dt/1e9,**info,**extra})
        st=ns()
        if tick>=385:
            current=pre if tick==400 and arm=='N' else probe_full(tr,panels)
            endpoint.append(state_row(fx,arm,tick,f'{tick}+',current,boundary,tr.actual_updates)); write({'kind':'endpoint','step':400+tick,'state':f'{tick}+','bpb':{a:v[1] for a,v in current.items()},'flips_total':tr.tr.total_flip_count}); sent=current['A'][0][:4096]
        else: sent=probe_sentinel(tr,panels)
        z=gates.occurrence_score(labelA,sent,baseA); sentinel.append(z['frozen_cohort']); full_sentinel.append(z['net_loss']); probe_ns+=elapsed(st)
        if tick%100==0: print('WATCH',seed,arm,'B',tick,'flips_total',tr.tr.total_flip_count,flush=True)
    updates=tr.actual_updates-400; gates.require(updates==(400 if arm=='N' else 425) and tr.tr.step_n==800,'optimizer/schedule count')
    gates.require(data.u64_digest(ordinary_actual)==plan['ordinary_tape_hash'],'actual ordinary tape mismatch')
    gates.endpoint_rows(endpoint,arm)
    if bank:
        gates.require(bank.draws==1600 and bank.receipt()['hash']==bank_rec['hash'],'bank changed after freeze')
    report={'seed':seed,'arm':arm,'dim':dim,'parameter_count':trainer.expected_params(dim),'environment':environment(torch,'cuda'),
            'validity':{'full_A_hash':state_hash,'zero_churn':True,'restore_and_next_update_exact':True,'provenance_prefix_targets':aud_targets,'read_only_probes':True,'ordinary_tape_hash':plan['ordinary_tape_hash'],'ordinary_payload_hash':plan['ordinary_payload_hash'],'panel_payload_hashes':fx.panel_hashes},
            'boundary':boundary_receipt,'endpoints':endpoint,'draws':draws,'extras':extras,'sentinel_boundary_cohort':sent_M,
            'half_life':gates.half_life(sentinel,sent_M),'sentinel_cohort_trace':sentinel,'full_sentinel_panel_net_loss_trace':full_sentinel,
            'bank':bank_rec,'bank_events':bank_events,'A_updates':400,'B_updates':updates,'total_updates':tr.actual_updates,'schedule_clock':tr.tr.step_n,
            'schedule_rule':'ordinary-indexed eta; extra uses same tick; optimizer and counters advance', 'per_update_change_count':'committed flipped bits',
            'T4_times_ns':{'A_product':A_ns,'B_product':B_ns,'bank_product':K_ns,'charged_B_provisional':B_ns+K_ns,'research_audit':audit_ns,'research_probe_restore':probe_ns,'research_bank_reconstruction':research_bank_ns,'trace_io':io_ns,'end_to_end':elapsed(started)},
            'T4_peaks':{'host_self_bytes':trainer.peak_host(),'gpu_allocated_bytes':torch.cuda.max_memory_allocated(),'gpu_reserved_bytes':torch.cuda.max_memory_reserved()},'flips_total':tr.tr.total_flip_count}
    data.write_json(dest/'arm.json',report)
    write({'kind':'arm_complete','step':800,'flips_total':tr.tr.total_flip_count,'final_verdict':'pending paired reduction'})
    return report


def cpu_arm(fx,torch,seed,dim,arm,dest,env):
    """Complete warm-reset product lifecycle on one target runner. No §5.1 probes/audits/trace I/O."""
    dest=Path(dest); dest.mkdir(parents=True,exist_ok=False)
    gates.require(seed in gates.SEEDS and arm in gates.ARMS,'registered CPU seed/arm')
    plan=data.reference_plan(fx,seed)
    temp=trainer.Trainer(torch,seed,dim,'cpu'); temp.update(fx.payloads('A',list(range(64))),1); del temp; gc.collect()
    started=ns(); tr=trainer.Trainer(torch,seed,dim,'cpu'); aux=None
    bank=None; bank_intervals=[]; ordinary=[]; draw_indices=[]; Astart=ns()
    def record_bank(start,kind,occurrences):
        end=ns(); bank_intervals.append({'kind':kind,'start_ns':start,'end_ns':end,'occurrences':occurrences})
    if arm!='N':
        st=ns(); aux=random.Random(seed+(data.D_RNG_OFFSET if arm=='C' else data.P_RNG_OFFSET)) if arm in ('C','P') else None
        bank=data.Bank(fx,ROLE[arm],seed,audit_decisions=False); record_bank(st,'allocate',0)
    for tick in range(1,401):
        offs=data.sample_offsets(tr.data_rng,fx.pool('A')); raw=fx.payloads('A',offs); tr.update(raw,tick); ordinary.extend(offs)
        if bank:
            st=ns(); product_bank(fx,arm,seed,offs,raw,bank,aux); record_bank(st,'insert',64)
    if bank: st=ns(); bank.freeze(); record_bank(st,'freeze',0)
    Aend=ns(); K=sum(x['end_ns']-x['start_ns'] for x in bank_intervals); events=len(bank_intervals); gates.require(data.sha(repr(tr.data_rng.getstate()).encode())==plan['boundary_data_rng_hash'],'CPU data RNG at A boundary changed'); boundary=tr.digest(); rec=check_bank(bank,plan,arm,False)
    # All B work in a continuous product stage: no hashes/evaluation/trace I/O.
    Bstart=ns()
    for tick in range(1,401):
        offs=data.sample_offsets(tr.data_rng,fx.pool('B')); raw=fx.payloads('B',offs); tr.update(raw,400+tick); ordinary.extend(offs)
        if bank and tick%16==0:
            slots,_,buf=bank.draw(); tr.update(buf,400+tick,extra=True); draw_indices.extend(slots)
    Bend=ns(); B=Bend-Bstart; ended=Bend
    ordinary_hash=data.u64_digest(ordinary); draw_hash=data.u64_digest(draw_indices)
    gates.require(ordinary_hash==plan['ordinary_tape_hash'] and draw_hash==plan['draw_tape_hashes'][arm],'CPU matched tapes differ')
    gates.require(tr.tr.step_n==800 and tr.actual_updates==(800 if arm=='N' else 825),'CPU lifecycle clock mismatch')
    if bank: gates.require(bank.receipt()['hash']==rec['hash'] and bank.draws==1600,'CPU replay bank changed')
    report=dict(arm=arm,seed=seed,dim=dim,pid=os.getpid(),a_updates=400,b_updates=tr.actual_updates-400,boundary_hash=boundary,warmup_reset=True,research_probes=False,
                job_id=env['job_id'],boot_id=env['boot_id'],runner_id=env['runner_id'],ordinary_tape_hash=ordinary_hash,bank_hash=rec['hash'],draw_tape_hash=draw_hash,
                bank_occurrences=rec['occurrences'],bank_events=events,bank_intervals=bank_intervals,bank_ns=K,b_ns=B,a_elapsed_diagnostic_ns=Aend-Astart,started_ns=started,a_end_ns=Aend,b_started_ns=Bstart,b_ended_ns=Bend,ended_ns=ended,
                peak_host_bytes=trainer.peak_host(),execution_environment=environment(torch,'cpu'),bank=rec,flips_total=tr.tr.total_flip_count,charged_B_ns=B+K,optimizer_updates=tr.actual_updates)
    data.write_json(dest/'cpu-arm.json',report)
    print('CPU WATCH',seed,arm,'bank_ns',K,'B_ns',B,'events',events,'flips_total',tr.tr.total_flip_count,flush=True)
    return report


def profile(fx,torch,dim,dest):
    """Unscored representative training/probe/IO times, no panel outcomes observed."""
    dest=Path(dest); dest.mkdir(parents=True,exist_ok=False); start=ns(); torch.cuda.reset_peak_memory_stats(); tr=trainer.Trainer(torch,101,dim,'cuda')
    # Training-only windows, not heldout model scores. Representative shapes.
    sample=[list(range(i,i+64)) for i in (0,64,128,192)]
    tr.update(fx.payloads('A',sample[0]),1)
    train=[]
    for i,(offs,role) in enumerate(zip(sample[1:],('A','B','D')),2):
        st=ns(); raw=fx.payloads(role,offs); tr.update(raw,i); train.append(elapsed(st))
    snap=tr.snapshot(); st=ns(); tr.update(fx.payloads('B',sample[0]),5); tr.update(fx.payloads('D',sample[1]),5,extra=True); extra_pair=elapsed(st); tr.restore(snap)
    train_max=max(max(train),extra_pair//2)
    # Fast infeasibility bound (full 12*800+225 updates alone). No outcomes.
    ntrain=12*800+9*25+12*2
    projected_training=train_max*ntrain/1e9
    if projected_training>3240:
        r={'dim':dim,'params':trainer.expected_params(dim),'status':'INFEASIBLE_TRAINING_ALONE','seconds':elapsed(start)/1e9,'projected_training_s':projected_training,'projected_battery_s':projected_training,'environment':environment(torch,'cuda')}
        data.write_json(dest/'profile.json',r); return r
    st=ns(); padded=fx.payloads('A',list(range(32768))); panel=tr.tensor(padded); setup=elapsed(st)
    labels=padded[8::9]
    def sentinel():
        # exercise identical digest, forward shape and diagnostic arithmetic; no output exposed
        before=tr.digest(); pred=tr.evaluate(panel[:4096],bpb=False)[0]; gates.require(before==tr.digest(),'profile probe mutated state'); gates.occurrence_score(labels[:4096],pred,pred)
    def full():
        before=tr.digest()
        for _ in range(3):
            pred,_=tr.evaluate(panel); gates.occurrence_score(labels,pred,pred)
        gates.require(before==tr.digest(),'profile probe mutated state')
    sentinel(); st=ns(); sentinel(); sent_ns=elapsed(st)
    st=ns(); full(); full_ns=elapsed(st)
    st=ns(); checkpoint=tr.snapshot(); torch.save(checkpoint,dest/'profile-checkpoint.pt'); saved=torch.load(dest/'profile-checkpoint.pt',map_location='cpu',weights_only=False); tr.restore(saved); fork=elapsed(st); (dest/'profile-checkpoint.pt').unlink(); del checkpoint,saved
    st=ns(); plan=data.reference_plan(fx,101); bank=data.Bank(fx,'D',101)
    for offsets in plan['C_occurrences']:
        raw=fx.payloads('D',offsets); bank.add_batch(offsets,raw); fx.audit('D',offsets,raw)
    bank.freeze(); bank.receipt(); bank_ns=elapsed(st)
    st=ns(); fx.audit('A',list(range(32768)),padded); source_audit=elapsed(st)
    st=ns()
    for i in range(50): ledger(dest/'profile-io.jsonl',{'kind':'profile','step':i,'loss':None,'payload_hash':'a'*64})
    io_per=(elapsed(st)/50)
    # Count full panel probes at 2 boundary reads + 17 final states; N
    # may reuse 400-, so 19/arm is conservative. Sentinel at all ticks.
    # Include per-update provenance, endpoint/full read-only hashes, bank,
    # two replay checks, fork/trace/archive IO, runtime/initialization.
    components={'product_training':projected_training,'sentinel_400_each':sent_ns*400*12/1e9,
                'full_19_each':full_ns*19*12/1e9,'fork_save_replay_restore':fork*4*12/1e9,
                'bank_and_plan':bank_ns*12/1e9,'panel_transfer':setup*3*12/1e9,
                'source_audit':source_audit*(ntrain*64/32768+3*12)/1e9,'trace_io':io_per*(ntrain+12*400+12*19)/1e9,
                'isolated_process_start_and_extra_hashes':12*max(5.,fork/1e9*4)}
    projection=sum(components.values()); r={'dim':dim,'params':trainer.expected_params(dim),'status':'FEASIBLE' if projection<=3240 else 'INFEASIBLE',
                                          'projected_battery_s':projection,'components_s':components,'seconds':elapsed(start)/1e9,'gpu_high_water':torch.cuda.max_memory_reserved(),'environment':environment(torch,'cuda')}
    data.write_json(dest/'profile.json',r); return r
