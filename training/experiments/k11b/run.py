"""K11b entry points. T4 run and target-CPU timing are explicit, never auto-launched.

Every training/profile child verifies a passing mandatory data-only preflight.
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path
from . import data, gates, preflight, lifecycle

ROOT=preflight.ROOT
MOD='training.experiments.k11b.run'

# The original payload fingerprint covers the reducer and CPU driver too.
# Permit precisely the archived selection, never arbitrary old binaries.
K11B_SELECTION_SHA='c15295750a482aa050b2f7d4f6f51367beb8e74b00581b6dcf1a8f464dafffd7'


def preset(): return data.load_json(preflight.PRESET)
def now(): return time.monotonic()


def proc_tree(pid):
    """Linux RSS snapshot across the child process tree (threads aren't processes)."""
    seen=set(); rss=0; hwm=0
    def visit(p):
        nonlocal rss,hwm
        if p in seen: return
        try:
            st=Path(f'/proc/{p}/status').read_text().splitlines()
            d={x.split(':',1)[0]:x.split(':',1)[1].strip() for x in st if ':' in x}
            seen.add(p); rss+=int(d.get('VmRSS','0 kB').split()[0])*1024
            if p==pid: hwm=int(d.get('VmHWM','0 kB').split()[0])*1024
            sub=set()
            for t in Path(f'/proc/{p}/task').iterdir():
                try: sub.update(map(int,(t/'children').read_text().split()))
                except (FileNotFoundError,ProcessLookupError,PermissionError): pass
            for c in sub: visit(c)
        except (FileNotFoundError,ProcessLookupError,PermissionError): pass
    visit(pid)
    return rss,hwm,max(0,len(seen)-1)


def child(args, log, *, device, timeout=None, ram_stop=False):
    log=Path(log); log.parent.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONHASHSEED='0',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2' if device=='cuda' else '4',
             MKL_NUM_THREADS='2' if device=='cuda' else '4',OPENBLAS_NUM_THREADS='2' if device=='cuda' else '4')
    cmd=[sys.executable,'-B','-u','-m',MOD]+list(map(str,args)); ts=now(); maxrss=maxhwm=desc=0; stopped=None
    with log.open('w',encoding='utf-8') as f:
        p=subprocess.Popen(cmd, cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        while p.poll() is None:
            rss,hwm,n=proc_tree(p.pid); maxrss=max(maxrss,rss); maxhwm=max(maxhwm,hwm); desc=max(desc,n)
            if ram_stop and max(maxrss,maxhwm)>=gates.RAM_LIMIT: stopped='measured_host_RAM_overrun'; p.kill(); break
            if timeout is not None and now()-ts>=timeout: stopped='deadline'; p.kill(); break
            time.sleep(.05)
        rc=p.wait()
    res=dict(exit_code=rc,elapsed_s=now()-ts,stopped=stopped,peak_tree_sampled_bytes=maxrss,peak_root_hwm_sampled_bytes=maxhwm,descendants_seen=desc,pid=p.pid,log=str(log))
    if rc!=0: print('child failure:',res,flush=True); print(log.read_text(errors='replace')[-5000:],flush=True)
    return res


def common(a): return ['--archive',str(a.archive.resolve()),'--package-xml',str(a.package_xml.resolve())]


def check_selection(path):
    p=Path(path); r=data.load_json(p); reg=preset()['shape_registry']
    sel_sha=data.sha(data.jbytes(r))
    compatible=sel_sha==K11B_SELECTION_SHA or r['code_fingerprint']==preflight.fingerprint()[0]
    gates.require(r['status']=='SELECTED' and compatible and r['manifest_sha256']==data.MANIFEST_SHA,'selection receipt drift')
    gates.require(r['shape_registry']==reg and r['dim'] in [x['dim'] for x in reg] and r['selected_parameter_count']==next(x['parameters'] for x in reg if x['dim']==r['dim']), 'selection shape not registered')
    widths=[x['dim'] for x in reg]; profiles=r['profiles']; ix=widths.index(r['dim'])
    gates.require([x['dim'] for x in profiles]==widths[:ix+1] and profiles[-1]['status']=='FEASIBLE' and profiles[-1]['projected_battery_s']<=3240,'selection not largest-first feasible')
    gates.require(all(x['status'] in ('INFEASIBLE','INFEASIBLE_TRAINING_ALONE','INFEASIBLE_OOM') for x in profiles[:-1]), 'unprofiled larger shape')
    e=r['T4_environment']; gates.require(e==profiles[-1]['environment'] and 'T4' in e['device'] and e['deterministic'] is True and e['tf32'] is False and e['binary']==r['code_fingerprint'] and r['spec_sha256']==data.SPEC_SHA,'invalid T4 selection environment')
    return r,sel_sha


def t4(a):
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    pre=out/'preflight'; preflight.run(a.archive,a.package_xml,pre); path=pre/'preflight.json'
    # Do not import CUDA or execute even an unscored trainer until tests +
    # real archive hash + separation are verified PASS above.
    profiles=[]; profile_start=now(); reg=preset()['shape_registry']; selected=None
    for item in reg:
        dim=item['dim']; dest=out/'profiles'/str(dim)
        command=['profile-child',*common(a),'--preflight',path,'--dim',dim,'--out',dest]
        result=child(command,out/'profiles'/f'{dim}.log',device='cuda',timeout=300)
        if result['exit_code']!=0:
            txt=Path(result['log']).read_text(errors='replace')
            if 'out of memory' in txt.lower() and result['stopped'] is None:
                r={'dim':dim,'params':item['parameters'],'status':'INFEASIBLE_OOM','process':result}
            else:
                profiles.append({'dim':dim,'status':'UNASSESSED_PROFILE','process':result}); data.write_json(out/'profiles.json',profiles)
                raise RuntimeError('unverified larger shape/profile; no scored training')
        else:
            r=data.load_json(dest/'profile.json'); r['process']=result
            if r['status']=='FEASIBLE' or r['status']=='INFEASIBLE':
                # Measure subprocess startup/import/fixture overhead rather than
                # assume the model-only stopwatch covers it.
                extra=max(0.,result['elapsed_s']-r['seconds']-5.)*12
                r['process_overhead_correction_s']=extra; r['projected_battery_s']+=extra
                r['status']='FEASIBLE' if r['projected_battery_s']<=3240 else 'INFEASIBLE'
        profiles.append(r); data.write_json(out/'profiles.json',profiles)
        print('PROFILE',dim,r['status'],r.get('projected_battery_s'),flush=True)
        if r['status']=='FEASIBLE': selected=r; break
    if selected is None:
        data.write_json(out/'battery.json',{'status':'UNASSESSED_NO_FEASIBLE_SHAPE','completed_arms':[],'actual_battery_s':None,'profile_s':now()-profile_start})
        reduce_run(out,None); return
    dim=selected['dim']; selection={'status':'SELECTED','dim':dim,'selected_parameter_count':selected['params'],'shape_registry':reg,'profiles':profiles,
                                    'profile_s':now()-profile_start,'code_fingerprint':preflight.fingerprint()[0],'manifest_sha256':data.MANIFEST_SHA,
                                    'preflight_sha256':data.sha(path.read_bytes()),'selected_projected_battery_s':selected['projected_battery_s'],'spec_sha256':data.SPEC_SHA,'T4_environment':selected['environment']}
    data.write_json(out/'selection.json',selection); check_selection(out/'selection.json')
    start=now(); completed=[]; failed=[]; fx=data.Fixture(a.archive,a.package_xml)
    for seed,order in zip(gates.SEEDS,gates.ORDERS):
        seed_dir=out/'seeds'/str(seed); seed_dir.mkdir(parents=True,exist_ok=True); plan=data.reference_plan(fx,seed); data.write_json(seed_dir/'reference-plan.json',plan)
        for arm in order:
            remaining=3600-(now()-start)
            if remaining<=0: failed.append({'seed':seed,'arm':arm,'reason':'battery deadline'}); break
            dest=seed_dir/arm
            r=child(['t4-child',*common(a),'--preflight',path,'--dim',dim,'--seed',seed,'--arm',arm,'--out',dest,'--shared',seed_dir/'common-A'],seed_dir/f'{arm}.log',device='cuda',timeout=remaining)
            if r['exit_code']!=0:
                failed.append({'seed':seed,'arm':arm,'process':r}); break
            report=data.load_json(dest/'arm.json'); report['process_tree']=r
            report['T4_peaks']['host_process_tree_peak_bytes']=max(report['T4_peaks']['host_self_bytes'],r['peak_tree_sampled_bytes'],r['peak_root_hwm_sampled_bytes'])
            data.write_json(dest/'arm.json',report); completed.append({'seed':seed,'arm':arm,'path':str(dest.relative_to(out))})
            data.write_json(out/'battery.json',{'status':'IN_PROGRESS','completed_arms':completed,'failed':failed,'actual_battery_s':now()-start})
        if failed: break
    wall=now()-start; status='COMPLETE' if len(completed)==12 and wall<3600 else 'UNASSESSED_INCOMPLETE_OR_BUDGET'
    data.write_json(out/'battery.json',{'status':status,'completed_arms':completed,'failed':failed,'actual_battery_s':wall,'profile_s':selection['profile_s'],'dim':dim})
    reduce_run(out,a.cpu_report)
    # Include reduction and result/trace I/O in battery time, not profile or preflight.
    final_wall=now()-start; battery=data.load_json(out/'battery.json'); battery['actual_battery_s']=final_wall
    if final_wall>=3600: battery['status']='UNASSESSED_INCOMPLETE_OR_BUDGET'
    data.write_json(out/'battery.json',battery); reduce_run(out,a.cpu_report)


def target_cpu():
    """Require actual GitHub-hosted registered target, not Colab or local CPU."""
    mem=int(next(l for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemTotal:')).split()[1])*1024
    cpu=next(l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name'))
    e={'runner_environment':os.environ.get('RUNNER_ENVIRONMENT'),'os':platform.system(),'vcpu':len(os.sched_getaffinity(0)),
       'ram_bytes':mem,'image':os.environ.get('ImageOS'),'image_version':os.environ.get('ImageVersion'),'cpu_model':cpu,
       'binary':preflight.fingerprint()[0],'thread_settings':{'torch':4,'interop':1,'OMP':4,'MKL':4},
       'job_id':':'.join(os.environ.get(k,'') for k in ('GITHUB_RUN_ID','GITHUB_RUN_ATTEMPT','GITHUB_JOB')),
       'runner_id':os.environ.get('RUNNER_NAME'),'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
    gates.require(os.environ.get('GITHUB_ACTIONS')=='true' and e['runner_environment']=='github-hosted' and e['os']=='Linux' and e['vcpu']==4 and 14_000_000_000<=mem<=19_000_000_000,'registered GitHub-hosted Linux 4 vCPU/16 GB CPU runner required')
    gates.require(all(e.get(k) for k in ('image','image_version','cpu_model','runner_id','boot_id')) and all(os.environ.get(k) for k in ('GITHUB_RUN_ID','GITHUB_RUN_ATTEMPT','GITHUB_JOB')),'missing runner provenance')
    return e


def cpu_resources(entry, plan, selection_sha, binary, dim, seed):
    """Rebuild cost from raw evidence even when the receipt includes a summary."""
    provenance={'selection_sha256':selection_sha,'binary':binary,'dim':dim}
    res,detail=gates.valid_cpu_blocks(entry.get('blocks',[]),plan,provenance=provenance,seed=seed)
    # A verified hard overrun stands independently of complete timing pairs.
    for over in entry.get('overruns',[]):
        e=over.get('environment',{}); arm=over.get('arm')
        if (arm in (gates.ARMS if seed is not None else gates.CPU_ORDERS[0])
            and over.get('seed')==detail['scope_seed'] and over.get('selection_sha256')==selection_sha
            and over.get('target_class_verified') is True and e.get('binary')==binary
            and e.get('runner_environment')=='github-hosted' and e.get('os')=='Linux'
            and e.get('vcpu')==4 and 14_000_000_000<=e.get('ram_bytes',0)<=19_000_000_000
            and type(over.get('peak_host_bytes')) is int and over['peak_host_bytes']>=gates.RAM_LIMIT):
            res[arm]['memory']=gates.FAIL
            res[arm]['peak_host_bytes']=max(res[arm].get('peak_host_bytes') or 0,over['peak_host_bytes'])
    return res,detail


def cpu(a):
    e=target_cpu(); selection,sel_sha=check_selection(a.selection); dim=selection['dim']
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=False); pre=out/'preflight'; preflight.run(a.archive,a.package_xml,pre); path=pre/'preflight.json'
    fx=data.Fixture(a.archive,a.package_xml)
    data.write_json(out/'selection.json',selection)
    receipt={'schema':'k11b-cpu-v2','selection_sha256':sel_sha,'binary':e['binary'],'seeds':{}}
    for seed in gates.SEEDS:
        root=out/'seeds'/str(seed)
        plan=data.reference_plan(fx,seed)
        data.write_json(root/'cpu-reference-plan.json',plan)
        entry=receipt['seeds'][str(seed)]={'blocks':[],'overruns':[],'failures':[]}
        for i,order in enumerate(gates.CPU_FULL_ORDERS,1):
            bdir=root/f'block-{i}'
            envfile=bdir/'environment.json'; data.write_json(envfile,e)
            identity=dict(block=i,seed=seed,target_class_verified=True,environment=e,selection_sha256=sel_sha)
            block=dict(identity,order=order,lifecycles=[])
            for arm in order:
                gates.require(target_cpu()==e,'CPU runner migrated')
                dest=bdir/arm
                r=child(['cpu-child',*common(a),'--preflight',path,'--dim',dim,'--seed',seed,'--arm',arm,'--out',dest,'--environment',envfile],bdir/f'{arm}.log',device='cpu',ram_stop=True)
                peak=max(r['peak_tree_sampled_bytes'],r['peak_root_hwm_sampled_bytes'])
                if r['exit_code']==0:
                    report=data.load_json(dest/'cpu-arm.json')
                    peak=max(peak,report['peak_host_bytes'])
                    report.update(process_tree=r,peak_host_bytes=peak,memory_peak_verified=r['descendants_seen']==0)
                    data.write_json(dest/'cpu-arm.json',report)
                    block['lifecycles'].append(report)
                if peak>=gates.RAM_LIMIT:
                    entry['overruns'].append(dict(identity,arm=arm,peak_host_bytes=peak))
                if r['exit_code']!=0:
                    entry['failures'].append(dict(block=i,arm=arm,process=r))
                    break
            block['complete']=len(block['lifecycles'])==len(order) and target_cpu()==e
            entry['blocks'].append(block)
            cost,detail=cpu_resources(entry,plan,sel_sha,e['binary'],dim,seed)
            entry['cost']=cost
            entry['reduction']=detail
            data.write_json(out/'cpu-blocks.json',receipt)
            lifecycle.ledger(out/'watch-ledger.jsonl',{'kind':'CPU_block','seed':seed,'within_job_CPU_bank_timing':block,'final_verdict':cost})
            print('CPU',seed,i,order,cost,flush=True)
            if entry['failures']: break
    print('CPU timing receipt',out/'cpu-blocks.json',flush=True)
    for entry in receipt['seeds'].values():
        gates.require(not entry['failures'] and not entry['reduction']['invalid'] and not entry['reduction']['missing'],
                      'incomplete or invalid CPU certification; see cpu-blocks.json')


def summarize_diagnostics(rec):
    by=gates.endpoint_rows(rec['endpoints'],rec['arm']); a=gates.summary(by,'A'); out={}
    for s in gates.SUMMARIES:
        keys=gates.OPERATING if s=='mean' else (a['minimum_tick'] if s=='min' else s,)
        row={'ticks':list(keys),'A_Z':a[s],'d':len(keys)}
        for role in ('A','B','D'):
            ms=[by[u]['metrics'][role] for u in keys]
            row[role]={k:sum(m[k] for m in ms)/len(ms) for k in ('correct','bpb','gross_loss','gross_gain','net_loss','frozen_cohort')}
            row[role]['frozen_cohort_retention']=row[role]['frozen_cohort']/rec['boundary']['counts'][role] if rec['boundary']['counts'][role] else None
        out[s]=row
    return out


def reduce_run(out,cpu_report):
    out=Path(out); recs={}; plans={}; results={}; details={}; arm_table=[]
    battery=data.load_json(out/'battery.json') if (out/'battery.json').exists() else {'status':'UNASSESSED','completed_arms':[]}
    selection,sel_sha=check_selection(out/'selection.json') if (out/'selection.json').exists() else (None,None)
    cpu_data=data.load_json(cpu_report) if cpu_report and Path(cpu_report).exists() else None
    widened=cpu_data is not None and cpu_data.get('schema')=='k11b-cpu-v2'
    if cpu_data is not None:
        gates.require(selection is not None and cpu_data.get('selection_sha256')==sel_sha,'CPU receipt belongs to another selection')
        if widened:
            gates.require(cpu_data.get('binary')==preflight.fingerprint()[0], 'CPU certification binary mismatch')
        else:
            gates.require('schema' not in cpu_data and cpu_data.get('seed')==101,'unknown CPU receipt format')
    if (out/'preflight/D-separation.json').exists():
        sep=data.load_json(out/'preflight/D-separation.json'); dstatus=sep['status']
    else: sep=None; dstatus=gates.UNKNOWN
    for seed in gates.SEEDS:
        p=out/'seeds'/str(seed)/'reference-plan.json'
        if p.exists(): plans[seed]=data.load_json(p)
        rr={}
        res=gates.resource_defaults(); timing={}
        if cpu_data is not None and seed in plans:
            if widened:
                entry=cpu_data['seeds'].get(str(seed),{})
                res,timing=cpu_resources(entry,plans[seed],sel_sha,cpu_data['binary'],selection['dim'],seed)
            elif seed==101:
                res,timing=cpu_resources(cpu_data,plans[seed],sel_sha,selection['code_fingerprint'],selection['dim'],None)
        for arm in gates.ARMS:
            rpath=out/'seeds'/str(seed)/arm/'arm.json'
            if rpath.exists():
                r=data.load_json(rpath); rr[arm]=r
                try: diag=summarize_diagnostics(r)
                except Exception as exc: diag={'error':repr(exc)}
                arm_table.append({'seed':seed,'arm':arm,'status':'MEASURED_T4','M':r['boundary']['counts']['A'],'half_life':r['half_life'],
                                  'summaries':diag,'peak_T4':r['T4_peaks'],'replay_memory':r['bank'],'updates':r['total_updates'],'T4_times_ns':r['T4_times_ns'],'CPU':res[arm]})
            else: arm_table.append({'seed':seed,'arm':arm,'status':'UNASSESSED','CPU':res[arm]})
        recs[seed]=rr; details[seed]={'CPU_timing':timing,'CPU_resources':res}
        if not rr or not {'N','R'}<=set(rr):
            kills={arm:['KILL: cost (memory)'] for arm in gates.ARMS if res[arm]['memory']==gates.FAIL}
            if kills: results[seed]={'promotion':'KILL' if 'R' in kills else gates.UNKNOWN,'R_minus_N':gates.FAIL if 'R' in kills else gates.UNKNOWN,'R_minus_C':gates.UNKNOWN,'observed_kills':kills}
            continue
        pair_valid=False
        try:
            boundary=rr['N']['boundary']; plan=plans[seed]
            def arm_valid(arm):
                r=rr[arm]
                return (r['boundary']==boundary and r['validity']['full_A_hash']==boundary['hash'] and r['validity']['zero_churn'] and r['validity']['restore_and_next_update_exact'] and r['validity']['read_only_probes'] and r['validity']['ordinary_tape_hash']==plan['ordinary_tape_hash'] and r['validity']['ordinary_payload_hash']==plan['ordinary_payload_hash'] and r['bank']['hash']==plan['bank_hashes'][arm] and r['schedule_clock']==800 and r['A_updates']==400 and r['B_updates']==(400 if arm=='N' else 425) and r['draws']==(plan['draw_tape'] if arm!='N' else []) and r['environment']==selection['T4_environment'] and r['dim']==selection['dim'])
            pair_valid=all(arm_valid(a) for a in ('N','R'))
            valid=len(rr)==4 and all(arm_valid(a) for a in gates.ARMS)
            if valid:
                result=gates.reduce_seed(boundary['counts'],{a:r['endpoints'] for a,r in rr.items()},{a:r['draws'] for a,r in rr.items()},
                                         {a:r['extras'] for a,r in rr.items() if a!='N'},dstatus,res,{a:r['B_updates'] for a,r in rr.items()},valid=True)
            else:
                details[seed]['invalid_or_missing_arms']=[a for a in gates.ARMS if a not in rr or not arm_valid(a)]
                result=gates.direct_pair(boundary['counts'],rr['N']['endpoints'],rr['R']['endpoints'],res,{a:r['B_updates'] for a,r in rr.items()},valid=pair_valid)
            if sep: result['D_sigma']=sep['D_sigma']
            results[seed]=result
        except (ValueError,KeyError,TypeError) as exc:
            details[seed]['reduction_error']=repr(exc)
            # Try the independent direct pair even if C/P/slot records are broken.
            try: results[seed]=gates.direct_pair(rr['N']['boundary']['counts'],rr['N']['endpoints'],rr['R']['endpoints'],res,{a:r['B_updates'] for a,r in rr.items()},valid=pair_valid)
            except Exception: pass
    overall=gates.aggregate(results)
    if battery['status']!='COMPLETE' and overall['promotion']==gates.PASS: overall['promotion']=gates.UNKNOWN
    report={'overall':overall,'seed_decisions':results,'details':details,'battery':battery,'D_separation':sep,'CPU_receipt_present':cpu_data is not None,
            'CPU_scope_note':('Six matched N/R/C/P blocks per seed (101, 202, 303); no imputation' if widened else
                              'Legacy seed 101 N/R/C only' if cpu_data is not None else 'No CPU receipt'), 'arm_diagnostics':arm_table,
            'preset':preset()}
    data.write_json(out/'verdict.json',report)
    # Compact tabular companion; nested raw counts and all gate receipts stay JSON.
    with (out/'results.csv').open('w',newline='') as f:
        cols=['seed','arm','status','M','A_mean','A_399plus','A_400minus','A_min','A_min_tick','B_gain_kept_mean','B_gain_kept_worst','A_bpb_mean','B_bpb_mean','D_bpb_mean','A_half_life','phase_balanced_half_life','optimizer_updates','charged_T4_s','peak_T4_host_bytes','peak_T4_gpu_bytes','CPU_peak_host_bytes','CPU_wall_gate','CPU_memory_gate','replay_payload_bytes','replay_allocated_bytes','verdict']
        w=csv.DictWriter(f,fieldnames=cols); w.writeheader()
        for t in arm_table:
            seed,arm=t['seed'],t['arm']; s=results.get(seed,{}); raw=recs[seed].get(arm); row={'seed':seed,'arm':arm,'status':t['status'],'CPU_wall_gate':t['CPU']['wall'],'CPU_memory_gate':t['CPU']['memory'],'CPU_peak_host_bytes':t['CPU'].get('peak_host_bytes'),'verdict':s.get('promotion',gates.UNKNOWN)}
            if raw and 'mean' in t['summaries']:
                sm=t['summaries']; m=t['M']; bg=s.get('B_gains',{}).get(arm,{})
                row.update(M=m,A_mean=sm['mean']['A_Z']/(16*m) if m else None,A_399plus=sm['399+']['A_Z']/m if m else None,A_400minus=sm['400-']['A_Z']/m if m else None,A_min=sm['min']['A_Z']/m if m else None,A_min_tick=sm['min']['ticks'][0],
                           B_gain_kept_mean=bg.get('mean_gain_kept'),B_gain_kept_worst=bg.get('worst_gain_kept'),A_bpb_mean=sm['mean']['A']['bpb'],B_bpb_mean=sm['mean']['B']['bpb'],D_bpb_mean=sm['mean']['D']['bpb'],
                           A_half_life=json.dumps(raw['half_life'].get('raw')),phase_balanced_half_life=json.dumps(raw['half_life'].get('phase_balanced')),optimizer_updates=raw['total_updates'],charged_T4_s=raw['T4_times_ns']['charged_B_provisional']/1e9,
                           peak_T4_host_bytes=raw['T4_peaks'].get('host_process_tree_peak_bytes'),peak_T4_gpu_bytes=raw['T4_peaks']['gpu_reserved_bytes'],replay_payload_bytes=raw['bank']['payload_bytes'],replay_allocated_bytes=raw['bank']['allocated_bytes_with_staging_bound'])
            w.writerow(row)
    watch=out/'watch-ledger.jsonl'; watch.write_text('')
    for seed,order in zip(gates.SEEDS,gates.ORDERS):
        for arm in order:
            p=out/'seeds'/str(seed)/arm/'watch-ledger.jsonl'
            if p.exists():
                with watch.open('a') as f: f.write(p.read_text())
    lifecycle.ledger(watch,{'kind':'CPU_certification','within_job_CPU_bank_timing':cpu_data if cpu_data is not None else {'status':gates.UNKNOWN,'reason':'No matched target-CPU receipt; T4 ratios provisional'}})
    units=data.load_json(out/'colab-units.json') if (out/'colab-units.json').exists() else {'status':gates.UNKNOWN,'method':'owner observed UI balance before/after'}
    lifecycle.ledger(watch,{'kind':'billing_and_verdict','Colab_units':units,'within_job_CPU_bank_timing':{s:d['CPU_timing'] for s,d in details.items()},'final_verdict':overall})
    print('FINAL VERDICT AGAINST PRESET:',json.dumps(overall,indent=2),flush=True)
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__); sub=ap.add_subparsers(dest='mode',required=True)
    for mode in ('preflight','t4','cpu','profile-child','t4-child','cpu-child'):
        p=sub.add_parser(mode); p.add_argument('--archive',required=True,type=Path); p.add_argument('--package-xml',required=True,type=Path); p.add_argument('--out',required=True,type=Path)
        if mode=='t4': p.add_argument('--cpu-report',type=Path)
        if mode=='cpu': p.add_argument('--selection',required=True,type=Path)
        if mode.endswith('-child'):
            p.add_argument('--preflight',required=True,type=Path); p.add_argument('--dim',required=True,type=int)
            if mode!='profile-child': p.add_argument('--seed',required=True,type=int); p.add_argument('--arm',required=True,choices=gates.ARMS)
            if mode=='t4-child': p.add_argument('--shared',required=True,type=Path)
            if mode=='cpu-child': p.add_argument('--environment',required=True,type=Path)
    p=sub.add_parser('reduce'); p.add_argument('--out',required=True,type=Path); p.add_argument('--cpu-report',type=Path)
    a=ap.parse_args()
    if a.mode=='preflight': preflight.run(a.archive,a.package_xml,a.out)
    elif a.mode=='t4':
        try: t4(a)
        except Exception:
            if a.out.exists(): data.write_json(a.out/'failure.json',{'exception':traceback.format_exc(),'promotion':gates.UNKNOWN}); lifecycle.ledger(a.out/'watch-ledger.jsonl',{'kind':'failure','final_verdict':gates.UNKNOWN})
            raise
    elif a.mode=='cpu': cpu(a)
    elif a.mode=='reduce': reduce_run(a.out,a.cpu_report)
    else:
        preflight.require_pass(a.preflight,a.archive,a.package_xml)
        gates.require(a.dim in [x['dim'] for x in preset()['shape_registry']],'unregistered shape')
        from . import trainer
        device='cpu' if a.mode=='cpu-child' else 'cuda'
        if device=='cpu': gates.require(data.load_json(a.environment)==target_cpu(),'wrong CPU runner')
        torch=trainer.setup_torch(device); fx=data.Fixture(a.archive,a.package_xml)
        if a.mode=='profile-child': lifecycle.profile(fx,torch,a.dim,a.out)
        elif a.mode=='t4-child': lifecycle.t4_arm(fx,torch,a.seed,a.dim,a.arm,a.out,a.shared)
        else: lifecycle.cpu_arm(fx,torch,a.seed,a.dim,a.arm,a.out,data.load_json(a.environment))

if __name__=='__main__': main()
