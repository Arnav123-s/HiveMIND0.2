"""K12 v5 exact integer reducer. Only the authorized L-only G2 cap differs.

No training dependencies. Missing measurements are explicit, never zeros.
"""

SEEDS = (101, 202, 303)
ARMS = ('N', 'R', 'C', 'P')
ORDERS = (('N','R','C','P'), ('R','C','P','N'), ('C','P','N','R'))
CPU_ORDERS = ('NRC','CRN','RCN','NCR','CNR','RNC')
# Insert P in each original §5.2 order, keeping each pair in reverse order.
CPU_FULL_ORDERS = ('NRCP','PCRN','RPCN','NCPR','CNPR','RPNC')
N_TARGETS = 32768
STATES = tuple(f'{t}+' for t in range(385,400)) + ('400-', '400+')
OPERATING = tuple(f'{t}+' for t in range(385,401))
SUMMARIES = ('mean', '399+', '400-', 'min')
PASS, FAIL, UNKNOWN, INC = 'PASS', 'FAIL', 'UNASSESSED', 'INCONCLUSIVE'
RAM_LIMIT = 10_000_000_000


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def ceildiv(a, b):
    return -(-a // b)


def g2_terms(M, N, C, s):
    """Summary integer totals, v5 with L-only cap (NOT headroom K-H)."""
    require(s in SUMMARIES, 'unknown A summary')
    d = 16 if s == 'mean' else 1
    K, H = d*M, max(C, N)
    L = K-N
    require(M >= 328 and L >= (16*328 if s == 'mean' else 1), 'unidentified A summary')
    J = ceildiv(K,100)
    if s == 'mean':
        J = min(J, ceildiv(L,2))
    q = max(1,min(J,L))
    return dict(d=d,K=K,H=H,L=L,J=J,q=q)


def clock(arm, state):
    t = int(state[:-1]); minus = state.endswith('-')
    return t, t % 16, t + (0 if arm == 'N' else (t-1 if minus else t)//16)


def endpoint_rows(rows, arm):
    require(arm in ARMS, 'bad arm')
    by = {}
    for r in rows:
        label = r['state']
        require(label in STATES and label not in by, 'missing/duplicate/invalid registered endpoint state')
        t,p,n = clock(arm,label)
        require((r['ordinary_b_tick'],r['phase'],r['optimizer_b_updates']) == (t,p,n), 'misclocked state')
        for k in ('A','B','D'):
            require(type(r[k]) is int and 0 <= r[k] <= N_TARGETS, 'invalid correct count')
        by[label] = r
    require(set(by) == set(STATES), 'missing endpoint state (including 400-)')
    if arm == 'N':
        require(all(by['400-'][x] == by['400+'][x] for x in ('A','B','D')), 'N refresh must be identical')
    return by


def summary(by, key, cap=None):
    vals = {u: (by[u][key] if cap is None else min(by[u][key],cap)) for u in STATES}
    low = min(STATES, key=lambda u: vals[u])
    return dict(mean=sum(vals[u] for u in OPERATING), **{'399+':vals['399+'],'400-':vals['400-'],'min':vals[low]},
                minimum_tick=low, minimum_ties=[u for u in STATES if vals[u] == vals[low]])


def outcome(x):
    return UNKNOWN if x is None else PASS if x else FAIL


def combine_checks(xs):
    xs = list(xs)
    return FAIL if FAIL in xs else PASS if xs and all(x == PASS for x in xs) else UNKNOWN


def check_draws(draws):
    """All three extra arms must present the exact 25x64 ordered slot tape."""
    for a in ('R','C','P'):
        tape = draws.get(a)
        require(isinstance(tape,list) and len(tape)==25, 'missing extra draw tape')
        for i,row in enumerate(tape,1):
            require(row['tick']==i*16 and len(row['slots'])==64 and all(type(v) is int and 0<=v<4096 for v in row['slots']), 'wrong draw/cadence')
    require(draws['R']==draws['C']==draws['P'], 'differing slot tapes')
    require(not draws.get('N'), 'N draws extras')


def liveness(extra):
    if extra is None or any(a not in extra for a in ('R','C','P')):
        return UNKNOWN,{}
    totals = {}; changed = {}
    for a in ('R','C','P'):
        es = extra[a]
        if len(es)!=25:
            return UNKNOWN,{}
        if any(not isinstance(e.get('before'),str) or not isinstance(e.get('after'),str) or type(e.get('change_count')) is not int or e['change_count']<0 for e in es):
            return UNKNOWN,{}
        totals[a] = sum(e['change_count'] for e in es)
        changed[a] = sum(e['before']!=e['after'] for e in es)
    ok = changed['C']==25 and 2*totals['C']>=totals['R'] and totals['C']<=2*totals['R']
    return outcome(ok),{'change_count':totals,'changed_hashes':changed,'kind':'committed flipped bits'}


def resource_defaults():
    return {a:{'wall':UNKNOWN,'memory':UNKNOWN} for a in ARMS}


def valid_cpu_blocks(blocks, expected, *, provenance=None, seed=None):
    """Reduce one seed. Only legacy seed-101 NRC receipts omit seed.

    expected: bank hashes and ordinary tape hash from the selected fixture. A
    runner records same-image/binary/CPU/affinity/boot/job evidence. Do not
    subtract separate jobs; every B and bank interval is measured directly.
    """
    orders = CPU_ORDERS if seed is None else CPU_FULL_ORDERS
    seed = 101 if seed is None else seed
    require(seed in SEEDS and expected.get('seed',seed)==seed, 'wrong CPU reference seed')
    arms = orders[0]
    result=resource_defaults(); detail={'blocks':[], 'invalid':[], 'missing':[], 'scope_seed':seed}
    if not isinstance(blocks,list):
        return result,detail
    by={}; duplicated=False
    for block in blocks:
        idx=block.get('block')
        if type(idx) is not int or idx not in range(1,7) or idx in by:
            duplicated=True; detail['invalid'].append('duplicate/unknown timing block'); continue
        by[idx]=block
    paired=[]; hw_sig=None; software_sig=None
    for i,order in enumerate(orders,1):
        block=by.get(i)
        if not block:
            detail['missing'].append(i); continue
        try:
            require(block.get('seed')==seed and block.get('order')==order, 'seed/order mismatch')
            require(block.get('complete') is True and block.get('target_class_verified') is True, 'partial/non-target block')
            e=block['environment']; lifecycles=block['lifecycles']
            require(e['runner_environment']=='github-hosted' and e['os']=='Linux' and e['vcpu']==4 and 14_000_000_000<=e['ram_bytes']<=19_000_000_000, 'wrong CPU class')
            require(all(e.get(k) for k in ('image','image_version','cpu_model','binary','thread_settings','job_id','boot_id','runner_id')), 'missing runtime identity')
            # Across blocks, VM/job may differ; CPU/image/binary/thread settings may not.
            sig=tuple(str(e[k]) for k in ('image','image_version','cpu_model','binary','thread_settings','vcpu'))
            if hw_sig is None: hw_sig=sig
            require(sig==hw_sig, 'changed CPU/image/binary/threads')
            require([x['arm'] for x in lifecycles]==list(order), 'lifecycle order mismatch')
            require(len({x['pid'] for x in lifecycles})==len(arms), 'not fresh processes')
            require(len({x['boundary_hash'] for x in lifecycles})==1, 'A boundary mismatch')
            if provenance:
                require(block.get('selection_sha256')==provenance['selection_sha256'], 'selected shape/selection mismatch')
                require(e['binary']==provenance['binary'] and all(x.get('dim')==provenance['dim'] for x in lifecycles), 'trainer/battery shape/source mismatch')
            times={}; peaks={}; prev=None
            for x in lifecycles:
                a=x['arm']
                sw=x['execution_environment']; sw_sig=tuple(str(sw[k]) for k in ('python','torch','device','cpu_threads','interop_threads','binary','deterministic','tf32'))
                if software_sig is None: software_sig=sw_sig
                require(sw_sig==software_sig and sw['device']=='CPU' and sw['deterministic'] is True and sw['cpu_threads']==4 and sw['interop_threads']==1 and sw['binary']==e['binary'],'CPU executable/runtime drift')
                require(x['seed']==seed and x['a_updates']==400 and x['b_updates']==(400 if a=='N' else 425),'partial update lifecycle')
                require(x.get('warmup_reset') is True and x.get('research_probes') is False and x.get('memory_peak_verified') is True, 'nonmatched CPU lifecycle or unverified process peak')
                require(x['job_id']==e['job_id'] and x['boot_id']==e['boot_id'] and x['runner_id']==e['runner_id'], 'migrated runner/job')
                require(x.get('ordinary_tape_hash')==expected['ordinary_tape_hash'], 'input mismatch')
                require(x.get('bank_hash')==expected['bank_hashes'][a], 'bank hash mismatch')
                require(x.get('draw_tape_hash')==expected['draw_tape_hashes'][a], 'draw tape mismatch')
                require(x.get('bank_occurrences')==(0 if a=='N' else 25600) and x.get('bank_events')==(0 if a=='N' else 402),'incomplete bank measurement')
                require(all(type(x[k]) is int and x[k]>=0 for k in ('bank_ns','b_ns','peak_host_bytes','started_ns','ended_ns')) and x['b_ns']>0 and x['peak_host_bytes']>0, 'invalid elapsed/peak data')
                require(x['started_ns']<x['ended_ns'] and (prev is None or prev<=x['started_ns']), 'nonserial lifecycle')
                require(x['started_ns']<=x['a_end_ns']<=x['b_started_ns']<x['b_ended_ns']<=x['ended_ns'] and x['b_ended_ns']-x['b_started_ns']==x['b_ns'],'incomplete B interval')
                intervals=x['bank_intervals']; gates_expected=[] if a=='N' else ['allocate']+['insert']*400+['freeze']
                require([v['kind'] for v in intervals]==gates_expected,'bank interval sequence')
                last=x['started_ns']; bank_sum=0; occ=0
                for v in intervals:
                    lo,hi=v['start_ns'],v['end_ns']; require(type(lo) is int and type(hi) is int and last<=lo<=hi<=x['a_end_ns'],'overlapping/invalid bank interval')
                    require(v['occurrences']==(64 if v['kind']=='insert' else 0),'bank event count')
                    bank_sum+=hi-lo; occ+=v['occurrences']; last=hi
                require(bank_sum==x['bank_ns'] and occ==x['bank_occurrences'],'direct bank timing mismatch')
                require(x['bank_ns']+x['b_ns']<=x['ended_ns']-x['started_ns'], 'invalid bank/B interval accounting')
                require(a!='N' or x['bank_ns']==0, 'N charged bank')
                times[a]=x['bank_ns']+x['b_ns']; peaks[a]=x['peak_host_bytes']; prev=x['ended_ns']
            paired.append((times,peaks,block))
            detail['blocks'].append({'block':i,'order':order,'environment':e,'peak_host_bytes':peaks,
                                     'bank_ns':{x['arm']:x['bank_ns'] for x in lifecycles},
                                     'b_ns':{x['arm']:x['b_ns'] for x in lifecycles},
                                     'charged_ns':times,'ratios':{a:times[a]/times['N'] for a in arms if a!='N'}})
        except (KeyError,TypeError,ValueError) as exc:
            detail['invalid'].append({'block':i,'reason':str(exc)})
    full=len(paired)==6 and not duplicated and not detail['invalid'] and not detail['missing']
    if full and len({p[2]['lifecycles'][0]['boundary_hash'] for p in paired})!=1:
        detail['invalid'].append('starting state changed between blocks'); full=False
    for a in arms:
        peak=max((p[1][a] for p in paired),default=None)
        result[a]['peak_host_bytes']=peak
        result[a]['memory']=(FAIL if peak is not None and peak>=RAM_LIMIT else PASS if full else UNKNOWN)
        if a=='N':
            result[a]['wall']=PASS if full else UNKNOWN; continue
        gates=[10*p[0][a]<=11*p[0]['N'] for p in paired]
        ratios=[p[0][a]/p[0]['N'] for p in paired]
        result[a].update(wall=(PASS if all(gates) else FAIL if not any(gates) else UNKNOWN) if full else UNKNOWN,
                         block_passes=sum(gates), block_count=len(gates), min_ratio=min(ratios,default=None), max_ratio=max(ratios,default=None))
    return result,detail


def reduce_seed(boundary, rows, draws, extras, d_status, resources=None, updates=None, valid=True):
    """One paired seed; exact endpoints/attribution, independent cost verdicts."""
    require(type(boundary['A']) is int and 0<=boundary['A']<=N_TARGETS and type(boundary['B']) is int and 0<=boundary['B']<=N_TARGETS, 'bad boundary')
    M,b0=boundary['A'],boundary['B']
    require(set(rows)==set(ARMS), 'missing arm')
    by={a:endpoint_rows(rows[a],a) for a in ARMS}
    check_draws(draws)
    A={a:summary(by[a],'A') for a in ARMS}; B={a:summary(by[a],'B') for a in ARMS}; D={a:summary(by[a],'D') for a in ARMS}
    cap=summary(by['P'],'A',cap=M)
    g1={a:{} for a in ('R','C','P')}; g2={a:{} for a in ('R','C')}; decisions={}; p_lines=[]
    for s in SUMMARIES:
        d=16 if s=='mean' else 1; K=d*M; L=K-A['N'][s]
        identified=M>=328 and L>=(16*328 if s=='mean' else 1)
        row=dict(d=d,M=M,K=K,L=L,identified=identified,Z={a:A[a][s] for a in ARMS},Z_P_cap=cap[s],realized_C_over_R_vs_N=(A['C'][s]-A['N'][s])/(A['R'][s]-A['N'][s]) if A['R'][s]!=A['N'][s] else None)
        if not identified or not valid:
            for a in g1: g1[a][s]=UNKNOWN
            for a in g2: g2[a][s]=UNKNOWN
            row['P_detect']=UNKNOWN; p_lines.append(UNKNOWN); decisions[s]=row; continue
        for a in g1:
            g1[a][s]=outcome(2*(A[a][s]-A['N'][s])>=L)
        for a,other in (('R','C'),('C','R')):
            t=g2_terms(M,A['N'][s],A[other][s],s); gap=A[a][s]-t['H']; need1=A['N'][s]+ceildiv(L,2); need2=t['H']+t['q']
            g2[a][s]=outcome(gap>=t['q'])
            row[a]={**t,'gap':gap,'G1':g1[a][s],'G2':g2[a][s], 'binding':'G1' if need1>need2 else 'G2' if need2>need1 else 'both',
                    'G2_implied_by_G1':need1>=need2,'G1_required_total':need1,'G2_required_total':need2}
        t=row['R']; pgap=cap[s]-t['H']; row.update(P_raw=A['P'][s],P_capped=cap[s],P_gap=pgap,P_detect=outcome(pgap>=t['q']))
        p_lines.append(row['P_detect'])
        decisions[s]=row
    bmean=B['N']['mean']-16*b0; bworst=B['N']['min']-b0
    b_gates={}; fractions={}
    for a in ARMS:
        qm=B[a]['mean']-16*b0; wm=B[a]['min']-b0
        b_gates[a]={'mean':outcome(10*qm>=9*bmean) if valid and bmean>=16*328 else UNKNOWN,
                    'worst':outcome(10*wm>=9*bworst) if valid and bworst>=328 else UNKNOWN}
        fractions[a]={'mean_gain':qm,'worst_gain':wm,'mean_gain_kept':qm/bmean if bmean else None,'worst_gain_kept':wm/bworst if bworst else None}
    live,live_detail=liveness(extras)
    if not valid: live=UNKNOWN
    P=combine_checks(p_lines); cb=combine_checks(b_gates['C'].values())
    qual={'D_separation':d_status,'C_liveness':live,'C_B_mean':b_gates['C']['mean'],'C_B_worst':b_gates['C']['worst'],'P_detection':P,
          'A_floors':PASS if valid and all(r['identified'] for r in decisions.values()) else UNKNOWN,
          'B_floors':PASS if valid and bmean>=16*328 and bworst>=328 else UNKNOWN}
    qual_status=combine_checks(qual.values())
    resources=resources or resource_defaults(); updates=updates or {}
    cost={}; observed_kills={a:[] for a in ARMS}; ratios={}
    for a in ARMS:
        res=resources.get(a,{})
        uc=updates.get(a); un=updates.get('N'); ug=outcome(10*uc<=11*un) if type(uc) is int and type(un) is int and un>0 else UNKNOWN
        cost[a]={'B_mean':b_gates[a]['mean'],'B_worst':b_gates[a]['worst'],'updates':ug,'wall':res.get('wall',UNKNOWN),'memory':res.get('memory',UNKNOWN)}
        for k,v in cost[a].items():
            if v==FAIL and (a=='R' or k in ('wall','memory','updates')): observed_kills[a].append('KILL: cost ('+k+')')
    for a in ('R',):
        if g1[a]['mean']==FAIL: observed_kills[a].append('KILL: no protection')
        if g1[a]['mean']==PASS and any(g1[a][s]==FAIL for s in SUMMARIES[1:]): observed_kills[a].append('KILL: transient only')
    if qual_status==PASS:
        for a in ('R',):
            if combine_checks(g1[a].values())==PASS and FAIL in g2[a].values(): observed_kills[a].append('KILL: not A-specific')
    rn_checks=list(g1['R'].values())+list(cost['R'].values())
    rn=combine_checks(rn_checks)
    rc=(INC if qual_status==FAIL else UNKNOWN if qual_status!=PASS else
        PASS if combine_checks(g1['R'].values())==PASS and combine_checks(g2['R'].values())==PASS else
        FAIL if combine_checks(g1['R'].values())==PASS and FAIL in g2['R'].values() else UNKNOWN)
    promotion=('KILL' if observed_kills['R'] else PASS if rn==PASS and rc==PASS else INC if rc==INC else UNKNOWN)
    cwin=PASS if qual_status==PASS and combine_checks(list(g1['C'].values())+list(g2['C'].values())+list(cost['C'].values()))==PASS else UNKNOWN if qual_status!=PASS or UNKNOWN in list(cost['C'].values()) else FAIL
    if not valid:
        # Missing/invalid scientific measurements never become a scientific PASS.
        rn=FAIL if any(v==FAIL for k,v in cost['R'].items() if k in ('wall','memory','updates')) else UNKNOWN
        rc=UNKNOWN
        promotion='KILL' if rn==FAIL else UNKNOWN
    return dict(M=M,b0=b0,A=A,B=B,D=D,summary_decisions=decisions,G1=g1,G2=g2,B_gates=b_gates,B_gains=fractions,
                denominators={'B_mean':bmean,'B_worst':bworst},qualification=qual,C_live_detail=live_detail,
                P_detect=P,P_capped=cap,resources=resources,cost=cost,observed_kills=observed_kills,
                dose_limited=(FAIL in g1['P'].values() and FAIL in g1['R'].values()),R_minus_N=rn,R_minus_C=rc,C_competitive_win=cwin,promotion=promotion,
                D_C_minus_N_sum=D['C']['mean']-D['N']['mean'],D_C_minus_N_mean=(D['C']['mean']-D['N']['mean'])/16,
                D_gain_mean_from_boundary={a:(D[a]['mean']/16-boundary['D']) for a in ARMS} if 'D' in boundary else None)


def aggregate(results):
    present={int(k):v for k,v in results.items()}
    vals=[present.get(s,{}).get('promotion',UNKNOWN) for s in SEEDS]
    return {'promotion':'KILL' if 'KILL' in vals else PASS if all(v==PASS for v in vals) else INC if INC in vals else UNKNOWN,
            'seed_status':dict(zip(SEEDS,vals)), 'seeds_present':sorted(present),
            'R_minus_N':{s:present.get(s,{}).get('R_minus_N',UNKNOWN) for s in SEEDS},
            'R_minus_C':{s:present.get(s,{}).get('R_minus_C',UNKNOWN) for s in SEEDS},
            'kill_labels':{s:present.get(s,{}).get('observed_kills',{}) for s in SEEDS}}


def half_life(raw, M):
    if len(raw)!=400 or M<=0: return {'raw':None,'phase_balanced':None,'status':UNKNOWN}
    def crossing(values, d, first):
        for j in range(len(values)-4):
            if all(2*x<=d*M for x in values[j:j+5]): return {'start':first+j,'right_censored':False}
        return {'start':None,'right_censored':True,'horizon':400,'last_fully_testable_start':396}
    return {'raw':crossing(raw,1,1),'phase_balanced':crossing([sum(raw[i-15:i+1]) for i in range(15,400)],16,16),'cohort':M,
            'label':'biased against valid alternative continuations; not evidence'}


def occurrence_score(labels, prediction, boundary_prediction):
    require(len(labels)==len(prediction)==len(boundary_prediction),'wrong occurrence count')
    before=[x==y for x,y in zip(labels,boundary_prediction)]; after=[x==y for x,y in zip(labels,prediction)]
    loss=sum(b and not a for b,a in zip(before,after)); gain=sum(a and not b for b,a in zip(before,after))
    return dict(correct=sum(after),boundary=sum(before),net_loss=sum(before)-sum(after),gross_loss=loss,gross_gain=gain,frozen_cohort=sum(b and a for b,a in zip(before,after)))


def direct_pair(boundary,n_rows,r_rows,resources,updates,valid=True):
    """Preserve independently observed R−N even if C/P records are missing."""
    byN=endpoint_rows(n_rows,'N'); byR=endpoint_rows(r_rows,'R'); M=boundary['A']; b0=boundary['B']
    A={a:summary(by,'A') for a,by in [('N',byN),('R',byR)]}; B={a:summary(by,'B') for a,by in [('N',byN),('R',byR)]}
    g1={}; floors={}; kill=[]
    for s in SUMMARIES:
        d=16 if s=='mean' else 1; L=d*M-A['N'][s]; floors[s]=L
        g1[s]=outcome(2*(A['R'][s]-A['N'][s])>=L) if valid and M>=328 and L>=(16*328 if s=='mean' else 1) else UNKNOWN
    if g1['mean']==FAIL: kill.append('KILL: no protection')
    if g1['mean']==PASS and any(g1[x]==FAIL for x in SUMMARIES[1:]): kill.append('KILL: transient only')
    nmean=B['N']['mean']-16*b0; nmin=B['N']['min']-b0
    res=resources.get('R',{}); un=updates.get('N'); ur=updates.get('R')
    cost={'B_mean':outcome(10*(B['R']['mean']-16*b0)>=9*nmean) if valid and nmean>=16*328 else UNKNOWN,
          'B_worst':outcome(10*(B['R']['min']-b0)>=9*nmin) if valid and nmin>=328 else UNKNOWN,
          'wall':res.get('wall',UNKNOWN),'memory':res.get('memory',UNKNOWN),
          'updates':outcome(10*ur<=11*un) if type(un) is int and type(ur) is int and un>0 else UNKNOWN}
    kill.extend('KILL: cost ('+k+')' for k,v in cost.items() if v==FAIL)
    rn=combine_checks(list(g1.values())+list(cost.values()))
    return {'M':M,'b0':b0,'A':A,'B':B,'G1':{'R':g1},'cost':{'R':cost},'denominators':{'A_loss':floors,'B_mean':nmean,'B_worst':nmin},
            'R_minus_N':rn,'R_minus_C':UNKNOWN,'observed_kills':{'R':kill},'promotion':'KILL' if kill else UNKNOWN,'missing_comparator_observations':True}
