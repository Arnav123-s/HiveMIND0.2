"""Independent (stdlib) replay of O4 pilot sham capacities and diagnostic ledgers.

Does not import the diagnostic runner. Recomputes selection from the released
structural catalogue, all off-support direction capacities from bit deltas,
and all reported diagnostic counts from the individual result rows. It does
not claim to repeat expensive intervention inference itself.
"""
import argparse
import base64
import bisect
import collections
import hashlib
import gzip
import json
import math
import pathlib
import random
import struct

from training.experiments.o4_catalogue_verify import (
    SHAPES, N_BITS, bit, read_json, require, rows, sha256,
)

OFFSETS = [0]
for shape in SHAPES:
    OFFSETS.append(OFFSETS[-1]+math.prod(shape))


def resolve(path):
    path=pathlib.Path(path)
    if path.is_file():
        return path
    other=pathlib.Path(str(path)+'.gz')
    if other.is_file():
        return other
    return path


def source_bytes(path):
    path=resolve(path)
    return gzip.decompress(path.read_bytes()) if path.suffix=='.gz' else path.read_bytes()


def source_hash(path):
    return hashlib.sha256(source_bytes(path)).hexdigest()


def json_lines(path):
    return [json.loads(line) for line in source_bytes(path).splitlines() if line.strip()]


def load_any(path):
    return json.loads(source_bytes(path))


def support_coordinates(support, values):
    result = []
    for idx, value in zip(support, values):
        layer = bisect.bisect_right(OFFSETS, idx)-1
        row, col = divmod(idx-OFFSETS[layer], SHAPES[layer][1])
        result.append([layer,row,col,value])
    return result


def capacities(packed, support, post):
    result = []
    for layer, (lo, hi) in enumerate(zip(OFFSETS, OFFSETS[1:])):
        start = bisect.bisect_left(support, lo)
        end = bisect.bisect_left(support, hi)
        current = [bit(packed, q) for q in support[start:end]]
        tally = collections.Counter(zip(current,post[start:end]))
        outside_one = int.from_bytes(packed[lo//8:hi//8],'little').bit_count()-sum(current)
        outside_zero = hi-lo-(end-start)-outside_one
        up,down,noop_zero,noop_one = (tally[0,1],tally[1,0],tally[0,0],tally[1,1])
        result.append(dict(layer=layer,outside_S_zero=outside_zero,outside_S_one=outside_one,
                           up=up,down=down,noop_zero=noop_zero,noop_one=noop_one,
                           realized_feasible=outside_zero>=up and outside_one>=down,
                           all_assignments_feasible=outside_zero>=up+noop_zero and
                           outside_one>=down+noop_one))
    return result


def replay_shams(root, complete, selected, heavy_ids):
    filed = {e['id']:e for e in rows(root/'all_admitted_sham.jsonl.gz')}
    require(set(filed)=={e['id'] for e in complete}, 'filed sham feasibility IDs mismatch')
    diagnostic = {e['id']:e for e in json_lines(root/'diagnostic_events.jsonl')}
    require(set(diagnostic)=={e['id'] for e in selected}, 'diagnostic selection IDs mismatch')
    realized = full = 0
    raw_selected = {}
    grouped = collections.defaultdict(list)
    for event in complete:
        grouped[(event['task'],event['seed'])].append(event)
    for (task,seed), events in grouped.items():
        path = root/f'{task}-{seed}'/'steps.jsonl.gz'
        births = {e['fix_step']:e for e in events}
        require(len(births)==len(events), 'more than one admitted birth on same commit')
        losses = collections.defaultdict(list)
        for e in events:
            losses[e['loss_step']].append(e)
        active = {}
        for ix, row in enumerate(rows(path)):
            if ix==0:
                packed = bytearray(base64.b64decode(row['initial_bits_b64'],validate=True))
                require(len(packed)==N_BITS//8, 'bad initial tape length')
                continue
            changes = tuple(i for i, in struct.iter_unpack('<I',base64.b64decode(row['changes_b64'],validate=True)))
            for i in changes:
                packed[i>>3] ^= 1 << (i&7)
            if ix in births:
                e = births[ix]
                active[e['id']] = changes, bytes(bit(packed,i) for i in changes)
            for e in losses[ix]:
                s,v = active.pop(e['id'])
                detail = capacities(packed,s,v)
                count = sum(d['up']+d['down'] for d in detail)
                okay = all(d['realized_feasible'] for d in detail)
                okay_full = all(d['all_assignments_feasible'] for d in detail)
                expected = filed[e['id']]
                require(e['r']==count==expected['r'], f"{e['id']}: wrong reverted count")
                require(expected['sham_availability']==detail and
                        expected['sham_feasible_realized'] is okay and
                        expected['sham_feasible_all_assignments'] is okay_full,
                        f"{e['id']}: capacity mismatch")
                realized += okay
                full += okay_full
                if e['id'] in diagnostic:
                    d = diagnostic[e['id']]
                    require(d['support']==support_coordinates(s,v),f"{e['id']}: diagnostic support mismatch")
                    for k,value in e.items():
                        require(d[k]==value,f"{e['id']}: diagnostic event {k} mismatch")
                    require(d['heavy_diagnostic'] is (e['id'] in heavy_ids) and
                            d['positive_r_supplement'] is (e['r']>0),'diagnostic routing drift')
                    raw_selected[e['id']] = dict(event=d,packed=bytes(packed),support=dict(zip(s,v)),
                                                  capacities=detail)
        require(not active, 'some complete events never linked')
    return dict(verified=len(filed),realized_feasible=realized,all_assignments_feasible=full),raw_selected


def stable_rng(seed,event_id,arm):
    key=json.dumps([seed,str(event_id),arm],separators=(',',':'))
    return random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest(),'big'))


def global_coord(layer,row,col):
    require(type(layer) is int and 0<=layer<len(SHAPES),'bad layer')
    nr,nc=SHAPES[layer]
    require(type(row) is int and type(col) is int and 0<=row<nr and 0<=col<nc,'bad local coord')
    return OFFSETS[layer]+row*nc+col


def check_sham(row,raw,seed):
    if 'sham_feasible' not in row:
        return
    eid=row['id']; feasible=all(c['realized_feasible'] for c in raw['capacities'])
    require(row['sham_feasible'] is feasible,f'{eid}: native sham capacity mismatch')
    if not feasible:
        require(row.get('sham_addresses') is None,f'{eid}: infeasible sham has addresses')
        return
    got=row['sham_addresses']
    require(len(got)==row['r'],f'{eid}: sham must change exactly r addresses')
    # Generate the outcome-independent address ordering from published seed;
    # independently check each address against the actual reconstructed L bits.
    expected=[]
    for layer,cap in enumerate(raw['capacities']):
        n=math.prod(SHAPES[layer]); nc=SHAPES[layer][1]
        order=list(range(n))
        if cap['up'] or cap['down']:
            stable_rng(seed,eid,f'sham-permute-addresses/{layer}').shuffle(order)
        remaining=[cap['up'],cap['down']]
        for ix in order:
            q=OFFSETS[layer]+ix
            if q in raw['support']:
                continue
            old=bit(raw['packed'],q)
            if remaining[old]:
                r,c=divmod(ix,nc)
                expected.append([layer,r,c,1-old]); remaining[old]-=1
                if not any(remaining):
                    break
        require(not any(remaining),f'{eid}: independent sham ordering exhausted')
    require(got==sorted(expected),f'{eid}: sham directions, coordinates or seed order mismatch')


def check_attribution(row,raw):
    a=row.get('attribution',{})
    cat=a.get('class','UNRESOLVED')
    if 'singles_tested' not in a:
        require(cat=='UNRESOLVED','missing attribution measurements with claimed class')
        return
    require(a['singles_total']==row['m'] and 0<=a['singles_tested']<=row['m'],'invalid attribution denominator')
    require(a['exhaustive_singles'] is (a['singles_tested']==row['m']),'invalid exhaustion flag')
    witness=a['single_break_witnessed']; exhausted=a['exhaustive_singles']
    require(a['no_single_break_proven'] is (exhausted and not witness),'invalid no-single proof')
    require(a['joint_preserves_target'] is (not a['joint_breaks']),'inconsistent joint result')
    expected='A' if witness else ('B' if a['joint_breaks'] else 'C') if exhausted else 'UNRESOLVED'
    require(cat==expected,'class inconsistent with counterfactual evidence')
    if witness:
        addr=a['single_witness']['address']
        support=sorted(raw['event']['support'])
        require(addr==support[a['singles_tested']-1][:3],'single witness not last tested sorted support address')
    require(a['nonmonotone_A_with_joint_preserved'] is (witness and not a['joint_breaks']),'nonmonotonicity flag mismatch')


def check_chance(row,seed,limits):
    c=row.get('chance')
    if not c:
        return
    r=row['r']; require(c['r']==r and int(c['assignment_space'])==2**r,'chance domain mismatch')
    method=c['method']
    if method=='exact_identity':
        require(r==0 and c['tested']==c['planned']==1 and c['hits']==0 and c['complete'] and c['proven_zero'] and c['q_exact']==0,'identity chance result invalid')
        return
    exact=r<=limits['exact_r_max']
    require(method==('exact' if exact else 'iid_uniform_mc'),'chance method drift')
    planned=2**r if exact else limits['mc_draws']
    outcomes=c['assignments']; tested=len(outcomes); hits=sum(o['recovered'] for o in outcomes)
    require(c['tested']==tested and c['hits']==hits and c['planned']==planned,'chance tally mismatch')
    require(tested<=planned and c['complete'] is (tested==planned),'chance completion mismatch')
    expected=list(range(tested)) if exact else []
    if not exact:
        rng=stable_rng(seed,row['id'],'chance-iid-mask')
        expected=[rng.getrandbits(r) for _ in range(tested)]
    require([int(o['mask']) for o in outcomes]==expected,'chance assignments not registered exact/MC prefix')
    for o in outcomes:
        if o['mask'] in c['endpoints']:
            require({k:o[k] for k in ('recovered','prediction')}==c['endpoints'][o['mask']],'endpoint disagreement')
    require(c['proven_zero'] is (exact and tested==planned and hits==0),'sampled zero called proof')
    expect_q=hits/planned if exact and tested==planned else None
    require(c['q_exact']==expect_q,'incorrect exact share')
    if not exact and tested:
        require(c['q_mc']==hits/tested,'incorrect sampled share')
        if hits==0:
            require(abs(c['zero_mc_one_sided_95_upper']-(1-.05**(1/tested)))<1e-12,'MC zero upper interval mismatch')
    require(c['endpoints']['0']['recovered'] is False,'loss parent unexpectedly correct')
    if 'overwrite' in row.get('arms',{}):
        require(c['endpoints'][str(2**r-1)]['recovered'] is row['arms']['overwrite']['immediate_correct'],'chance all-V != overwrite')


def check_arms(row, raw):
    arms=row.get('arms',{})
    target=row['target_index']
    for name,a in arms.items():
        require(a['changed_bits']==(row['r'] if name in ('overwrite','sham') else 0),'realized arm change count mismatch')
        require(len(a['panel_immediate'])==64 and all(type(x) is bool for x in a['panel_immediate']),'incomplete immediate panel')
        require(a['immediate_correct'] is a['panel_immediate'][target],'immediate target mismatch')
        if a['panel_after_one'] is not None:
            require(len(a['panel_after_one'])==64 and all(type(x) is bool for x in a['panel_after_one']),'incomplete horizon panel')
            require(a['after_one_correct'] is a['panel_after_one'][target],'horizon target mismatch')
    if 'no_intervention' in arms:
        require(arms['no_intervention']['immediate_correct'] is False,'natural loss unexpectedly correct')
        for name in ('install_only','overwrite','sham'):
            if name in arms and (name=='install_only' or row['r']==0):
                require(all(arms[name][k]==v for k,v in arms['no_intervention'].items()
                            if k not in ('damage_immediate','damage_after_one')),'identity arm differs from no-intervention')
    def rebuild(a,b):
        hurt=[i for i,(x,y) in enumerate(zip(a,b)) if x and not y]
        help_=[i for i,(x,y) in enumerate(zip(a,b)) if y and not x]
        return dict(correct_to_wrong=len(hurt),wrong_to_correct=len(help_),
                    collateral_correct_to_wrong=len([i for i in hurt if i!=target]),
                    collateral_wrong_to_correct=len([i for i in help_ if i!=target]),
                    hurt_panel_ids=hurt,help_panel_ids=help_,net_correct_change=len(help_)-len(hurt))
    for clock,field in (('immediate','panel_immediate'),('after_one','panel_after_one')):
        for name in ('sham','no_intervention'):
            if name in arms and 'overwrite' in arms:
                reference=arms[name][field]; over=arms['overwrite'][field]
                if reference is not None and over is not None:
                    require(row[f'overwrite_vs_{name}'][clock]==rebuild(reference,over),'paired damage ledger mismatch')


def stratum_summary(all_rows, ids):
    selected=[r for r in all_rows if r['id'] in ids]
    x=dict(registered=len(ids),attempted=len(selected),r_positive=sum(r.get('r',0)>0 for r in selected))
    clocks={}
    for clock,field in (('immediate','panel_immediate'),('after_one','panel_after_one')):
        available=[r for r in selected if all(n in r.get('arms',{}) and r['arms'][n][field] is not None for n in ('no_intervention','sham','overwrite'))]
        out=dict(valid_pairs=len(available),per_event_collateral_exceed_both=0,targets=dict(),damage=dict(),net=dict())
        for name in ('overwrite','sham','no_intervention'):
            out['targets'][name]=sum(r['arms'][name][field][r['target_index']] for r in available)
            out['damage'][name]=sum(sum(i!=r['target_index'] and a and not b for i,(a,b) in enumerate(zip(r['arms']['no_intervention']['panel_immediate'],r['arms'][name][field]))) for r in available)
        for r in available:
            d={name:sum(i!=r['target_index'] and a and not b for i,(a,b) in enumerate(zip(r['arms']['no_intervention']['panel_immediate'],r['arms'][name][field]))) for name in ('overwrite','sham','no_intervention')}
            out['per_event_collateral_exceed_both']+=d['overwrite']>max(d['sham'],d['no_intervention'])
        for name in ('sham','no_intervention'):
            out['net'][name]=sum(sum(r['arms']['overwrite'][field])-sum(r['arms'][name][field]) for r in available)
        out['collateral_trigger']=out['damage']['overwrite']>max(out['damage']['sham'],out['damage']['no_intervention'])
        # At the horizon report the target count and distinguish possible natural recovery.
        out['target_gain_vs_controls']={n:out['targets']['overwrite']-out['targets'][n] for n in ('sham','no_intervention')}
        out['net_trigger_absolute_count']=out['targets']['overwrite']>0 and any(v<=0 for v in out['net'].values())
        out['net_trigger_actual_target_gain']=out['target_gain_vs_controls']['no_intervention']>0 and any(v<=0 for v in out['net'].values())
        clocks[clock]=out
    x['clocks']=clocks
    x['target_survived']=sum(r.get('target_survival') is True for r in selected)
    x['complete_chance_and_arms']=sum(r.get('chance',{}).get('complete') is True and len(r.get('arms',{}))==4 for r in selected)
    return x


def verify(root):
    root=pathlib.Path(root)
    catalogue=list(rows(root/'catalogue.jsonl.gz'))
    complete=[e for e in catalogue if e['admitted'] and e['loss_step'] is not None]
    selected=complete[:256]
    selected_ids={r['id'] for r in selected}
    heavy={r['id'] for r in [x for x in selected if x['horizon_available']][:32]}
    positive={r['id'] for r in selected if r['r']>0}
    sham,raw=replay_shams(root,complete,selected,heavy)
    diagnostic_dir=root/'diagnostics'
    dispatch=read_json(diagnostic_dir/'dispatch_manifest.json')
    require(dispatch['pilot_only'] is True and dispatch['ordered_ids']==[e['id'] for e in selected],
            'dispatch selection not first 256 in registered order')
    require(set(dispatch['heavy_ids'])==heavy and set(dispatch['positive_r_supplement_ids'])==positive,
            'dispatch stratum mismatch')
    require(dispatch['source_event_sha256']==source_hash(root/'diagnostic_events.jsonl') and
            dispatch['panels_sha256']==sha256(root/'panels.json'), 'dispatch source digest mismatch')
    require(dispatch['wrapper_sha256']==sha256(diagnostic_dir/'run_shard.py'),'diagnostic dispatch wrapper changed')
    require(dispatch['source_code_sha256']==sha256(pathlib.Path(__file__).with_name('o4_diagnostics.py')),
            'diagnostic execution code changed since dispatch')
    panels=read_json(root/'panels.json')
    for key,panel in panels.items():
        task,seed=key.split(':')
        require(panel==read_json(root/f'{task}-{seed}'/'trajectory.json')['panel'],
                'diagnostic panel differs from capture')
    cfg=read_json(root/'manifest.json')
    dispatch_shards={r['index']:r for r in dispatch['shards']}
    cap=dispatch['resource_cap']
    require(cap==dict(cpu_threads=1,diagnostic_seed=831177,events_per_shard=64,exact_r_max=6,
                      max_singles_per_event=4096,max_wall_s_per_shard=1200,mc_draws=32,shards=4,workers=4),
            'diagnostic resource cap changed')
    all_rows=[]; registered=set(); timing_calls=collections.Counter(); timing_seconds=collections.Counter(); blocked=[]
    shards=[]
    for path in sorted(diagnostic_dir.glob('shard_*.manifest.json')):
        m=read_json(path); i=m['shard_id']; result_path=resolve(diagnostic_dir/f'shard_{i}.json')
        events_path=diagnostic_dir/f'events_{i}.jsonl'
        source=json_lines(events_path)
        ids=[r['id'] for r in source]
        require(m['event_ids_in_order']==ids==dispatch_shards[i]['ids'] and not (registered&set(ids)),
                'shard registration/order mismatch')
        require(m['gamma_hex']==float(.98).hex() and m['cpu_threads']==1 and m['diagnostic_seed']==cap['diagnostic_seed'],
                'gamma/threads/randomizer differs from dispatch')
        require(m['limits']==dict(max_wall_s=cap['max_wall_s_per_shard'],max_singles=cap['max_singles_per_event'],
                                  exact_r_max=cap['exact_r_max'],mc_draws=cap['mc_draws']),
                'diagnostic worker cap differs from dispatch')
        require(m['diagnostic_code_sha256']==dispatch['source_code_sha256'] and
                m['native_source_sha256']==cfg['trainer_source_sha256'],
                'diagnostic or trainer code differs from registered source')
        require(dispatch_shards[i]['sha256']==source_hash(events_path), 'dispatch shard source changed')
        for e in source:
            require(e==raw[e['id']]['event'], 'shard event differs from prepared diagnostic event')
        registered.update(ids)
        require(m['event_source_sha256']==source_hash(events_path),'shard event source changed')
        require(m['panel_source_sha256']==sha256(root/'panels.json'),'shard panel source changed')
        require(set(m['heavy_ids'])==heavy&set(ids) and set(m['positive_r_supplement_ids'])==positive&set(ids),'shard stratum membership changed')
        if not result_path.is_file():
            continue
        result=load_any(result_path)
        require(result['manifest_sha256']==sha256(path),'shard manifest mismatch')
        results=result['events']
        require([r['id'] for r in results]==ids[:len(results)],'result is not registered prefix')
        require(result['unfinished_event_ids']==ids[len(results):],'unfinished IDs mismatch')
        for r in results:
            if r.get('status')=='BLOCKED':
                blocked.append(r['id']); continue
            e=raw[r['id']]['event']
            for field in ('task','seed','target_index','fix_step','loss_step','age','m','r'):
                require(r[field]==e[field],f"{r['id']}: result {field} mismatch")
            check_attribution(r,raw[r['id']]); check_sham(r,raw[r['id']],m['diagnostic_seed'])
            check_chance(r,m['diagnostic_seed'],m['limits']); check_arms(r,raw[r['id']])
            all_rows.append(r)
            timing_calls.update(r.get('timings',{}).get('calls',{})); timing_seconds.update(r.get('timings',{}).get('seconds',{}))
        shards.append(dict(shard=i,registered=len(ids),result_rows=len(results),unfinished=len(result['unfinished_event_ids']),result_sha256=source_hash(result_path)))
    require(registered==selected_ids,'registered shard IDs differ from fixed selected 256')
    require(not blocked,'one or more diagnostic shards BLOCKED')
    n=len(selected); measured=len(all_rows)
    a=collections.Counter(r.get('attribution',{}).get('class','UNRESOLVED') for r in all_rows)
    a['UNRESOLVED']+=n-measured
    no_single=sum(r.get('attribution',{}).get('no_single_break_proven') is True for r in all_rows)
    unknown=n-a['A']-no_single
    lower,upper=no_single,no_single+unknown
    empty_trigger='FIRED' if lower>n/2 else 'NOT_FIRED' if upper<=n/2 else 'INDETERMINATE'
    zero=nonzero=sampled_zero=direct_identity=0
    for row in all_rows:
        chance=row.get('chance',{})
        if row['r']==0:
            direct_identity+=chance.get('proven_zero') is True
            continue
        if chance.get('proven_zero') is True:
            zero+=1
        elif chance.get('hits',0)>0 or any(x['recovered'] for x in chance.get('endpoints',{}).values()):
            nonzero+=1
        if chance.get('method')=='iid_uniform_mc' and chance.get('tested',0)>0 and chance.get('hits')==0:
            sampled_zero+=1
    count=len(positive); z_upper=count-nonzero
    z_trigger='FIRED' if zero>=count/4 else 'NOT_FIRED' if z_upper<count/4 else 'INDETERMINATE'
    return dict(status='PASS' if measured==n else 'PARTIAL',verified_sham_capacity=sham,
                scope='Independent structural/ledger verification, not rerun intervention inference.',
                attribution=dict(classes=dict(a),measured=measured,registered=n,empty_single_proven_lower=lower,
                                 empty_single_possible_upper=upper,empty_attribution_trigger=empty_trigger,
                                 joint_preserved=sum(r.get('attribution',{}).get('joint_preserves_target') is True for r in all_rows),
                                 joint_breaks=sum(r.get('attribution',{}).get('joint_breaks') is True for r in all_rows),
                                 nonmonotone_A_joint_preserved=sum(r.get('attribution',{}).get('nonmonotone_A_with_joint_preserved') is True for r in all_rows)),
                interference=dict(census_r0=sum(e['r']==0 for e in complete),census_complete=len(complete),
                                  diagnostic_r0=n-count,r0_direct_identity_proven=direct_identity,
                                  positive_r_diagnostic_count=count,positive_r_proven_zero=zero,
                                  positive_r_proven_nonzero=nonzero,positive_r_zero_upper=z_upper,
                                  sampled_zero=sampled_zero,positive_r_zero_trigger=z_trigger),
                heavy=stratum_summary(all_rows,heavy),positive_r_supplement=stratum_summary(all_rows,positive),
                union_deep=stratum_summary(all_rows,heavy|positive),
                timing_totals=dict(calls=dict(timing_calls),seconds=dict(timing_seconds)),shards=shards)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=pathlib.Path)
    p.add_argument('--output',type=pathlib.Path)
    args=p.parse_args()
    data=json.dumps(verify(args.root),indent=2,sort_keys=True)+'\n'
    if args.output:
        args.output.write_text(data)
    else:
        print(data,end='')

if __name__=='__main__':
    main()
