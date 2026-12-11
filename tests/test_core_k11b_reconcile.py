"""Exercise the CPU writer and the same file-based reducer as RECONCILE."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from training.experiments.k11b import data, gates, preflight, run
if __package__:
    from .test_core_k11b_preflight import planted
else:
    from test_core_k11b_preflight import planted


def fixture(root, binary):
    registry = run.preset()['shape_registry']
    dim = registry[0]['dim']
    env = dict(device='Tesla T4', deterministic=True, tf32=False, binary=binary)
    profile = dict(dim=dim, status='FEASIBLE', projected_battery_s=1, environment=env)
    data.write_json(root/'selection.json', dict(
        status='SELECTED', code_fingerprint=binary, manifest_sha256=data.MANIFEST_SHA,
        spec_sha256=data.SPEC_SHA, dim=dim, shape_registry=registry, profiles=[profile],
        selected_parameter_count=registry[0]['parameters'], T4_environment=env))
    data.write_json(root/'battery.json', {'status':'COMPLETE'})
    data.write_json(root/'preflight/D-separation.json', {'status':'PASS', 'D_sigma':0.1})
    plans = {}
    for seed in gates.SEEDS:
        p = planted()
        plan = plans[seed] = dict(
            seed=seed, ordinary_tape_hash=str(seed), ordinary_payload_hash='payload',
            bank_hashes={a:f'{seed}-{a}' for a in gates.ARMS},
            draw_tape=p['draws']['R'], draw_tape_hashes={a:'' if a=='N' else str(seed) for a in gates.ARMS})
        dest = root/'seeds'/str(seed)
        data.write_json(dest/'reference-plan.json', plan)
        for arm in gates.ARMS:
            validity = dict(full_A_hash=str(seed), zero_churn=True, restore_and_next_update_exact=True,
                            read_only_probes=True, ordinary_tape_hash=str(seed), ordinary_payload_hash='payload')
            for row in p['rows'][arm]:
                row['metrics'] = {k:dict(correct=row[k], bpb=1, gross_loss=0, gross_gain=0,
                                         net_loss=0, frozen_cohort=0) for k in 'ABD'}
            data.write_json(dest/arm/'arm.json', dict(
                boundary=dict(counts=p['boundary'], hash=str(seed)), validity=validity,
                bank=dict(hash=plan['bank_hashes'][arm], payload_bytes=0, allocated_bytes_with_staging_bound=0),
                environment=env, dim=dim, endpoints=p['rows'][arm], draws=p['draws'][arm],
                extras=p['extras'].get(arm, []), schedule_clock=800, A_updates=400,
                B_updates=p['updates'][arm], total_updates=400+p['updates'][arm], half_life={},
                T4_peaks={'gpu_reserved_bytes':1}, T4_times_ns={'charged_B_provisional':1}))
    return plans


def mock_child(args, log, *, device, ram_stop):
    """Use a 10,000 ns N baseline and exactly 11,000 ns including each bank."""
    assert device == 'cpu' and ram_stop and args[0] == 'cpu-child'
    opts = dict(zip(args[1::2],args[2::2]))
    seed, arm, dest = opts['--seed'], opts['--arm'], opts['--out']
    block = int(dest.parent.name.split('-')[1])
    pid = 10*block + gates.CPU_FULL_ORDERS[block-1].index(arm)
    start = pid*20000
    events = [] if arm=='N' else ['allocate'] + ['insert']*400 + ['freeze']
    intervals = [dict(kind=k, start_ns=start+i, end_ns=start+i+1, occurrences=64 if k=='insert' else 0)
                 for i,k in enumerate(events)]
    b_ns = 10000 if arm=='N' else 11000-len(events)
    sw = dict(python='3.12', torch='2.5.1+cpu', device='CPU', cpu_threads=4, interop_threads=1,
              binary=data.load_json(opts['--environment'])['binary'], deterministic=True, tf32=False)
    data.write_json(dest/'cpu-arm.json', dict(
        arm=arm, seed=seed, dim=opts['--dim'], pid=pid, execution_environment=sw, job_id='j',
        boot_id='b', runner_id='r', boundary_hash=str(seed), warmup_reset=True, research_probes=False,
        ordinary_tape_hash=str(seed), bank_hash=f'{seed}-{arm}', draw_tape_hash='' if arm=='N' else str(seed),
        a_updates=400, b_updates=400 if arm=='N' else 425, started_ns=start, a_end_ns=start+500,
        b_started_ns=start+600, b_ended_ns=start+600+b_ns, ended_ns=start+600+b_ns,
        bank_occurrences=0 if arm=='N' else 25600, bank_events=len(events), bank_intervals=intervals,
        bank_ns=len(events), b_ns=b_ns, peak_host_bytes=1))
    return dict(exit_code=0, descendants_seen=0, peak_tree_sampled_bytes=seed*100+pid,
                peak_root_hwm_sampled_bytes=2)


class Reconcile(unittest.TestCase):
    def test_13_full_cpu_receipt(self):
        binary = preflight.fingerprint()[0]
        runner = dict(runner_environment='github-hosted', os='Linux', vcpu=4, ram_bytes=16_000_000_000,
                      image='ubuntu-24.04', image_version='1', cpu_model='mock', binary=binary,
                      thread_settings='4', job_id='j', boot_id='b', runner_id='r')
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            plans = fixture(root, binary)
            self.assertEqual(run.reduce_run(root,None)['overall']['promotion'], gates.UNKNOWN)
            args = SimpleNamespace(out=root/'cpu', selection=root/'selection.json', archive=root, package_xml=root)
            with (patch.object(run,'target_cpu',return_value=runner), patch.object(preflight,'run'),
                  patch.object(data,'Fixture'), patch.object(data,'reference_plan',lambda fx,s:plans[s]),
                  patch.object(run,'child',side_effect=mock_child) as child):
                run.cpu(args)
                self.assertEqual(child.call_count, 72)

            path = args.out/'cpu-blocks.json'
            receipt = data.load_json(path)
            result = run.reduce_run(root,path)
            self.assertEqual(result['overall']['promotion'], 'PASS')
            for seed in (101,202,303):
                decision = result['seed_decisions'][seed]
                self.assertEqual(decision['qualification']['A_floors'], 'PASS')
                self.assertEqual(decision['qualification']['P_detection'], 'PASS')
                for key in ('R_minus_N','R_minus_C','promotion'):
                    self.assertEqual(decision[key], 'PASS')
                for key in ('G1','G2'):
                    self.assertEqual(set(decision[key]['R'].values()), {'PASS'})
                for arm in 'NRCP':
                    cost = receipt['seeds'][str(seed)]['cost'][arm]
                    self.assertEqual(cost, decision['resources'][arm])
                    self.assertEqual(cost['peak_host_bytes'], seed*100+60+gates.CPU_FULL_ORDERS[-1].index(arm))
                    for key in ('memory','wall'):
                        self.assertEqual(decision['cost'][arm][key], 'PASS')
                    if arm!='N':
                        self.assertEqual(cost['block_passes'], 6)

            # A stale PASS summary cannot override missing P or a measured miss.
            entry = receipt['seeds']['303']
            last = entry['blocks'][-1]['lifecycles']
            positive = last.pop(next(i for i,x in enumerate(last) if x['arm']=='P'))
            data.write_json(path, receipt)
            self.assertEqual(run.reduce_run(root,path)['overall']['promotion'], gates.UNKNOWN)
            last.insert(gates.CPU_FULL_ORDERS[-1].index('P'), positive)
            positive['peak_host_bytes'] = gates.RAM_LIMIT
            data.write_json(path, receipt)
            measured = run.reduce_run(root,path)['seed_decisions']
            self.assertEqual(measured[303]['cost']['P']['memory'], 'FAIL')
            self.assertEqual(measured[202]['cost']['P']['memory'], 'PASS')
            positive['peak_host_bytes'] = 1
            for block in entry['blocks']:
                r = next(x for x in block['lifecycles'] if x['arm']=='R')
                for key in ('b_ns','b_ended_ns','ended_ns'):
                    r[key] += 1
            data.write_json(path, receipt)
            killed = run.reduce_run(root,path)
            self.assertEqual(killed['overall']['promotion'], 'KILL')
            self.assertEqual(killed['overall']['kill_labels'][303]['R'], ['KILL: cost (wall)'])


if __name__ == '__main__':
    unittest.main()
