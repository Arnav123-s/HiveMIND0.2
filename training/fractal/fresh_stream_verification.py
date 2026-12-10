"""Commission runner: frozen gate, precommitted paired streams, receipt.

No fresh measurement starts unless the original-ensemble gate passes. Each
stream is committed atomically to a checkpoint. The primary and (only if
required) replication have fixed disjoint indices in the protocol receipt.
Run from repository root after a successful original gate rerun.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

from . import round10
from . import fresh_stream_indexed as indexed
from . import fresh_stream_components as components

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / 'training/reports/fractal_fresh_stream_n200_protocol.json'
PROTOCOL_COMMIT = '21a0d50989aefd1b8117e5145fd6946ab849337d'
GATE = ROOT / 'training/fractal/fresh_stream_gate.json'
BUDGET = 2560


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, obj, *, pretty=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2 if pretty else None,
                              allow_nan=False, separators=None if pretty else (',', ':'))+'\n')
    tmp.replace(path)


def verify_gate(gate):
    assert gate['stream_count'] == 100
    assert gate['gate_passed'] is True
    assert gate['perfect_count'] == 88
    assert gate['mean_scales_retained'] == 159.75
    assert len(gate['streams']) == 100
    assert gate['historical_receipt_comparison']['exact_rows'] == 100
    assert gate['source_digest_list_sha256'] == 'a1bcf160efa2441456cde9cc8f3f688cd5d0b28441b2eba38caf9c8bd9b97612'


def measure(index):
    stream = indexed.stream_for_index(index)
    row = indexed.measure_paired_stream(index)
    assert row['source_sha256'] == round10.digest(stream)
    row['fixed_components'] = components.measure_fixed(stream)
    for name, key in [('reading_1_original_boundary_matched','original_indexed'), ('reading_2_improved_boundary_matched','indexed')]:
        reading = row['fixed_components'][name]
        reading['context_on_same_as_global_indexed_full_winner'] = (reading.get('context_on') is not None and
            reading['context_on']['indexed']['sha256'] == row[key]['full']['sha256'])
    improved = row['fixed_components']['reading_2_improved_boundary_matched']
    on = improved.get('context_on')
    if on is None:
        row['standalone_sequential'] = {'status': 'unrepresentable', 'perfect': False,
                                        'overflow': None, 'invalid_records': improved['invalid_records'],
                                        'physical_bits': None, 'scales_retained': None}
    else:
        physical = on['sequential']['physical_bits']
        perfect = (on['scales_retained'] == 160 and on['exact_grids'] == 32 and physical <= BUDGET)
        assert on['scales_retained'] == 160 and on['exact_grids'] == 32
        row['standalone_sequential'] = {
            'status': 'perfect' if perfect else 'overflow', 'perfect': perfect,
            'overflow': physical > BUDGET, 'scales_retained': on['scales_retained'],
            'scales_retained_within_budget': 160 if perfect else None,
            'exact_grids': on['exact_grids'], 'record_bits': on['record_bits'],
            **on['sequential'], 'counting_slots': on['counting_slots'],
            'slot_modes': on['modes'], 'interior_counts_zero_one': on['interior_counts_zero_one'],
            'boundary_counts_zero_one': on['boundary_counts_zero_one'],
            'record_lengths': on.get('record_lengths'), 'boundary_history': on.get('boundary_history'),
            'same_records_as_global_indexed_full_winner': on['indexed']['sha256'] == row['indexed']['full']['sha256'],
        }
    row['protocol_commit'] = PROTOCOL_COMMIT
    return row


def measure_job(index, directory):
    target = Path(directory) / f'stream_{index:03d}.json'
    result = measure(index)
    assert result['stream'] == index
    write_json(target, result)
    a = result['indexed']['full']
    b = result['indexed']['budget']
    return index, a['indexed_bits'], b['scales_retained']


def verdict(perfect):
    return 'pass' if perfect >= 188 else 'replicate' if perfect >= 180 else 'fail'


def distribution(values):
    values = list(values)
    if not values:
        return {'n': 0, 'mean': None, 'minimum': None, 'maximum': None, 'median': None}
    return {'n': len(values), 'total': sum(values), 'mean': mean(values),
            'minimum': min(values), 'maximum': max(values), 'median': median(values)}


def indexed_summary(rows, key='indexed'):
    full = [row[key]['full'] for row in rows]
    budget = [row[key]['budget'] for row in rows]
    perfect = sum(x['perfect'] for x in budget)
    assert perfect == sum(x['perfect'] for x in full)
    return {'n': len(rows), 'perfect_count': perfect,
            'overflow_count_uncapped_full': sum(x['overflow'] for x in full),
            'mean_scales_retained': mean(x['scales_retained'] for x in budget),
            'retention_histogram': dict(sorted(Counter(x['scales_retained'] for x in budget).items())),
            'full_indexed_bits': distribution(x['indexed_bits'] for x in full),
            'full_physical_directory_envelope_bits': distribution(x['physical_bits'] for x in full),
            'budget_indexed_bits': distribution(x['indexed_bits'] for x in budget),
            'budget_physical_directory_envelope_bits': distribution(x['physical_bits'] for x in budget),
            'full_mode_counts': dict(sum((Counter(x['mode_counts']) for x in full), Counter())),
            'budget_mode_counts': dict(sum((Counter(x['mode_counts']) for x in budget), Counter())),
            'verdict': verdict(perfect) if key == 'indexed' else None}


def standalone_summary(rows):
    logs = [row['standalone_sequential'] for row in rows]
    valid = [x for x in logs if x['status'] != 'unrepresentable']
    perfect = sum(x['perfect'] for x in logs)
    return {'n_attempted': len(logs), 'complete_logs': len(valid),
            'perfect_count': perfect, 'overflow_count': sum(x['overflow'] for x in valid),
            'unrepresentable_count': len(logs)-len(valid),
            'mean_scales_retained_complete_logs_uncapped': mean(x['scales_retained'] for x in valid) if valid else None,
            'mean_in_budget_retained_scales': None if perfect != len(logs) else 160,
            'full_physical_sequential_bits': distribution(x['physical_bits'] for x in valid),
            'record_bits': distribution(x['record_bits'] for x in valid),
            'same_records_as_global_indexed_full_winner_count': sum(x['same_records_as_global_indexed_full_winner'] for x in valid),
            'paired_indexed_perfect_sequential_perfect': sum(r['indexed']['budget']['perfect'] and r['standalone_sequential']['perfect'] for r in rows),
            'paired_indexed_perfect_sequential_not_perfect': sum(r['indexed']['budget']['perfect'] and not r['standalone_sequential']['perfect'] for r in rows),
            'paired_indexed_not_perfect_sequential_perfect': sum(not r['indexed']['budget']['perfect'] and r['standalone_sequential']['perfect'] for r in rows),
            'paired_neither_perfect': sum(not r['indexed']['budget']['perfect'] and not r['standalone_sequential']['perfect'] for r in rows),
            'scope': 'B1 full-retention-only standalone log; no budgeted fallback; descriptive, not primary verdict'}


def component_summary(rows):
    out = {}
    for name in ('reading_1_original_boundary_matched', 'reading_2_improved_boundary_matched'):
        attempted = [r['fixed_components'][name] for r in rows]
        matched = [x for x in attempted if x['status'] == 'matched']
        denominators = dict(sum((Counter(x['denominators']) for x in attempted), Counter()))
        gains = distribution(x['matched_indexed_gain_bits'] for x in matched)
        sgains = distribution(x['matched_sequential_gain_bits'] for x in matched)
        on = sum(x['context_on']['indexed']['indexed_bits'] for x in matched)
        off = sum(x['context_off']['indexed']['indexed_bits'] for x in matched)
        on_s = sum(x['context_on']['sequential']['physical_bits'] for x in matched)
        off_s = sum(x['context_off']['sequential']['physical_bits'] for x in matched)
        assert gains.get('total', 0) == off-on and sgains.get('total', 0) == off_s-on_s
        out[name] = {'comparison_build_commit': attempted[0]['comparison_build_commit'],
                     'boundary_build_origin_commit': attempted[0]['boundary_build_origin_commit'],
                     'boundary_build': attempted[0]['boundary_build'],
                     'record_selection_scope': attempted[0]['record_selection_scope'],
                     'denominators': denominators, 'matched_streams': len(matched),
                     'unrepresentable_streams': [r['stream'] for r,x in zip(rows,attempted) if x['status'] != 'matched'],
                     'context_on_same_as_global_indexed_full_winner_count': sum(x['context_on_same_as_global_indexed_full_winner'] for x in attempted),
                     'component_assertions_passed': sum(x['boundary_component_assertions_passed'] for x in attempted),
                     'context_on_total_indexed_bits': on, 'context_off_total_indexed_bits': off,
                     'context_on_total_sequential_bits': on_s, 'context_off_total_sequential_bits': off_s,
                     'indexed_gain_bits_per_stream': gains, 'sequential_gain_bits_per_stream': sgains,
                     'indexed_gain_bits_per_matched_jagged_record': ((off-on)/denominators['jagged_records_matched'] if matched else None),
                     'indexed_gain_bits_per_visited_interior_symbol': ((off-on)/denominators['interior_symbols_visited_in_each_arm'] if matched else None),
                     'indexed_gain_fraction_of_control': ((off-on)/off if off else None),
                     'indexed_gain_fraction_of_control_interior_attribution': ((off-on)/denominators['context_off_interior_attributed_bits'] if denominators.get('context_off_interior_attributed_bits') else None),
                     'sequential_gain_fraction_of_control': ((off_s-on_s)/off_s if off_s else None),
                     'ideal_interior_gain_bits_per_stream': distribution(x['matched_ideal_interior_gain_bits'] for x in matched),
                     'shuffle_null': 'not measured'}
    return out

def paired_indexed_summary(rows):
    old = [row['original_indexed'] for row in rows]
    new = [row['indexed'] for row in rows]
    return {'original_build': indexed.ORIGINAL_BUILD, 'improved_build': indexed.IMPROVED_BUILD,
            'paired_n': len(rows),
            'old_full_indexed_minus_new_full_indexed_bits': distribution(a['full']['indexed_bits']-b['full']['indexed_bits'] for a,b in zip(old,new)),
            'new_budget_scales_minus_old_budget_scales': distribution(b['budget']['scales_retained']-a['budget']['scales_retained'] for a,b in zip(old,new)),
            'both_perfect': sum(a['budget']['perfect'] and b['budget']['perfect'] for a,b in zip(old,new)),
            'only_improved_perfect': sum(not a['budget']['perfect'] and b['budget']['perfect'] for a,b in zip(old,new)),
            'only_original_perfect': sum(a['budget']['perfect'] and not b['budget']['perfect'] for a,b in zip(old,new)),
            'neither_perfect': sum(not a['budget']['perfect'] and not b['budget']['perfect'] for a,b in zip(old,new))}


def run_batch(start, workers, directory):
    directory.mkdir(parents=True, exist_ok=True)
    indices = list(range(start, start+200))
    pending = []
    for index in indices:
        target = directory / f'stream_{index:03d}.json'
        if target.exists():
            row = read_json(target)
            assert row['stream'] == index and row['protocol_commit'] == PROTOCOL_COMMIT
            assert row['source_sha256'] == round10.digest(indexed.stream_for_index(index))
        else:
            pending.append(index)
    print(f'Batch {start}..{start+199}: {len(pending)} pending, {200-len(pending)} checkpointed', flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            fs = [pool.submit(measure_job, i, directory) for i in pending]
            for f in as_completed(fs):
                i, full_bits, score = f.result()
                print(f'{i}: {full_bits} full indexed bits, {score}/160 at budget', flush=True)
    rows = [read_json(directory / f'stream_{i:03d}.json') for i in indices]
    assert len(set(r['source_sha256'] for r in rows)) == 200
    assert [r['stream'] for r in rows] == indices
    return {'indices_inclusive': [indices[0], indices[-1]], 'n': len(rows),
            'source_digest_list_sha256': round10.digest([r['source_sha256'] for r in rows]),
            'indexed_summary': indexed_summary(rows), 'original_indexed_summary': indexed_summary(rows,'original_indexed'),
            'paired_indexed_summary': paired_indexed_summary(rows), 'standalone_summary': standalone_summary(rows),
            'component_summary': component_summary(rows), 'streams': rows}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gate', type=Path, default=GATE)
    p.add_argument('--checkpoint-dir', type=Path, required=True)
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args(argv)
    assert args.workers > 0
    gate = read_json(args.gate)
    verify_gate(gate)
    protocol = read_json(PROTOCOL)
    assert protocol['seed_schedule']['primary_indices_inclusive'] == [100,299]
    assert protocol['seed_schedule']['replication_indices_inclusive'] == [300,499]
    print('Frozen original 100-stream gate PASSED; fresh capture authorized.', flush=True)
    negative = components.negative_fixture()
    primary = run_batch(100, args.workers, args.checkpoint_dir)
    assert not ({r['source_sha256'] for r in primary['streams']} &
                {r['source_sha256'] for r in gate['streams']})
    receipt = {'schema_version': 1, 'protocol': protocol, 'protocol_commit': PROTOCOL_COMMIT,
               'gate_receipt_sha256': sha256(args.gate.read_bytes()).hexdigest(),
               'gate': gate,
               'negative_fixture': negative, 'primary': primary,
               'replication': None, 'replication_required': primary['indexed_summary']['verdict'] == 'replicate',
               'shuffle_null': 'not run; no null-adjusted excess',
               'measurement_sources_sha256': {f: sha256((Path(__file__).parent / f).read_bytes()).hexdigest()
                   for f in ('fresh_stream_indexed.py', 'fresh_stream_components.py', 'fresh_stream_verification.py',
                             'round11_fresh_fast.py','round11_fresh_fast.cpp','round11_fresh_gate.py')}}
    write_json(args.receipt, receipt)
    if receipt['replication_required']:
        print('Primary in replication band; running the one registered 200-stream replication.', flush=True)
        receipt['replication'] = run_batch(300, args.workers, args.checkpoint_dir)
        assert not ({r['source_sha256'] for r in receipt['replication']['streams']} &
                    {r['source_sha256'] for r in gate['streams']+primary['streams']})
        write_json(args.receipt, receipt)
    print(json.dumps({'primary': primary['indexed_summary'],
                      'replication': receipt['replication']['indexed_summary'] if receipt['replication'] else None}, indent=2), flush=True)


if __name__ == '__main__':
    main()
