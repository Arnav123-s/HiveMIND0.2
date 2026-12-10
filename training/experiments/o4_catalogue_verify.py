"""Independent O4 census replay verifier (stdlib only; no trainer imports).

Given the published manifest, panel outputs and lossless committed-bit deltas,
reconstruct every candidate, admission, first-loss time, and reverted count.
No diagnostics, current/future outcomes or checkpoint inference enter the
birth or same-relative-step admission decisions. This is a structural replay
of committed evidence, not an independent rerun of the trainer's inference.
"""
import argparse
import base64
import collections
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import re
import struct

CERTIFIED = '3b1df6c7f1ecba47771de0b1d8e84e6b272ccf9d'
NAMES = [f'blocks.{i}.{name}' for i in range(3)
         for name in ('qkv', 'proj', 'fc1', 'fc2')]
SHAPES = [[192, 64], [64, 64], [256, 64], [64, 256]] * 3
N_BITS = sum(math.prod(s) for s in SHAPES)
HASH_RE = re.compile(r'^[0-9a-f]{64}$')


def require(ok, error):
    if not ok:
        raise ValueError(error)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def rows(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            try:
                yield json.loads(line)
            except Exception as e:
                raise ValueError(f'{path}:{n}: malformed row') from e


def read_bytes(encoded, *, where):
    require(isinstance(encoded, str), f'{where}: expected base64 string')
    try:
        return base64.b64decode(encoded, validate=True)
    except ValueError as e:
        raise ValueError(f'{where}: bad base64') from e


def bit(bits, idx):
    return (bits[idx >> 3] >> (idx & 7)) & 1


def histogram(sequence):
    return {str(k): v for k, v in sorted(collections.Counter(sequence).items())}


def summarize(events):
    primary = [e for e in events if e['primary_target']]
    admitted = [e for e in primary if e['admitted']]
    losses = [e for e in events if e['loss_step'] is not None]
    complete = [e for e in admitted if e['loss_step'] is not None]
    return dict(
        all_fix_births=len(events),
        all_first_losses=len(losses),
        all_never_lost_censored=len(events) - len(losses),
        primary_fix_candidates=len(primary),
        admitted_fix_candidates=len(admitted),
        denied_by_relative_step_cap=len(primary)-len(admitted),
        admitted_complete_losses=len(complete),
        admitted_censored=len(admitted)-len(complete),
        admitted_complete_r_ge_1=sum(e['r'] >= 1 for e in complete),
        admitted_complete_r_zero=sum(e['r'] == 0 for e in complete),
        all_birth_empty_delta=sum(e['m'] == 0 for e in events),
        admitted_complete_empty_delta=sum(e['m'] == 0 for e in complete),
        admitted_complete_horizon_available=sum(e['horizon_available'] for e in complete),
        all_loss_r_histogram=histogram(e['r'] for e in losses),
        all_loss_age_histogram=histogram(e['age'] for e in losses),
        admitted_loss_r_histogram=histogram(e['r'] for e in complete),
        admitted_loss_age_histogram=histogram(e['age'] for e in complete),
    )


def parse_trajectory_spec(spec):
    if isinstance(spec, dict):
        return spec['task'], spec['seed']
    if isinstance(spec, list) and len(spec) == 2:
        return spec[0], spec[1]
    if isinstance(spec, str):
        task, seed = spec.rsplit('-', 1)
        return task, int(seed)
    raise ValueError(f'Unrecognized registered trajectory: {spec!r}')


def registered_panel(task, n, seed):
    """Independently reproduce the fixed add/sub held-set generator."""
    rng = random.Random(seed)
    def number(digits):
        lo = 0 if digits == 1 else 10 ** (digits - 1)
        return rng.randint(lo, 10 ** digits - 1)
    result = []
    seen = set()
    while len(result) < n:
        a = number(rng.randint(1, 3))
        if task == 'add':
            b = number(rng.randint(1, 3))
            pair = f'{a}+{b}', str(a+b)
        elif task == 'sub':
            b = rng.randint(0, a)
            pair = f'{a}-{b}', str(a-b)
        else:
            raise ValueError(f'No independent panel construction for {task!r}')
        if pair not in seen:
            seen.add(pair)
            result.append(list(pair))
    return result


def replay_trajectory(root, task, seed, admissions, endpoint=None, panel_n=None,
                      panel_seed=None, released=False):
    name = f'{task}-{seed}'
    folder = root / name
    meta = read_json(folder / 'trajectory.json')
    panel = meta['panel']
    require(isinstance(panel, list) and bool(panel), f'{name}: empty panel')
    require(all(isinstance(p, list) and len(p) == 2 and
                all(isinstance(s, str) for s in p) for p in panel),
            f'{name}: malformed panel')
    require(len(set(tuple(p) for p in panel)) == len(panel),
            f'{name}: duplicate panel target')
    if panel_n is not None:
        require(panel == registered_panel(task, panel_n, panel_seed),
                f'{name}: panel differs from registered generator and seed')
    require(meta['names'] == NAMES, f'{name}: unexpected native layer order')
    require(meta['shapes'] == SHAPES, f'{name}: unexpected native layer shapes')
    require(meta['task'] == task and meta['seed'] == seed,
            f'{name}: mismatched trajectory identity')
    require(meta['gamma'] == 0.98 and meta['native_endpoint_equal'] is True,
            f'{name}: endpoint/gamma identity not asserted')
    source_hashes = {}
    log = folder/'steps.jsonl.gz'
    source_hashes[str(log.relative_to(root))] = sha256(log)
    require(source_hashes[str(log.relative_to(root))] == meta['steps_sha256'],
            f'{name}: raw steps checksum differs from capture receipt')
    checkpoint_paths = sorted((folder/'checkpoints').glob('*.pt'))
    expected_cp_names = set(meta['checkpoints'])
    require(all(isinstance(h, str) and HASH_RE.fullmatch(h) is not None
                for h in meta['checkpoints'].values()) and
            HASH_RE.fullmatch(meta['native_endpoint_sha256']) is not None,
            f'{name}: missing checkpoint digest metadata')
    if endpoint is not None:
        cr = {f'{s:04d}.pt' for s in range(0, endpoint+1, 64)} | {f'{endpoint:04d}.pt'}
        require(expected_cp_names == cr, f'{name}: sparse checkpoint schedule mismatch')
    actual_cp_names = {p.name for p in checkpoint_paths}
    if released:
        require(actual_cp_names <= expected_cp_names, f'{name}: unexpected checkpoint file')
    else:
        require(expected_cp_names == actual_cp_names, f'{name}: checkpoint catalogue mismatch')
    for p in checkpoint_paths:
        digest = sha256(p)
        require(meta['checkpoints'][p.name] == digest, f'{name}: checkpoint changed: {p.name}')
        source_hashes[str(p.relative_to(root))] = digest
    native_path = folder/'native_endpoint.pt'
    if not released or native_path.is_file():
        digest = sha256(native_path)
        require(meta['native_endpoint_sha256'] == digest, f'{name}: native endpoint changed')
        source_hashes[str(native_path.relative_to(root))] = digest
    checkpoint_files_verified = len(checkpoint_paths) + native_path.is_file()
    checkpoint_files_expected = len(expected_cp_names) + 1
    source_hashes[str((folder/'trajectory.json').relative_to(root))] = sha256(folder/'trajectory.json')

    events = []
    # Track one open *fix event*, not just the current correctness of each
    # target. An initially-right target has no observed birth and is not a fix.
    open_fix = {}
    observed_initial_right = None
    prior = None
    packed = None
    last = None
    evaluations = 0
    changed_total = 0
    for step, row in enumerate(rows(folder / 'steps.jsonl.gz')):
        where = f'{name}:{step}'
        require(type(row['step']) is int and row['step'] == step,
                f'{where}: noncontinuous or misordered step')
        for digest_key in ('state_digest', 'python_rng_digest'):
            require(isinstance(row.get(digest_key), str) and
                    HASH_RE.fullmatch(row[digest_key]) is not None,
                    f'{where}: missing/invalid {digest_key}')
        if step > 0:
            require(isinstance(row.get('batch_digest'), str) and
                    HASH_RE.fullmatch(row['batch_digest']) is not None,
                    f'{where}: missing/invalid batch_digest')
        prediction = row['prediction_hex']
        correct = row['correct']
        require(isinstance(prediction, list) and len(prediction) == len(panel) and
                isinstance(correct, list) and len(correct) == len(panel) and
                all(type(v) is bool for v in correct), f'{where}: malformed panel outputs')
        try:
            decoded = [bytes.fromhex(p).decode('ascii', 'replace') for p in prediction]
        except (TypeError, ValueError) as e:
            raise ValueError(f'{where}: malformed prediction bytes') from e
        independent = [p == answer for p, (_, answer) in zip(decoded, panel)]
        require(correct == independent, f'{where}: prediction/correctness mismatch')
        evaluations += len(panel)
        if step == 0:
            packed = bytearray(read_bytes(row['initial_bits_b64'], where=where))
            require(len(packed) == N_BITS // 8, f'{where}: initial bit length mismatch')
            require(row.get('primary_target') is None, f'{where}: candidate at step zero')
            observed_initial_right = sum(correct)
        else:
            b = read_bytes(row['changes_b64'], where=where)
            require(len(b) % 4 == 0, f'{where}: partial uint32 delta')
            coords = tuple(idx for idx, in struct.iter_unpack('<I', b))
            require(not coords or (coords[-1] < N_BITS and
                    all(a < b for a, b in zip(coords, coords[1:]))),
                    f'{where}: unordered, duplicate or out-of-bounds delta')
            for coord in coords:
                packed[coord >> 3] ^= 1 << (coord & 7)
            changed_total += len(coords)
            # Determine all births and the primary using ONLY t-1,t outputs.
            # Admission uses prior REGISTERED trajectories' birth-time claims,
            # not their later loss or reversal outcome.
            born = [idx for idx, (p, c) in enumerate(zip(prior, correct)) if not p and c]
            expected_primary = born[0] if born else None
            primary_field = row.get('primary_target')
            require((primary_field is None or type(primary_field) is int)
                    and primary_field == expected_primary,
                    f'{where}: prospective primary target mismatch')
            permit = bool(born) and admissions[step] < 4
            if permit:
                admissions[step] += 1
            # Resolve old fixes at first subsequent wrong endpoint, before
            # creating this step's new fix events. Never scan for later loss.
            for idx, (p, c) in enumerate(zip(prior, correct)):
                if p and not c and idx in open_fix:
                    event, support, post = open_fix.pop(idx)
                    event['loss_step'] = step
                    event['r'] = sum(bit(packed, j) != v for j, v in zip(support, post))
                    event['age'] = step-event['fix_step']
                    event['horizon_available'] = step < endpoint if endpoint is not None else None
            post = bytes(bit(packed, j) for j in coords) if born else b''
            for idx in born:
                require(idx not in open_fix, f'{where}: overlapping fix episodes')
                primary = idx == expected_primary
                e = dict(id=f'{name}:{step}:{idx}', task=task, seed=seed,
                         target_index=idx, fix_step=step, loss_step=None,
                         primary_target=primary, admitted=bool(primary and permit),
                         r=None, age=None, m=len(coords), horizon_available=False)
                events.append(e)
                open_fix[idx] = (e, coords, post)
        prior, last = correct, step
    require(last is not None and last >= 1, f'{name}: no complete transitions')
    if endpoint is not None:
        require(last == endpoint, f'{name}: ended at {last}, expected registered {endpoint}')
    require(meta['observed_flips'] == changed_total == meta['native_result']['total_flip_count'],
            f'{name}: committed switch flips do not match native tally')
    require(meta['counts']['all_births'] == len(events) and
            meta['counts']['primary_births'] == sum(e['primary_target'] for e in events),
            f'{name}: capture birth counts mismatch independent replay')
    return events, dict(
        source_hashes=source_hashes, name=name,
        checkpoint_files_verified=checkpoint_files_verified,
        checkpoint_files_expected=checkpoint_files_expected, panel_size=len(panel), observed_steps=last,
        evaluations=evaluations, transition_opportunities=last*len(panel),
        step_zero_right=observed_initial_right, changed_switches=changed_total,
        **summarize(events),
    )


def verify(root, released=False):
    root = Path(root)
    manifest = read_json(root / 'manifest.json')
    require(sha256(root/'manifest.json') == (root/'manifest.sha256').read_text().split()[0],
            'manifest hash does not match separately recorded freeze hash')
    require(manifest['source_commit'] == CERTIFIED, 'wrong certified source revision')
    require(manifest['gamma_repr'] == float(0.98).hex(), 'gamma hex mismatch')
    require(manifest['device'] == 'cpu' and manifest['threads'] == 1,
            'uncertified execution configuration')
    required_pins = dict(endpoint=1100, schedule_steps=2000, panel_n=64,
                         panel_seed=884211, minimum_admitted_births=1000,
                         minimum_complete_losses=256, cap_per_step=4, max_batches=4)
    for key, value in required_pins.items():
        require(type(manifest.get(key)) is type(value) and manifest[key] == value,
                f'manifest changed pre-registered pin {key} (expected {value})')
    require(manifest['config']['gamma'] == 0.98 and
            manifest['config']['steps'] == 2000 and
            manifest['config']['dim'] == 64 and manifest['config']['bs'] == 256 and
            manifest['config']['tau'] == 64 and
            manifest['config']['trainer'] == 'bin-muonbivote' and
            manifest['config']['flip_schedule'] == 'sync' and
            manifest['config']['kawasaki'] is False and
            manifest['config']['held_seed'] == 777000 and
            manifest['config']['held_n'] == 4096,
            'registered config differs from certified CPU experiment')
    batches = manifest['batches']
    require(len(batches) == 4 and all(len(batch) == 4 for batch in batches),
            'registered batches differ from fixed 4x4 cap')
    # Expected topology: full batches only, no selective sub-batches. Any
    # later registered trajectories must form an unstarted suffix.
    parsed_batches = [[parse_trajectory_spec(s) for s in batch] for batch in batches]
    require(all(collections.Counter(task for task, seed in batch) == {'add': 2, 'sub': 2}
                for batch in parsed_batches), 'each batch must contain two add and two sub')
    flat = [x for batch in parsed_batches for x in batch]
    require(flat == [(t, 810000+i) for i, t in enumerate(('add', 'sub')*8)],
            'registered trajectory order/seed differs from frozen seed series')
    require(len(flat) == len(set(flat)), 'duplicate trajectory in manifest')
    seen_dirs = {p.name for p in root.iterdir() if p.is_dir() and
                 (p / 'trajectory.json').is_file()}
    require(seen_dirs <= {f'{t}-{s}' for t, s in flat}, 'unregistered trajectory output')
    expected, per_trajectory, batch_funnel = {}, [], []
    admissions = collections.Counter()
    all_events = []
    endpoint = manifest['endpoint']
    saw_unstarted, reached_stop = False, False
    for batch_number, batch in enumerate(parsed_batches, 1):
        present = [f'{t}-{s}' in seen_dirs for t, s in batch]
        require(all(present) or not any(present), f'batch {batch_number}: incomplete batch')
        if not any(present):
            saw_unstarted = True
            continue
        require(not saw_unstarted, 'later batch started before earlier batch completed')
        require(not reached_stop, 'later batch started after pre-registered stop rule satisfied')
        for task, seed in batch:
            events, receipt = replay_trajectory(root, task, seed, admissions, endpoint,
                                                manifest['panel_n'], manifest['panel_seed'], released)
            all_events.extend(events)
            per_trajectory.append(receipt)
            for e in events:
                require(e['id'] not in expected, f'duplicate expected event {e["id"]}')
                expected[e['id']] = e
        f = summarize(all_events)
        batch_funnel.append(dict(batch=batch_number, **f))
        reached_stop = f['admitted_fix_candidates'] >= 1000 and f['admitted_complete_losses'] >= 256
    require(bool(per_trajectory), 'no complete trajectory batches')
    # A complete run either satisfies both gates or exhausts registered cap.
    # If not, partial/in-progress material can still be verified separately,
    # but cannot be represented as a finalized census receipt.
    require(reached_stop or not saw_unstarted,
            'census ended before the registered stop rule was met or cap exhausted')
    actual_ids = set()
    for row in rows(root / 'catalogue.jsonl.gz'):
        ident = row.get('id')
        require(ident in expected and ident not in actual_ids,
                f'unexpected/duplicate catalogue event {ident}')
        e = expected[ident]
        for key, value in e.items():
            field = row.get(key)
            require(key in row and type(field) is type(value) and field == value,
                    f'catalogue event {ident}: {key} expected {value!r}, got {field!r}')
        actual_ids.add(ident)
    missing = set(expected)-actual_ids
    require(not missing, f'missing {len(missing)} catalogue births; e.g. {sorted(missing)[:4]}')
    require(max(admissions.values(), default=0) <= 4, 'relative step cap violated')
    # Recompute the filed funnel independently, including groups whose events
    # were not selected for restoration. No gate may silently drop censored or
    # non-primary cases from the coverage/price catalogue.
    filed = read_json(root/'funnel.json')
    def group_stats(group):
        lost = [e for e in group if e['loss_step'] is not None]
        return dict(births=len(group), lost=len(lost),
                    never_lost_censored=len(group)-len(lost),
                    r0=sum(e['r'] == 0 for e in lost),
                    r_positive=sum(e['r'] > 0 for e in lost),
                    r_distribution=histogram(e['r'] for e in lost),
                    age_distribution=histogram(e['age'] for e in lost),
                    empty_delta=sum(e['m'] == 0 for e in group),
                    horizon_available=sum(e['horizon_available'] for e in lost),
                    distinct_targets=len({(e['task'], e['seed'], e['target_index'])
                                          for e in group}))
    rebuilt_groups = {k: group_stats(group) for k, group in (
        ('all', all_events),
        ('primary_pre_cap', [e for e in all_events if e['primary_target']]),
        ('admitted', [e for e in all_events if e['admitted']]))}
    require(filed['groups'] == rebuilt_groups, 'filed funnel group counts/distributions mismatch')
    require(filed['completed_batches'] == len(batch_funnel) and
            filed['trajectories'] == len(per_trajectory) and
            filed['commits'] == sum(t['observed_steps'] for t in per_trajectory) and
            filed['panel_transitions'] == sum(t['transition_opportunities'] for t in per_trajectory) and
            filed['max_admitted_per_relative_step'] == max(admissions.values(), default=0) and
            filed['enough_screened'] is (rebuilt_groups['admitted']['births'] >= 1000) and
            filed['enough_losses'] is (rebuilt_groups['admitted']['lost'] >= 256),
            'filed funnel totals or readiness flags mismatch')
    source_files = [root/'manifest.json', root/'manifest.sha256', root/'catalogue.jsonl.gz',
                    root/'funnel.json']
    source_hashes = {str(p.relative_to(root)): sha256(p) for p in source_files}
    for row in per_trajectory:
        source_hashes.update(row.pop('source_hashes'))
    return dict(
        status='PASS',
        verification_scope=('Independent structural replay of committed bit deltas and panel '
                            'predictions; full checkpoint state digests and exact native '
                            'inference rerun must be independently checked separately.'),
        source_sha256=source_hashes,
        released_mode=released,
        checkpoint_blobs_verified=sum(t['checkpoint_files_verified'] for t in per_trajectory),
        checkpoint_blobs_expected=sum(t['checkpoint_files_expected'] for t in per_trajectory),
        completed_trajectories=len(per_trajectory), completed_batches=len(batch_funnel),
        max_admitted_at_relative_fix_step=max(admissions.values(), default=0),
        total_panel_evaluations=sum(t['evaluations'] for t in per_trajectory),
        total_transition_opportunities=sum(t['transition_opportunities'] for t in per_trajectory),
        total_observed_updates=sum(t['observed_steps'] for t in per_trajectory),
        total_committed_switch_flips=sum(t['changed_switches'] for t in per_trajectory),
        stop_rule_satisfied=reached_stop,
        **summarize(all_events),
        per_trajectory=per_trajectory, cumulative_batch_funnel=batch_funnel,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--released', action='store_true',
                   help='Validate released logs and checkpoint digest metadata, but allow omitted heavy checkpoint blobs.')
    args = p.parse_args()
    result = verify(args.root, args.released)
    data = json.dumps(result, sort_keys=True, indent=2) + '\n'
    if args.output:
        args.output.write_text(data, encoding='utf-8')
    else:
        print(data, end='')


if __name__ == '__main__':
    main()
