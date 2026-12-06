"""Measure first loss of frozen add5 oracle completions under CONTROL training.

Run from the repository root: python -m training.bitnative_discriminator
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from training.bitnative_stage1 import Network
from training.bitnative_stage1_harness import arithmetic_task, bit_predictions, run_arm

REPORTS = Path(__file__).resolve().parent / 'reports'
FROZEN = REPORTS / 'bitnative_ebcn_recall.json'
SEEDS = (202, 101)
EXPECTED = {202: 24, 101: 21}
FREEZE_EPOCHS = 500
EPOCHS = 200
SAMPLE_SIZE = 1024
TRACK_LIMIT = 64
RESTORE_LIMIT = 32
REVERTED = 'REVERTED'
HOLDS_BROKEN = 'HOLDS-BROKEN'


def digest(weights):
    return sha256(json.dumps(weights).encode()).hexdigest()


def correctness(net, task):
    return [p == target for p, (_, target) in zip(
        bit_predictions(net, task, range(len(task.examples))), task.examples)]


def correct(net, task, index):
    x, y = task.examples[index]
    return net.predict(net.forward(x, False)) == y


def classify_loss(bit_value, corrected_value):
    return REVERTED if bit_value != corrected_value else HOLDS_BROKEN


def verify_freeze(net, task, seed, saved):
    exact = sum(correctness(net, task))
    control = (net.bus_bits, net.k, net.vote_threshold, net.degree_locked,
               net.nom_band, net.nom_accumulate, net.ebcn)
    if (control != (2, 3, 2, False, None, False, False) or exact != EXPECTED[seed] or exact != saved['exact'] or
            net.weights != saved['weights'] or digest(net.weights) != saved['weight_sha256'] or
            net.trackers != saved['trackers'] or net.unsolved != saved['unsolved'] or
            net.steps != saved['steps'] or net.steps != FREEZE_EPOCHS * len(task.examples)):
        raise AssertionError(f'frozen control mismatch for seed {seed}: exact={exact}')
    return exact


def completion_candidates(net, task, index):
    """Same positive-utility, main-exact oracle subset as frozen EBCN recall."""
    x, y = task.examples[index]
    state = net.forward(x)
    if net.predict(state) == y:
        return {}
    return {(j, i): delta for j, i, delta in
            net.single_toggle_deltas(state, y, net.priorities)
            if j < net.arch.main_count and delta > 0 and
            net.predict(net.partial(state, ((j, i),))) == y}


def select_completions(net, task, seed, sample_size=SAMPLE_SIZE, track_limit=TRACK_LIMIT):
    """Sample compatible completion rows from a seeded order of frozen wrong rows.

    Rank unused edits by the number of currently wrong sampled rows they
    complete, preserving all already tracked rows. Ties use the first sampled
    row then cell/slot order. Shared completions are committed only once.
    No row lost during setup enters the training denominator.
    """
    wrong = [i for i, hit in enumerate(correctness(net, task)) if not hit]
    sample = Random(seed + 1).sample(wrong, min(sample_size, len(wrong)))
    candidates = {i: completion_candidates(net, task, i) for i in sample}
    by_edit = {}
    for i in sample:
        for edit in sorted(candidates[i]):
            by_edit.setdefault(edit, []).append(i)
    tracked = []
    commits = []
    while by_edit and len(tracked) < track_limit:
        remaining = track_limit - len(tracked)
        # Dictionary insertion order is the seeded tie breaker.
        best_edit, best_rows = None, []
        for edit, indices in by_edit.items():
            def completes(i):
                x, y = task.examples[i]
                state = net.forward(x, False)
                return net.predict(net.partial(state, (edit,))) == y

            if not all(completes(t['example_index']) for t in tracked):
                continue
            rows = [i for i in indices if not correct(net, task, i) and completes(i)][:remaining]
            if len(rows) > len(best_rows):
                best_edit, best_rows = edit, rows
        if best_edit is None:
            break
        j, s = best_edit
        del by_edit[best_edit]
        before = net.weights[j][s]
        net._commit((best_edit,))  # same vote reset / bookkeeping as audit injection
        commits.append(dict(cell=j, slot=s, before=before, corrected=1-before,
                            example_indices=best_rows))
        for i in best_rows:
            x, y = task.examples[i]
            tracked.append(dict(example_index=i, input=list(x), target=list(y), cell=j, slot=s,
                                before=before, corrected=1-before,
                                frozen_delta_u=candidates[i][best_edit], loss=None))
        # Check the committed full forward, not just the partial oracle.
        for t in tracked:
            if not correct(net, task, t['example_index']) or net.weights[t['cell']][t['slot']] != t['corrected']:
                raise AssertionError('incompatible completions at start of observation')
    return tracked, dict(frozen_wrong=len(wrong), sampled_indices=sample,
                         oracle_eligible=sum(bool(c) for c in candidates.values()),
                         oracle_eligible_not_tracked=sum(bool(c) for c in candidates.values())-len(tracked),
                         oracle_distinct_edits=len({edit for row in candidates.values() for edit in row}),
                         commits=commits)


def restore_test(net, task, tracked):
    """Force just the recorded bit on an isolated copy; compare full table."""
    before = correctness(net, task)
    i = tracked['example_index']
    if before[i]:
        raise AssertionError('restore requires the loss-time state')
    restored = deepcopy(net)
    restored.weights[tracked['cell']][tracked['slot']] = tracked['corrected']
    after = correctness(restored, task)
    return dict(recovered=after[i], correct_to_wrong=sum(a and not b for a, b in zip(before, after)),
                wrong_to_correct=sum(not a and b for a, b in zip(before, after)),
                exact_before=sum(before), exact_after=sum(after))


def observe(net, task, tracked, seed, epochs=EPOCHS, freeze_epochs=FREEZE_EPOCHS):
    """Observe after every atomic train_example; never intervene in training.

    Loss-time weight snapshots are copied before the next training update.
    Restore tests are evaluated later at those exact frozen states so sampling
    can be uniform over *all* observed losses, not biased to the first 32.
    """
    train, _ = task.partition(seed)
    order_rng = Random(seed)
    for _ in range(freeze_epochs):
        order = train.copy()
        order_rng.shuffle(order)
    pending = list(tracked)
    snapshots = {}
    curve = []
    main_groups = len(net.main_groups)
    for epoch in range(1, epochs+1):
        order = train.copy()
        order_rng.shuffle(order)
        for offset, index in enumerate(order, 1):
            before = sum(net.flips[:main_groups]) if pending else None
            net.train_example(*task.examples[index])
            # Tap-only edits cannot affect main-only prediction. Inspect all
            # pending rows whenever any main weight was committed.
            if pending and sum(net.flips[:main_groups]) != before:
                survivors = []
                for t in pending:
                    i = t['example_index']
                    if correct(net, task, i):
                        survivors.append(t)
                        continue
                    value = net.weights[t['cell']][t['slot']]
                    t['loss'] = dict(epoch=epoch, update_in_epoch=offset, step=net.steps,
                                     training_example_index=index, bit_value=value,
                                     classification=classify_loss(value, t['corrected']), restore=None)
                    if net.steps not in snapshots:
                        snapshots[net.steps] = [w.copy() for w in net.weights]
                pending = survivors
        preds = bit_predictions(net, task, train)
        # Same training-only eligibility refresh as run_arm, after each epoch.
        net.unsolved = [any(p[o] != task.examples[i][1][o] for i, p in zip(train, preds))
                        for o in range(len(task.arch.names))]
        curve.append(dict(epoch=epoch, steps=net.steps,
                          exact=sum(p == task.examples[i][1] for i, p in zip(train, preds)),
                          cumulative_losses=len(tracked)-len(pending)))
        if epoch % 25 == 0:
            print(f'seed {seed}: continuation epoch {epoch}/{epochs}; '
                  f'{len(tracked)-len(pending)}/{len(tracked)} losses', flush=True)
    losses = [t for t in tracked if t['loss'] is not None]
    for t in Random(seed + 2).sample(losses, min(RESTORE_LIMIT, len(losses))):
        weights = snapshots[t['loss']['step']]
        # Only main-output prediction enters restore; no counters or taps are
        # needed to reproduce it. No mutation of the continuation network.
        frozen = Network(task.arch, weights=weights)
        t['loss']['restore'] = restore_test(frozen, task, t) | dict(weight_sha256=digest(weights))
    return curve


def summarize(tracked):
    losses = [t['loss'] for t in tracked if t['loss'] is not None]
    def counts(rows):
        restores = [loss['restore'] for loss in rows if loss['restore'] is not None]
        n = len(restores)
        recovered = sum(r['recovered'] for r in restores)
        return dict(losses=len(rows), restore_tested=n, restore_recovered=recovered,
                    restore_recovery_rate=recovered/n if n else None,
                    mean_correct_to_wrong=sum(r['correct_to_wrong'] for r in restores)/n if n else None,
                    mean_wrong_to_correct=sum(r['wrong_to_correct'] for r in restores)/n if n else None)
    by_class = {k: counts([r for r in losses if r['classification'] == k])
                for k in (REVERTED, HOLDS_BROKEN)}
    for row in by_class.values():
        row['fraction_of_losses'] = row['losses']/len(losses) if losses else None
    return counts(losses) | dict(tracked=len(tracked), no_observed_loss=len(tracked)-len(losses),
                                 by_class=by_class)


def run_seed(seed, net=None):
    task = arithmetic_task(5, 'add')
    saved = next(s for s in json.loads(FROZEN.read_text())['states'] if s['seed'] == seed)
    if net is None:
        net = run_arm(task, seed, FREEZE_EPOCHS, 'bit', FREEZE_EPOCHS, 4, freeze=True)
    exact = verify_freeze(net, task, seed, saved)
    freeze = dict(exact=exact, expected_exact=EXPECTED[seed], weight_sha256=digest(net.weights), steps=net.steps,
                  vote_sha256=digest(net.votes), counter_sum=sum(map(sum, net.votes)))
    tracked, setup = select_completions(net, task, seed)
    initial_exact = sum(correctness(net, task))
    print(f'seed {seed}: frozen {exact}, enrolled {len(tracked)}; continuing', flush=True)
    curve = observe(net, task, tracked, seed)
    return dict(seed=seed, freeze=freeze, setup=setup, exact_after_setup=initial_exact,
                summary=summarize(tracked), tracked=tracked, curve=curve,
                final_weight_sha256=digest(net.weights))


def save_report(output, states):
    report = dict(kind='bitnative_discriminator', task='add5', total=1024,
                  arm='bit', control=dict(bus_bits=2, k=3, vote_threshold=2, degree_locked=False,
                                         nom_band=None, nom_accumulate=False, ebcn=False, audit_inject=False),
                  seeds=list(SEEDS), freeze_epochs=FREEZE_EPOCHS, continuation_epochs=EPOCHS,
                  sample_size=SAMPLE_SIZE, track_limit=TRACK_LIMIT, restore_limit=RESTORE_LIMIT,
                  observation='after each train_example, main-only exact', states=states)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(output.suffix + '.tmp')
    temp.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    temp.replace(output)


def main(argv=None):
    p = ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=REPORTS / 'bitnative_discriminator.json')
    args = p.parse_args(argv)
    with ProcessPoolExecutor(max_workers=2) as pool:
        states = list(pool.map(run_seed, SEEDS))
    save_report(args.output, states)
    for state in states:
        print(json.dumps(dict(seed=state['seed'], **state['summary']), sort_keys=True))


if __name__ == '__main__':
    main()
