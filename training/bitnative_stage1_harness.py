"""Opt-in Stage 1 truth-table ladder; run with python -m training.bitnative_stage1_harness."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from training.bitnative_stage1 import Architecture, Cell, Network, NOM_BAND

SEEDS = (101, 202, 303, 404, 505)
INJECT_EVERY = 25
INJECT_PROBE_SIZE = 256
INJECT_LIMIT = 64


def bits(n, width):
    return tuple((n >> i) & 1 for i in range(width))


def cube_edges(n):
    return [(v, v ^ (1 << i)) for v in range(1 << n) for i in range(n) if not (v >> i) & 1]


def edge_score(predictions, n):
    if len(predictions) != 1 << n:
        raise ValueError('edge scorer requires the complete truth table in integer input order')
    edges = cube_edges(n)
    return sum(predictions[a] != predictions[b] for a, b in edges), len(edges)


def carry_chain(a, b, n):
    """Longest genuine ripple chain: generate, then successive propagate columns.

    A fresh generate starts a new chain even if there was already a carry;
    kill ends it. Length includes the generating column, so no carry is 0.
    """
    run = longest = 0
    for i in range(n):
        x, y = (a >> i) & 1, (b >> i) & 1
        if x & y:
            run = 1
        elif x ^ y and run:
            run += 1
        else:
            run = 0
        longest = max(run, longest)
    return longest


@dataclass
class Task:
    name: str
    arch: Architecture
    wired: list
    examples: list
    chains: list | None = None
    parity_bits: int | None = None
    split: bool = False

    def partition(self, seed):
        rows = list(range(len(self.examples)))
        if not self.split:
            return rows, rows
        Random(seed).shuffle(rows)
        cut = len(rows) * 3 // 4
        return rows[:cut], rows[cut:]


class Circuit:
    """Construct a hand-wired sparse certificate, then discard the bits for training.

    All arms receive exactly the same fixed rail masks and thresholds. The
    certificate is never used as initialization or as training evidence.
    """
    def __init__(self, n):
        self.n = n
        self.levels = [0] * n
        self.gates = {}

    def gate(self, refs, theta):
        node = len(self.levels)
        self.levels.append(1 + max(self.levels[s] for s, _ in refs))
        self.gates[node] = (tuple(refs), theta)
        return node

    def OR(self, a, b):
        return self.gate(((a, 0), (b, 0)), 1)

    def AND(self, a, b):
        return self.gate(((a, 0), (b, 0)), 2)

    def NOT(self, a):
        return self.gate(((a, 1),), 1)

    def XOR(self, a, b):
        either, both = self.OR(a, b), self.AND(a, b)
        return self.gate(((either, 0), (both, 1)), 2)

    def add(self, a, b, cin=None):
        if len(a) != len(b):
            raise ValueError('equal operand widths required')
        out = []
        carry = cin
        for x, y in zip(a, b):
            xy = self.XOR(x, y)
            both = self.AND(x, y)
            out.append(xy if carry is None else self.XOR(xy, carry))
            carry = both if carry is None else self.OR(both, self.AND(xy, carry))
        return out + [carry]

    def compile(self, outputs, names, final_copy=True):
        depth = max(self.levels[s] for s in outputs) + int(final_copy)
        last = defaultdict(int)
        for node, (refs, _) in self.gates.items():
            for s, _ in refs:
                last[s] = max(last[s], self.levels[node])
        for s in outputs:
            last[s] = max(last[s], depth)
        rng = Random(0)
        prev = {s: s for s in range(self.n)}
        sources = list(prev.values())
        offset = self.n
        layers, weights = [], []
        for level in range(1, depth + 1):
            if level == depth:
                todo = list(outputs)
            else:
                todo = [s for s, l in enumerate(self.levels) if l <= level and last[s] > level]
                # Gates with no descendants at this level are not required.
            cells, new = [], {}
            for s in todo:
                refs, theta = self.gates[s] if self.levels[s] == level else (((s, 0),), 1)
                cell, w = wired_cell([2 * prev[r] + pol for r, pol in refs], theta, sources, rng)
                new[s] = offset + len(cells)
                cells.append(cell)
                weights.append(w)
            # Even a narrow carry/XOR layer must allow six distinct rails.
            while level < depth and len(cells) < 3:
                cell, w = wired_cell([2 * sources[0]], 1, sources, rng)
                cells.append(cell)
                weights.append(w)
            layers.append(tuple(cells))
            sources = list(range(offset, offset + len(cells)))
            offset += len(cells)
            prev = new
        return finish(self.n, layers, weights, names, rng)


def wired_cell(active, theta, nodes, rng):
    active = list(dict.fromkeys(active))
    d = next((d for d in (4, 6) if len(active) <= d <= 2 * len(nodes) and 0 < theta < d and theta != d // 2), None)
    if d is None:
        raise ValueError('cannot fit hand-wired gate to sparse fan-in')
    mask = active + rng.sample([r for s in nodes for r in (2*s, 2*s+1) if r not in active], d-len(active))
    rng.shuffle(mask)
    return Cell(tuple(mask), theta), [int(r in active) for r in mask]


def finish(n, layers, weights, names, rng):
    taps, offset = [], n
    for layer in layers[:-1]:
        nodes = list(range(offset, offset + len(layer)))
        taps.append(tuple(Cell(tuple(rng.sample([2*s+p for s in nodes for p in (0, 1)], 4)), 1)
                          for _ in names))
        offset += len(layer)
    # Taps are not part of the hand-wired inference certificate.
    weights.extend([[0]*len(c.sources) for layer in taps for c in layer])
    return Architecture(n, tuple(layers), tuple(taps), tuple(names)), weights


def parity_task(n):
    if n == 4:
        rng = Random(0)
        h, w = [], []
        for i in range(16):
            cell, weight = wired_cell([0, 2, 4, 6], i % 4 + 1, list(range(4)), rng)
            h.append(cell)
            w.append(weight)
        cell, weight = wired_cell([8, 11, 12, 15], 3, list(range(4, 20)), rng)
        arch, wired = finish(4, [tuple(h), (cell,)], w + [weight], ('parity',), rng)
    elif n == 6:
        c = Circuit(6)
        p = [c.XOR(i, i+1) for i in (0, 2, 4)]
        arch, wired = c.compile([c.XOR(c.XOR(p[0], p[1]), p[2])], ('parity',), final_copy=False)
        assert len(arch.layers) == 6
    else:
        raise ValueError(n)
    return Task(f'parity{n}', arch, wired, [(bits(v, n), (v.bit_count() & 1,)) for v in range(1 << n)], parity_bits=n)


def arithmetic_task(n, operation, split=False):
    c = Circuit(2*n)
    a, b = list(range(n)), list(range(n, 2*n))
    if operation == 'add':
        out = c.add(a, b)
        op = lambda x, y: x + y
    elif operation == 'sub':
        # Two's complement difference with explicit sign (borrow).
        # a + (~b) + 1; invert carry-out to obtain negative sign.
        one = c.gate(((a[0], 0), (a[0], 1)), 1)
        out = c.add(a, [c.NOT(s) for s in b], cin=one)
        out[-1] = c.NOT(out[-1])
        op = lambda x, y: x - y
    elif operation == 'mul':
        # Schoolbook partial products, full unsigned 2n-bit result.
        zero = c.gate(((a[0], 0), (a[0], 1)), 2)
        rows = [[zero]*i + [c.AND(x, b[i]) for x in a] + [zero]*(n-i) for i in range(n)]
        out = rows[0]
        for row in rows[1:]:
            out = c.add(out, row)[:2*n]
        op = lambda x, y: x * y
    else:
        raise ValueError(operation)
    arch, wired = c.compile(out, [f'{operation}_bit{i}' for i in range(len(out))])
    pairs = [(x, y) for x in range(1 << n) for y in range(1 << n)]
    examples = [(bits(x, n) + bits(y, n), bits(op(x, y), len(out))) for x, y in pairs]
    chains = [carry_chain(x, y, n) for x, y in pairs] if operation == 'add' else None
    return Task(f'{operation}{n}' + ('_split' if split else ''), arch, wired, examples, chains, split=split)


def metrics(task, indices, predictions):
    targets = [task.examples[i][1] for i in indices]
    exact = sum(p == y for p, y in zip(predictions, targets))
    hits = [sum(p[i] == y[i] for p, y in zip(predictions, targets)) for i in range(len(task.arch.names))]
    zero = [sum(y[i] == 0 for y in targets) for i in range(len(hits))]
    result = dict(exact=exact, total=len(indices), accuracy=exact / len(indices),
                  per_bit={n: dict(hits=h, total=len(indices), accuracy=h/len(indices), always_zero=z/len(indices))
                           for n, h, z in zip(task.arch.names, hits, zero)})
    if task.parity_bits:
        if indices != list(range(1 << task.parity_bits)):
            raise ValueError('parity must be evaluated on ordered full table')
        hit, total = edge_score([p[0] for p in predictions], task.parity_bits)
        result['edges'] = dict(hits=hit, total=total, accuracy=hit/total)
    if task.chains is not None:
        breakdown = defaultdict(lambda: dict(exact=0, errors=0, total=0))
        for i, p, y in zip(indices, predictions, targets):
            b = breakdown[task.chains[i]]
            b['total'] += 1
            b['exact'] += int(p == y)
            b['errors'] += int(p != y)
        result['carry_chain'] = dict(sorted(breakdown.items()))
    return result


def bit_predictions(net, task, indices, tap_on=False):
    return [net.predict(net.forward(task.examples[i][0], tap_on), tap_on) for i in indices]


class FloatControl:
    """Same masks, units, weights and fixed thresholds; standard Adam/BCE.

    Complementary continuous sigmoid rails replace the hard bits. Float
    computations are confined to this separate control and reporting code.
    """
    def __init__(self, arch, seed):
        import torch
        from torch import nn
        self.torch = torch
        self.nn = nn
        self.arch = arch
        torch.manual_seed(seed)
        self.layers = (*arch.layers, *arch.taps)
        self.params = nn.ParameterList([
            nn.Parameter(torch.full((sum(len(c.sources) for c in layer),), .5) +
                         torch.randn(sum(len(c.sources) for c in layer)) * .3)
            for layer in self.layers])
        self.indices = [torch.tensor([src for c in layer for src in c.sources]) for layer in self.layers]
        self.destinations = [torch.tensor([i for i, c in enumerate(layer) for _ in c.sources])
                             for layer in self.layers]
        self.thresholds = [torch.tensor([c.theta for c in layer], dtype=torch.float32) for layer in self.layers]
        self.opt = torch.optim.Adam(self.params, lr=0.01)
        self.unsolved = [True]*len(arch.names)

    def _head(self, rails, i):
        terms = rails[:, self.indices[i]] * self.params[i]
        sums = rails.new_zeros((rails.shape[0], len(self.layers[i])))
        return sums.index_add(1, self.destinations[i], terms) - self.thresholds[i]

    def forward(self, x, tap_on):
        t = self.torch
        values = x
        def dual(v):
            return t.stack((v, 1-v), dim=-1).flatten(1)
        history = []
        for i in range(len(self.arch.layers)):
            logits = self._head(dual(values), i)
            history.append(logits)
            if i < len(self.arch.layers)-1:
                values = t.cat((values, logits.sigmoid()), dim=1)
        if not tap_on:
            return [history[-1]]
        return [history[-1]] + [self._head(dual(values), i+len(self.arch.layers)) for i in range(len(self.arch.taps))]

    def train_example(self, x, target):
        t = self.torch
        x, y = t.tensor([x], dtype=t.float32), t.tensor([target], dtype=t.float32)
        heads = self.forward(x, True)
        loss = self.nn.functional.binary_cross_entropy_with_logits(heads[0], y)
        if any(self.unsolved):
            for head in heads[1:]:
                loss = loss + self.nn.functional.binary_cross_entropy_with_logits(head[:, self.unsolved], y[:, self.unsolved])
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

    def predictions(self, task, indices, tap_on=False):
        t = self.torch
        with t.no_grad():
            heads = self.forward(t.tensor([task.examples[i][0] for i in indices], dtype=t.float32), tap_on)
            main = heads[0] >= 0
            result = main.clone()
            if tap_on:
                votes = sum((h >= 0).int() for h in heads)
                vote = t.where(2*votes == len(heads), main, 2*votes > len(heads))
                result[:, self.unsolved] = vote[:, self.unsolved]
        return [tuple(map(int, row)) for row in result.tolist()]


def emit(record):
    print(json.dumps(record, sort_keys=True), flush=True)


def solved(task, result):
    if task.name == 'add5_split':
        return result['accuracy'] >= .95
    if task.name == 'parity6':
        return result['edges']['accuracy'] >= .95
    if task.name == 'mul4':
        return result['accuracy'] >= .8 and all(v['accuracy'] >= .9 for v in result['per_bit'].values())
    return result['exact'] == result['total'] and ('edges' not in result or result['edges']['hits'] == result['edges']['total'])


def inject_audit_toggles(net, probe):
    """Harness-only intervention: rank exact single-toggle sums at one freeze.

    No update is made until every legal toggle has been scored against the
    same weights, priorities and active taps. Report frozen (not joint) ΔU.
    """
    if len(probe) != INJECT_PROBE_SIZE:
        raise ValueError('audit injection requires a fixed 256-example training probe')
    deltas = defaultdict(int)
    priorities = net.priorities
    for x, target in probe:
        state = net.forward(x)
        for j, i, delta in net.single_toggle_deltas(state, target, priorities):
            deltas[j, i] += delta
    ranked = sorted((edit for edit, delta in deltas.items() if delta > 0),
                    key=lambda edit: (-deltas[edit], edit))
    chosen = ranked[:INJECT_LIMIT]
    for edit in chosen:
        net._commit((edit,))
    return dict(count=len(chosen),
                mean_delta_u=sum(deltas[edit] for edit in chosen)/len(chosen) if chosen else None,
                legal=len(deltas), beneficial=len(ranked),
                edits=[dict(cell=j, weight=i, delta_u=deltas[j, i]) for j, i in chosen])


def run_arm(task, seed, epochs, arm, audit_every, audit_examples, bus_bits=2, k=3, degree_locked=False,
            nom_band=None, nom_accumulate=False, audit_inject=False, ebcn=False, freeze=False):
    train, test = task.partition(seed)
    bit_arm = arm == 'bit'
    if freeze and (not bit_arm or ebcn or nom_band is not None or nom_accumulate or audit_inject or degree_locked):
        raise ValueError('freeze requires the bit CONTROL configuration')
    if ebcn and audit_inject:
        raise ValueError('EBCN cannot be combined with audit injection')
    net = Network(task.arch, seed, bus_bits=bus_bits, k=k, degree_locked=degree_locked,
                  nom_band=nom_band, nom_accumulate=nom_accumulate, ebcn=ebcn) if bit_arm else FloatControl(task.arch, seed)
    predict = (lambda ids, taps=False: bit_predictions(net, task, ids, taps)) if bit_arm else (
        lambda ids, taps=False: net.predictions(task, ids, taps))
    order_rng = Random(seed)
    probe_ids = Random(seed+1).sample(train, min(audit_examples, len(train)))
    probe = [task.examples[i] for i in probe_ids]
    injection_enabled = bit_arm and audit_inject
    injected_flips = training_flips = 0
    if injection_enabled:
        if len(train) < INJECT_PROBE_SIZE:
            raise ValueError('audit injection requires at least 256 training examples')
        injection_ids = Random(seed+1).sample(train, INJECT_PROBE_SIZE)
        injection_probe = [task.examples[i] for i in injection_ids]
    records, steps, first_solve = [], 0, None
    for epoch in range(epochs+1):
        if epoch:
            if injection_enabled:
                before_training = sum(net.flips)
            order = train.copy()
            order_rng.shuffle(order)
            for i in order:
                net.train_example(*task.examples[i])
                steps += 1
            if injection_enabled:
                training_flips += sum(net.flips) - before_training
        injection = None
        if injection_enabled and epoch and epoch % INJECT_EVERY == 0:
            injection = inject_audit_toggles(net, injection_probe)
            injected_flips += injection['count']
        # Refresh tap eligibility on the training table only, never held-out labels.
        train_preds = predict(train)
        net.unsolved = [any(p[o] != task.examples[i][1][o] for i, p in zip(train, train_preds))
                        for o in range(len(task.arch.names))]
        if freeze:
            # Pure reporting/audits are unnecessary for reproducing weights.
            # The epoch-zero and every subsequent unsolved refresh are kept.
            if epoch and epoch % 25 == 0:
                emit(dict(kind='ebcn_freeze_progress', seed=seed, epoch=epoch))
            continue
        off = metrics(task, test, predict(test))
        on = metrics(task, test, predict(test, True))
        if first_solve is None and solved(task, off):
            first_solve = steps
        record = dict(kind='curve', task=task.name, arm=arm, seed=seed, bus_bits=bus_bits if bit_arm else None,
                      epoch=epoch, steps=steps, steps_to_solve=first_solve, tap_off=off, tap_on=on,
                      unsolved=[n for n, active in zip(task.arch.names, net.unsolved) if active])
        if bit_arm:
            record['layer_names'] = [f'hidden_{i+1}' for i in range(len(task.arch.layers)-1)] + ['output'] + [f'tap_{i+1}' for i in range(len(task.arch.taps))]
            record['flips_by_layer'] = net.flips.copy()
            record['flip_events'] = dict(net.flip_events)
            record['vote_account'] = dict(net.vote_account)
            record['counter_sum'] = sum(map(sum, net.votes))
            if ebcn:
                record['ebcn'] = True
            if nom_band is not None or nom_accumulate or injection_enabled:
                record.update(nom_band=nom_band, nom_accumulate=nom_accumulate,
                              audit_inject=injection_enabled)
            if injection_enabled:
                record['injected_flips'] = injected_flips
                record['training_flips'] = training_flips
                if sum(net.flips) != training_flips + injected_flips:
                    raise AssertionError('injection flip ledger does not reconcile')
                if injection is not None:
                    record['audit_injection'] = injection | {'probe_indices': injection_ids}
            if epoch % audit_every == 0 or epoch == epochs or first_solve is not None:
                record['audit_example_indices'] = probe_ids
                record['recall_by_layer'] = net.audit(probe)
                for group in record['recall_by_layer']:
                    group['recall'] = group['verified']/group['beneficial'] if group['beneficial'] else None
                record['lambda_per_output'] = net.branching(probe)
                for counts in record['lambda_per_output'].values():
                    counts['lambda'] = counts['flips']/counts['interventions'] if counts['interventions'] else None
        emit(record)
        records.append(record)
        if first_solve is not None:
            break
    return net if freeze else records


def _recall_counts():
    return dict(legal=0, beneficial=0, beneficial_comp=0, nominations=0,
                hits=0, hits_comp=0)


def _recall_rates(counts):
    return counts | dict(
        misses=counts['beneficial'] - counts['hits'],
        misses_comp=counts['beneficial_comp'] - counts['hits_comp'],
        nomination_misses=counts['nominations'] - counts['hits'],
        Recall_all=counts['hits'] / counts['beneficial'] if counts['beneficial'] else None,
        Recall_comp=counts['hits_comp'] / counts['beneficial_comp'] if counts['beneficial_comp'] else None)


def ebcn_recall(net, examples):
    """Count frozen example/edit opportunities; include enabled taps in oracle."""
    from training.bitnative_ebcn import nominate

    layers = [_recall_counts() for _ in net.groups]
    priorities = net.priorities
    exact = no_nomination = 0
    for x, target in examples:
        state = net.forward(x)
        if net.predict(state) == tuple(target):
            exact += 1
            continue
        good, complete = set(), set()
        for j, i, delta in net.single_toggle_deltas(state, target, priorities):
            counts = layers[net.layer_of[j]]
            counts['legal'] += 1
            if delta > 0:
                good.add((j, i))
                counts['beneficial'] += 1
                if net.predict(net.partial(state, ((j, i),))) == tuple(target):
                    complete.add((j, i))
                    counts['beneficial_comp'] += 1
        edit = nominate(net, state, target)
        if edit is None:
            no_nomination += 1
        else:
            counts = layers[net.layer_of[edit[0]]]
            counts['nominations'] += 1
            counts['hits'] += int(edit in good)
            counts['hits_comp'] += int(edit in complete)
    return _recall_summary(layers, exact, len(examples), no_nomination)


def _recall_summary(layers, exact, total, no_nomination):
    counts = {k: sum(layer[k] for layer in layers) for k in _recall_counts()}
    wrong = total - exact
    return _recall_rates(counts) | dict(
        exact=exact, total=total, wrong_examples=wrong,
        no_nomination=no_nomination,
        no_nomination_rate=no_nomination / wrong if wrong else None,
        recall_by_layer=[_recall_rates(layer) for layer in layers])


def _ebcn_recall_seed(seed):
    task = arithmetic_task(5, 'add')
    net = run_arm(task, seed, 500, 'bit', 500, 4, freeze=True)
    weights = [w.copy() for w in net.weights]
    trackers, unsolved = net.trackers.copy(), net.unsolved.copy()
    result = ebcn_recall(net, task.examples)
    if (net.weights, net.trackers, net.unsolved) != (weights, trackers, unsolved):
        raise AssertionError('frozen state changed during recall')
    return result | dict(seed=seed, epochs=500, steps=net.steps,
                         expected_exact={202: 24, 101: 21}[seed],
                         weights=weights, trackers=trackers, unsolved=unsolved,
                         weight_sha256=sha256(json.dumps(weights).encode()).hexdigest())


def run_ebcn_recall(output):
    """Reproduce both CONTROL states independently; save after each finishes."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    task = arithmetic_task(5, 'add')
    layer_names = ([f'hidden_{i+1}' for i in range(len(task.arch.layers)-1)]
                   + ['output'] + [f'tap_{i+1}' for i in range(len(task.arch.taps))])
    report = dict(kind='ebcn_recall', task=task.name, epochs=500, seeds=[202, 101],
                  layer_names=layer_names, states=[], pooled=None)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(_ebcn_recall_seed, seed) for seed in report['seeds']]
        for future in as_completed(futures):
            state = future.result()
            report['states'].append(state)
            states = report['states']
            states.sort(key=lambda state: report['seeds'].index(state['seed']))
            layers = [{k: sum(state['recall_by_layer'][i][k] for state in states)
                       for k in _recall_counts()} for i in range(len(layer_names))]
            report['pooled'] = _recall_summary(
                layers, sum(s['exact'] for s in states), sum(s['total'] for s in states),
                sum(s['no_nomination'] for s in states))
            pending = output.with_name(output.name + '.tmp')
            pending.write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
            pending.replace(output)
            emit({k: v for k, v in state.items() if k != 'weights'})
    return report


def capacity(task):
    net = Network(task.arch, weights=task.wired)
    indices = list(range(len(task.examples)))
    groups = (*task.arch.layers, *task.arch.taps)
    masks = [[(c.sources, c.theta) for c in layer] for layer in groups]
    rec = dict(kind='capacity', task=task.name, arm='hand_wired',
               mask_sha256=sha256(json.dumps(masks).encode()).hexdigest(),
               layer_widths=list(map(len, task.arch.layers)), tap_widths=list(map(len, task.arch.taps)),
               width=task.arch.width, depth=len(task.arch.layers),
               weights=sum(len(c.sources) for layer in (*task.arch.layers, *task.arch.taps) for c in layer),
               tap_off=metrics(task, indices, bit_predictions(net, task, indices)))
    emit(rec)
    if rec['tap_off']['exact'] != rec['tap_off']['total']:
        raise AssertionError(f'hand-wired capacity certificate failed: {task.name}')
    return rec


def verdict(task, bit, control):
    b, f = bit[-1]['tap_off'], control[-1]['tap_off']
    bs, fs = bit[-1]['steps_to_solve'], control[-1]['steps_to_solve']
    if task.name == 'mul4':
        absolute = solved(task, b)
        relative = b['accuracy'] >= f['accuracy']-.1 and all(
            b['per_bit'][n]['accuracy'] >= v['accuracy']-.1 for n, v in f['per_bit'].items())
        passed = absolute or relative
        kill = any(b['per_bit'][f'mul_bit{i}']['accuracy'] <= b['per_bit'][f'mul_bit{i}']['always_zero'] for i in (3,4,5))
    elif task.name == 'add5_split':
        passed = solved(task, b) and b['accuracy'] >= f['accuracy']-.05
        kill = (fs is not None and (bs if bs is not None else bit[-1]['steps']) > 10*fs) or (
            b['per_bit']['add_bit0']['accuracy'] >= .9 and any(
                .5 <= b['per_bit'][f'add_bit{i}']['accuracy'] <= .65 for i in (4,5)))
    elif task.parity_bits:
        passed = solved(task, b)
        kill = b['edges']['accuracy'] <= .5
    else:
        passed = solved(task, b)
        kill = (fs is not None and (bs if bs is not None else bit[-1]['steps']) > 10*fs) or (
            b['per_bit'][task.arch.names[0]]['accuracy'] >= .9 and any(
                .5 <= b['per_bit'][n]['accuracy'] <= .65 for n in task.arch.names[2:]))
    return dict(kind='verdict', task=task.name, passed=passed and not kill, kill=kill,
                bit_steps_to_solve=bs, float_steps_to_solve=fs, exact_gap=b['accuracy']-f['accuracy'],
                width_ratio=1, steps_ratio=bs/fs if bs is not None and fs else None)


def main(argv=None):
    p = ArgumentParser(description=__doc__)
    p.add_argument('--smoke', action='store_true', help='only decisive add5, one seed, one full-table epoch by default')
    p.add_argument('--seed', type=int, choices=SEEDS)
    p.add_argument('--epochs', type=int)
    p.add_argument('--audit-every', type=int, default=10)
    p.add_argument('--audit-examples', type=int, default=4)
    p.add_argument('--k', type=int, choices=(2,3,4), default=3)
    p.add_argument('--degree-locked', action='store_true')
    p.add_argument('--nom-band', '--nom_band', type=int, nargs='?', const=NOM_BAND, choices=(NOM_BAND,),
                   help='widen nomination to |raw margin| <= 2 (default: stage 1)')
    p.add_argument('--nom-accumulate', '--nom_accumulate', action='store_true',
                   help='commit threshold-ready nominations without partial-forward gating')
    p.add_argument('--audit-inject', '--audit_inject', action='store_true',
                   help='diagnostic only: inject up to 64 positive frozen toggles every 25 epochs')
    p.add_argument('--ebcn', action='store_true', help='commit at most one fresh EBCN nomination per bit example')
    p.add_argument('--ebcn-recall', action='store_true', help='freeze add5 CONTROL at 500 epochs for seeds 202 and 101 and audit full-table recall')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(argv)
    if (args.ebcn or args.ebcn_recall) and (args.nom_band is not None or args.nom_accumulate
                                            or args.audit_inject or args.degree_locked):
        p.error('EBCN is incompatible with repair flags and degree lock')
    if args.ebcn_recall:
        if args.ebcn or args.seed is not None or args.epochs is not None or args.smoke or args.k != 3:
            p.error('--ebcn-recall uses the fixed add5 CONTROL protocol; supply only --output')
        run_ebcn_recall(args.output)
        return
    epochs = args.epochs if args.epochs is not None else (1 if args.smoke else 500)
    if epochs < 1 or args.audit_every < 1 or args.audit_examples < 1:
        p.error('positive epochs and audit parameters required')
    if not args.smoke and epochs > 500:
        p.error('Test 0 must be capped at 500 epochs')
    if args.audit_inject and not args.smoke:
        p.error('--audit-inject requires a 256-example probe; the ladder includes smaller tables; use --smoke for add5')
    seeds = (args.seed or SEEDS[0],) if args.smoke else ((args.seed,) if args.seed else SEEDS)
    import torch
    torch.set_num_threads(1)
    tasks = [arithmetic_task(5, 'add')]
    if not args.smoke:
        tasks.extend([parity_task(4), arithmetic_task(4,'add'), arithmetic_task(4,'sub'),
                      arithmetic_task(5,'add', True), arithmetic_task(4,'mul'), parity_task(6)])
    all_records = []
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(all_records, indent=2, sort_keys=True)+'\n')

    for task in tasks:
        task_verdicts, paired = [], []
        all_records.append(capacity(task))
        for seed in seeds:
            kwargs = dict(task=task, seed=seed, epochs=epochs, audit_every=args.audit_every,
                          audit_examples=args.audit_examples, k=args.k, degree_locked=args.degree_locked)
            if args.nom_band is not None or args.nom_accumulate or args.audit_inject:
                kwargs.update(nom_band=args.nom_band, nom_accumulate=args.nom_accumulate,
                              audit_inject=args.audit_inject)
            if args.ebcn:
                kwargs['ebcn'] = True
            b = run_arm(arm='bit', **kwargs)
            f = run_arm(arm='float', **kwargs)
            v = verdict(task, b, f) | {'seed': seed, 'bus_bits': 2, 'smoke': args.smoke}
            emit(v)
            task_verdicts.append(v)
            paired.append((kwargs, b, f))
            all_records.extend([*b, *f, v])
            save()
        summary = dict(kind='task_summary', task=task.name, seeds=list(seeds),
                       all_seeds_pass=all(v['passed'] for v in task_verdicts),
                       any_seed_kill=any(v['kill'] for v in task_verdicts), smoke=args.smoke)
        emit(summary)
        all_records.append(summary)
        save()
        # A task-level Test 1/2 failure triggers paired reruns on every seed;
        # do not select only the failed seeds or modify any other hyperparameter.
        if not args.smoke and task.name not in ('parity4', 'add5') and not summary['all_seeds_pass']:
            for bus in (4, 8):
                ablations = []
                for kwargs, b, f in paired:
                    a = run_arm(arm='bit', bus_bits=bus, **kwargs)
                    av = verdict(task, a, f) | {'seed': kwargs['seed'], 'bus_bits': bus,
                         'accuracy_change': a[-1]['tap_off']['accuracy'] - b[-1]['tap_off']['accuracy'],
                         'snaps_back': verdict(task, a, f)['passed']}
                    emit(av)
                    ablations.append(av)
                    all_records.extend([*a, av])
                    save()
                ablation_summary = dict(kind='ablation_summary', task=task.name, bus_bits=bus,
                    all_seeds_pass=all(v['passed'] for v in ablations), any_seed_kill=any(v['kill'] for v in ablations))
                emit(ablation_summary)
                all_records.append(ablation_summary)
                save()


if __name__ == '__main__':
    main()
