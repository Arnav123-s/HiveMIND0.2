"""Stage 1: online, integer-only training of sparse dual-rail threshold nets.

A mask entry names an input rail, not a weight: weight 0 omits that rail,
weight 1 includes it in the popcount. Both rails of a logical unit are always
complementary. The mask and raw threshold are immutable. See the protocol in
BITNATIVE_STAGE1.md for the explicitly chosen under-specified conventions.
"""
from dataclasses import dataclass
from random import Random
from collections import defaultdict
from itertools import combinations


M = 2
NOM_BAND = 2


@dataclass(frozen=True)
class Cell:
    sources: tuple[int, ...]  # global logical unit index * 2 + rail (0=+, 1=-)
    theta: int

    def __post_init__(self):
        d = len(self.sources)
        if d not in (4, 6) or len(set(self.sources)) != d:
            raise ValueError('expected 4 or 6 distinct input rails')
        if not 0 < self.theta < d or self.theta == d // 2:
            raise ValueError('threshold must be interior and off median')


@dataclass(frozen=True)
class Architecture:
    inputs: int
    layers: tuple[tuple[Cell, ...], ...]  # hidden layers then output layer
    taps: tuple[tuple[Cell, ...], ...]  # one readout for each hidden layer
    names: tuple[str, ...]

    def __post_init__(self):
        if len(self.layers) < 2 or len(self.taps) != len(self.layers) - 1:
            raise ValueError('each hidden layer needs a readout')
        start, stop = 0, self.inputs
        for i, layer in enumerate(self.layers):
            if not layer or any(not start <= r // 2 < stop for c in layer for r in c.sources):
                raise ValueError('main masks must connect adjacent layers')
            start, stop = stop, stop + len(layer)
            if i < len(self.taps):
                if len(self.taps[i]) != len(self.names) or any(
                    not start <= r // 2 < stop for c in self.taps[i] for r in c.sources
                ):
                    raise ValueError('tap mask must read its hidden layer')
        if len(self.layers[-1]) != len(self.names):
            raise ValueError('output names must match output units')

    @property
    def main_count(self):
        return sum(map(len, self.layers))

    @property
    def width(self):
        return max(map(len, self.layers[:-1]))


@dataclass
class State:
    activations: list[int]  # one logical bit; rail accessor yields the two bits
    margins: list[int]      # indexed by cell id, in raw count units

    def copy(self):
        return State(self.activations.copy(), self.margins.copy())


def rail(bits, source):
    return bits[source // 2] ^ (source & 1)


def boundary(margin):
    return margin in (-1, 0)


def nomination_eligible(margin, signal, nom_band=None):
    """Raw popcount gating; the legacy boundary also requires direction."""
    if nom_band is not None:
        return abs(margin) <= nom_band
    return boundary(margin) and (margin == -1) == (signal > 0)


def signed_margin(margin, target):
    return margin if target else -margin


def protected(margin, target):
    return signed_margin(margin, target) >= M


def score(margin, target):
    """Integer asymmetric utility: wrong predictions cost twice the deficit.

    Correct-by-margin predictions saturate, so do not send an error signal.
    A zero-margin negative target is wrong, while positive target is correct.
    """
    s = signed_margin(margin, target)
    wrong = int(margin >= 0) != target
    return -2 * (M - s) if wrong else min(M, s)


def error(margin, target, priority):
    return 0 if protected(margin, target) else priority * (1 if target else -1)


def clipped(value, bits):
    if bits == 2:  # ternary sign-only baseline, magnitude discarded
        return (value > 0) - (value < 0)
    return max(-(1 << (bits - 1)), min((1 << (bits - 1)) - 1, value))


class Network:
    def __init__(self, arch, seed=101, weights=None, bus_bits=2, k=3,
                 vote_threshold=2, degree_locked=False, nom_band=None, nom_accumulate=False, ebcn=False):
        if bus_bits not in (2, 4, 8) or k not in (2, 3, 4) or vote_threshold < 1:
            raise ValueError('invalid trainer configuration')
        if nom_band not in (None, NOM_BAND):
            raise ValueError('nom_band must be None (stage 1) or 2')
        if ebcn and (nom_band is not None or nom_accumulate or degree_locked):
            raise ValueError("EBCN requires unlocked single toggles and no repair flags")
        self.ebcn = ebcn
        self.nom_band, self.nom_accumulate = nom_band, nom_accumulate
        self.arch, self.bus_bits, self.k = arch, bus_bits, k
        self.vote_threshold, self.degree_locked = vote_threshold, degree_locked
        self.cells = tuple(c for layer in (*arch.layers, *arch.taps) for c in layer)
        self.groups = []
        start = 0
        for layer in (*arch.layers, *arch.taps):
            self.groups.append(tuple(range(start, start + len(layer))))
            start += len(layer)
        self.main_groups = self.groups[:len(arch.layers)]
        self.output = self.main_groups[-1]
        self.tap_groups = self.groups[len(arch.layers):]
        self.tap_out = {j: o for group in self.tap_groups for o, j in enumerate(group)}
        self.layer_of = {j: i for i, group in enumerate(self.groups) for j in group}
        self.children = defaultdict(set)
        for j, c in enumerate(self.cells):
            for s in c.sources:
                self.children[s // 2].add(j)
        rng = Random(seed)
        self.weights = ([list(w) for w in weights] if weights is not None else
                        [[rng.randrange(2) for _ in c.sources] for c in self.cells])
        if len(self.weights) != len(self.cells) or any(
            len(w) != len(c.sources) or any(b not in (0, 1) for b in w)
            for c, w in zip(self.cells, self.weights)
        ):
            raise ValueError('invalid weights')
        self.votes = [[0] * len(w) for w in self.weights]
        self.trackers = [0] * len(self.output)
        self.unsolved = [True] * len(self.output)
        self.flips = [0] * len(self.groups)
        self.flip_events = defaultdict(int)
        self.vote_account = defaultdict(int)
        self.steps = 0

    @property
    def priorities(self):
        return [1 if t < 2 else 2 if t < 4 else 4 for t in self.trackers]

    def _eval(self, state, j, toggles=()):
        c = self.cells[j]
        count = sum(rail(state.activations, src) * (w ^ (i in toggles))
                    for i, (src, w) in enumerate(zip(c.sources, self.weights[j])))
        state.margins[j] = count - c.theta
        state.activations[self.arch.inputs + j] = int(count >= c.theta)

    def forward(self, x, tap_on=True):
        if len(x) != self.arch.inputs or any(b not in (0, 1) for b in x):
            raise ValueError('expected binary example')
        state = State(list(x) + [0] * len(self.cells), [0] * len(self.cells))
        for j in range(self.arch.main_count):
            self._eval(state, j)
        if tap_on:
            for j, o in self.tap_out.items():
                if self.unsolved[o]:
                    self._eval(state, j)
        return state

    def predict(self, state, tap_on=False):
        out = [state.activations[self.arch.inputs + j] for j in self.output]
        if tap_on:
            for o, main in enumerate(out):
                if self.unsolved[o]:
                    # Residual readouts vote on the hard decision. Main breaks ties.
                    v = main + sum(state.activations[self.arch.inputs + g[o]] for g in self.tap_groups)
                    n = 1 + len(self.tap_groups)
                    out[o] = main if 2 * v == n else int(2 * v > n)
        return tuple(out)

    def _enabled(self, j):
        return j not in self.tap_out or self.unsolved[self.tap_out[j]]

    def heads(self):
        return [(o, j) for o, j in enumerate(self.output)] + [
            (o, j) for j, o in self.tap_out.items() if self.unsolved[o]]

    def utility(self, state, target, priorities):
        return sum(priorities[o] * score(state.margins[j], target[o]) for o, j in self.heads())

    def partial(self, state, edits=(), intervention=None):
        """Re-evaluate only edited cells and descendants whose input changed.

        No weight mutations; works for coordinated edits and rail interventions.
        An intervention is a logical input/unit id (swap its two rails).
        """
        result = state.copy()
        by_cell = defaultdict(set)
        for j, i in edits:
            by_cell[j].add(i)
        pending = set(by_cell)
        if intervention is not None:
            result.activations[intervention] ^= 1
            pending.update(self.children[intervention])
        while pending:
            j = min(pending)
            pending.remove(j)
            if not self._enabled(j):
                continue
            node = self.arch.inputs + j
            old = result.activations[node]
            self._eval(result, j, by_cell[j])
            if result.activations[node] != old:
                pending.update(self.children[node])
        return result

    def _propagate(self, state, target, priorities):
        """Backward nomination only: no weight mutations or partial forwards.

        Accumulate integer child evidence then quantize the backward bus. A
        child must be at an exact boundary AND the parent rail change must be
        able to cross it in the requested direction. A parent must itself be
        at an exact boundary with at least one active feasible weight toggle.
        R1 replaces both directional boundary gates with a raw margin band
        and additionally gates direct heads; protection and rail direction
        checks still apply.
        """
        raw = [0] * len(self.cells)
        output_signal = [error(state.margins[j], target[o], priorities[o])
                         for o, j in enumerate(self.output)]
        for o, j in self.heads():
            # Every active readout gets the same one-hop output signal;
            # the readout's own protected margin needs no further evidence.
            raw[j] = 0 if protected(state.margins[j], target[o]) else output_signal[o]
        signals = [0] * len(self.cells)
        direct = set(self.output) | set(self.tap_out)
        for j in reversed(range(len(self.cells))):
            if not self._enabled(j):
                continue
            m = state.margins[j]
            q = raw[j] if j in direct else clipped(raw[j], self.bus_bits)
            if self.nom_band is not None and not nomination_eligible(m, q, self.nom_band):
                continue
            if j not in direct:
                if not nomination_eligible(m, q, self.nom_band):
                    continue
                if not self._feasible(state, j, q):
                    continue
            signals[j] = q
            if not q or not nomination_eligible(m, q, self.nom_band):
                continue
            # A parent flip may change both rails; use the net contribution.
            deltas = defaultdict(int)
            for src, w in zip(self.cells[j].sources, self.weights[j]):
                parent = src // 2 - self.arch.inputs
                if parent >= 0:
                    deltas[parent] += w * (1 - 2 * rail(state.activations, src))
            for parent, delta in deltas.items():
                if delta * q > 0:
                    desired = 1 - 2 * state.activations[self.arch.inputs + parent]
                    raw[parent] += abs(q) * desired
        return signals

    def _feasible(self, state, j, q):
        return q and any(rail(state.activations, src) and (1 - 2 * w) * q > 0
                         for src, w in zip(self.cells[j].sources, self.weights[j]))

    def _next_votes(self, state, signals):
        """Activity-gated leak and bounded signed votes, with exact accounting."""
        new = [v.copy() for v in self.votes]
        account = defaultdict(int)
        for j, c in enumerate(self.cells):
            if not self._enabled(j):
                continue
            for i, src in enumerate(c.sources):
                if not rail(state.activations, src):
                    continue
                old = new[j][i]
                evidence = signals[j]
                leak = (-(old > 0) + (old < 0)) if not evidence else 0
                next_value = clipped(old + leak + evidence, 8)
                new[j][i] = next_value
                account['leak'] += leak
                account['evidence'] += evidence
                account['saturation'] += next_value - old - leak - evidence
        return new, account

    def _candidates(self, state, j, signal, votes):
        if not signal:
            return []
        w = self.weights[j]
        ready = [i for i, v in enumerate(votes[j]) if v * (1 - 2 * w[i]) >= self.vote_threshold
                 and rail(state.activations, self.cells[j].sources[i]) and v * signal > 0]
        ready.sort(key=lambda i: (-abs(votes[j][i]), i))
        if self.nom_accumulate:
            # Every committed bit must independently reach threshold. Degree
            # lock permits no singles, and same-signal ready bits cannot form
            # an opposite-weight swap.
            return [] if self.degree_locked else [(i,) for i in ready]
        # All legal paired swaps with at least one supported active edit. The
        # inactive companion is degree-balancing, not extra backward evidence.
        swaps = [tuple(sorted((i, k))) for i in ready for k in range(len(w)) if w[i] != w[k]]
        return sorted(set(swaps)) if self.degree_locked else (
            [(i,) for i in ready] + sorted(set(swaps)) + list(combinations(ready, 2)))

    def plan(self, state, target, priorities, votes=None):
        signals = self._propagate(state, target, priorities)
        if votes is None:
            votes, _ = self._next_votes(state, signals)
        candidates = {j: self._candidates(state, j, signals[j], votes) for j in range(len(self.cells))}
        if self.nom_accumulate:
            return signals, candidates, [j for j in range(len(self.cells)) if candidates[j]]
        selected = []
        # Direct heads are all eligible, not budgeted by hidden-layer top K.
        for j in (*self.output, *self.tap_out):
            if candidates[j]:
                selected.append(j)
        for group in reversed(self.main_groups[:-1]):
            ranked = sorted((j for j in group if candidates[j]),
                            key=lambda j: (-abs(signals[j]), -max(map(abs, votes[j])), j))
            selected.extend(ranked[:self.k])
        return signals, candidates, selected

    def _verified(self, state, target, priorities, j, candidates):
        baseline = self.utility(state, target, priorities)
        result = []
        for indices in candidates:
            edits = tuple((j, i) for i in indices)
            after = self.partial(state, edits)
            result.append((self.utility(after, target, priorities) - baseline, edits, after))
        return result

    def _commit(self, edits):
        for j, i in edits:
            self.weights[j][i] ^= 1
            self.flips[self.layer_of[j]] += 1
            self.vote_account['reset'] -= self.votes[j][i]
            self.votes[j][i] = 0
        self.flip_events[len(edits)] += 1

    def train_example(self, x, target):
        state = self.forward(x)
        if self.ebcn:
            from training.bitnative_ebcn import nominate
            edit = nominate(self, state, target)
            if edit is not None:
                self._commit((edit,))
                state = self.forward(x)
            self._refresh_trackers(state, target)
            return
        priorities = self.priorities
        signals = self._propagate(state, target, priorities)
        self.votes, account = self._next_votes(state, signals)
        for key, value in account.items():
            self.vote_account[key] += value
        _, candidates, selected = self.plan(state, target, priorities, self.votes)
        if self.nom_accumulate:
            # Proposals and counters refer to the same pre-update example.
            # Commit every threshold-ready legal single without ranking or
            # testing utility; refresh the forward only for error trackers.
            for j in selected:
                for indices in candidates[j]:
                    self._commit(((j, indices[0]),))
            if selected:
                state = self.forward(x)
        else:
            # Verify each selected neuron before committing; prefer strict gains,
            # but allow equal utility (including coordinated multi-flips).
            rejected = defaultdict(list)
            for j in selected:
                if j not in self.output and j not in self.tap_out:
                    q = signals[j]
                    if not nomination_eligible(state.margins[j], q, self.nom_band) or not self._feasible(state, j, q):
                        continue
                verified = self._verified(state, target, priorities, j, candidates[j])
                best = max(verified, key=lambda v: (v[0], len(v[1]), v[1]))
                if best[0] >= 0:
                    self._commit(best[1])
                    state = best[2]
                else:
                    rejected[self.layer_of[j]].append(best[1])
            # A pair of individually harmful proposals can jointly be neutral or
            # beneficial. Test their union by intervention before committing.
            for group in rejected.values():
                for a, b in combinations(group, 2):
                    edits = a + b
                    after = self.partial(state, edits)
                    if self.utility(after, target, priorities) >= self.utility(state, target, priorities):
                        self._commit(edits)
                        state = after
                        break
        self._refresh_trackers(state, target)

    def _refresh_trackers(self, state, target):
        for o, j in enumerate(self.output):
            wrong = int(state.margins[j] >= 0) != target[o]
            self.trackers[o] = min(8, self.trackers[o] + 1) if wrong else max(0, self.trackers[o] - 1)
        self.steps += 1

    def single_toggle_deltas(self, state, target, priorities):
        """Exact frozen utility deltas for all legal single-weight edits."""
        if self.degree_locked:
            return
        baseline = self.utility(state, target, priorities)
        for j, w in enumerate(self.weights):
            if not self._enabled(j):
                continue
            for i in range(len(w)):
                after = self.partial(state, ((j, i),))
                yield j, i, self.utility(after, target, priorities) - baseline

    def audit(self, examples):
        """Frozen exhaustive single-toggle recall, decomposed by group.

        Each example/edit pair is an opportunity. Count the beneficial edits,
        those nominated, and those that reach selected-neuron verification
        (or unverified threshold commit selection in R2).
        Degree locking disallows single toggles, so has zero legal examples.
        """
        counts = [dict(legal=0, beneficial=0, nominated=0, verified=0) for _ in self.groups]
        for x, target in examples:
            state = self.forward(x)
            priorities = self.priorities
            if self.ebcn:
                from training.bitnative_ebcn import nominate
                edit = nominate(self, state, target)
                candidates = {j: [] for j in range(len(self.cells))}
                selected = []
                if edit is not None:
                    j, i = edit
                    candidates[j] = [(i,)]
                    selected = [j]
            else:
                _, candidates, selected = self.plan(state, target, priorities)
            for j, i, delta in self.single_toggle_deltas(state, target, priorities):
                c = counts[self.layer_of[j]]
                c['legal'] += 1
                if delta > 0:
                    c['beneficial'] += 1
                    if (i,) in candidates[j]:
                        c['nominated'] += 1
                        if j in selected:
                            c['verified'] += 1
        return counts

    def branching(self, examples):
        """Per-output causal-cone branching measured on real examples.

        Inject one rail swap at a time into each nonterminal ancestor. Count
        immediate downstream logical flips inside that output's mask cone.
        Only the inference graph is used; never feed the measurement back.
        """
        cones = []
        for j in self.output:
            cone = {self.arch.inputs + j}
            todo = list(cone)
            while todo:
                node = todo.pop()
                if node >= self.arch.inputs:
                    for src in self.cells[node - self.arch.inputs].sources:
                        if src // 2 not in cone:
                            cone.add(src // 2)
                            todo.append(src // 2)
            cones.append(cone)
        counts = {name: dict(flips=0, interventions=0) for name in self.arch.names}
        for x, _ in examples:
            state = self.forward(x)
            for o, cone in enumerate(cones):
                c = counts[self.arch.names[o]]
                for node in sorted(cone - {self.arch.inputs + self.output[o]}):
                    after = self.partial(state, intervention=node)
                    c['interventions'] += 1
                    c['flips'] += sum(after.activations[self.arch.inputs + j] != state.activations[self.arch.inputs + j]
                                      for j in self.children[node] if self.arch.inputs + j in cone)
        return counts
