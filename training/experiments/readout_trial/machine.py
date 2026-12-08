"""Append-only words, placement, consolidation and probe observer."""
from collections import Counter, deque
from dataclasses import dataclass
from functools import cmp_to_key
from .calibration import BASE, CAPACITY, contaminate, flat_threshold
from .readout import Arm, Scores, predict
from .stream import CLASSES


class Word:
    def __init__(self, label, inhibitory, subtype):
        self.label, self.inhibitory, self.subtype = label, inhibitory, subtype
        self._switches = []
        self._threshold = None
        self._fanout = Counter()

    @property
    def switches(self):
        return tuple(self._switches)

    @property
    def threshold(self):
        return self._threshold

    @property
    def sealed(self):
        return self.threshold is not None

    def accepts(self, switch):
        return all(self._fanout[w] < 2 for w in switch.wires)

    def append(self, switch):
        if self.sealed or len(self._switches) == CAPACITY:
            raise ValueError("cannot append to a full word")
        self._switches.append(switch)
        self._fanout.update(switch.wires)

    def seal(self, threshold):
        if self.sealed or len(self._switches) != CAPACITY:
            raise ValueError("seal exactly once at capacity")
        self._threshold = threshold

    def mask(self, x):
        return sum(1 << i for i, switch in enumerate(self._switches) if switch.fires(x))

    def excess(self, x, provisional=None):
        threshold = self.threshold if self.sealed else provisional
        return max(0, self.mask(x).bit_count()-threshold) if threshold is not None else 0


def choose_word(words, x, switch, hits=None):
    """Half-hit gate, fanout refusal, exact rational ordering; oldest wins ties."""
    eligible = []
    for word in words:
        size = len(word._switches)
        if word.sealed or size == CAPACITY:
            continue
        n = word.mask(x).bit_count() if hits is None else hits[word]
        if 2*n >= size:
            eligible.append((word,n,size))
    def compare(left,right):
        # Negative means left ranks first; stable sort keeps the oldest tie.
        return right[1]*(left[2]+4)-left[1]*(right[2]+4)
    eligible.sort(key=cmp_to_key(compare))
    refused = 0
    for word, _, _ in eligible:
        if word.accepts(switch):
            return word,refused+1,refused
        refused += 1
    return None,refused,refused


@dataclass(frozen=True)
class Miss:
    x: object
    masks: dict


def consolidate(words, x, buffered):
    """Copy the union of intersections meeting the five-switch gate."""
    result, seen, fanout = [], set(), Counter()
    for index, word in enumerate(words):
        if not word.sealed:
            continue
        current = word.mask(x)
        matches = 0
        for past in buffered:
            shared = current & past.masks.get(index, 0)
            if shared.bit_count() >= 5:
                matches |= shared
        for i, switch in enumerate(word._switches):
            if matches & (1 << i) and switch not in seen and all(fanout[w] < 2 for w in switch.wires):
                result.append(switch)
                seen.add(switch)
                fanout.update(switch.wires)
                if len(result) == 48:
                    return tuple(result)
    return tuple(result)


class Machine:
    def __init__(self, arm, stream, probes=(), contaminated=False):
        self.arm, self.stream, self.contaminated = arm, stream, contaminated
        self.words = [[] for _ in range(CLASSES)]
        self.open = {(c,i): [] for c in range(CLASSES) for i in (False,True)}
        self.misses = [deque(maxlen=32) for _ in range(CLASSES)]
        self.probes = tuple(probes)
        self.probe_scores = [[Scores(arm) for _ in range(CLASSES)] for _ in self.probes]
        self._open_probe_counts = {}
        self.inhibitory_falls = 0
        self.append_checks = self.seal_checks = self.falls = 0
        self.attempts = self.refused = self.miss_count = self.consolidations = 0
        self.copied = 0
        self.positive_proposals = self.proposals_with_refusal = 0

    def scores(self, x):
        result = []
        for words in self.words:
            state = Scores(self.arm)
            for word in words:
                if word.sealed or self.arm == Arm.FLAT:
                    state.add(word.excess(x, BASE), word.inhibitory)
            result.append(state.score)
        return result

    def accuracy(self, rows):
        # Batch exact wire evaluation on held-out inputs, one word at a time.
        xs = tuple(x for _, _, x in rows)
        states = [[Scores(self.arm) for _ in range(CLASSES)] for _ in xs]
        for c, words in enumerate(self.words):
            for word in words:
                if word.sealed or self.arm == Arm.FLAT:
                    threshold = word.threshold if word.sealed else BASE
                    counts = self.stream.bank_counts(word.switches, xs)
                    for state, count in zip(states, counts):
                        state[c].add(max(0, int(count)-threshold), word.inhibitory)
        return sum(predict([s.score for s in state]) == c
                   for state, (c, _, _) in zip(states, rows))/len(rows)

    def _new(self, event):
        word = Word(event.label,event.inhibitory,event.subtype)
        self.words[event.label].append(word)
        self.open[event.label,event.inhibitory].append(word)
        if self.arm == Arm.FLAT:
            self._open_probe_counts[word] = [0]*len(self.probes)
        return word

    def _threshold(self, word):
        if self.arm == Arm.FLAT:
            return flat_threshold()
        bank = self.stream.bank
        if self.contaminated and (word.label,word.subtype) == (0,0) and not word.inhibitory:
            positives = self.stream.calibration_positives(word.label, word.subtype)
            bank = contaminate(bank, positives, self.stream.rng(f"contamination:{word.label}:{word.subtype}:{self.words[word.label].index(word)}"))
        return int(self.stream.threshold_for(word.switches, bank))

    def _append(self, word, switch):
        # Re-score the fixed probes incrementally. Every other class/word is
        # unchanged. FLAT exposes open words at the base threshold; CMEM
        # variants publish a word only after its threshold has frozen.
        word.append(switch)
        for i, (probe, states) in enumerate(zip(self.probes, self.probe_scores)):
            state = states[word.label]
            before = state.score
            if self.arm == Arm.FLAT:
                counts = self._open_probe_counts[word]
                old = counts[i]
                counts[i] += switch.fires(probe)
                delta = max(0, counts[i]-BASE)-max(0, old-BASE)
                state.add(delta, word.inhibitory)
            if not word.inhibitory:
                self.append_checks += 1
                self.falls += state.score < before
        if len(word._switches) == CAPACITY:
            word.seal(self._threshold(word))
            self.open[word.label,word.inhibitory].remove(word)
            for i, (probe, states) in enumerate(zip(self.probes, self.probe_scores)):
                state = states[word.label]
                before = state.score
                if self.arm == Arm.FLAT:
                    count = self._open_probe_counts[word][i]
                    delta = max(0,count-word.threshold)-max(0,count-BASE)
                    side = state.inhibitory if word.inhibitory else state.affirmative
                    side.total += delta
                else:
                    state.add(word.excess(probe), word.inhibitory)
                if word.inhibitory:
                    self.inhibitory_falls += state.score < before
                else:
                    self.falls += state.score < before
                self.seal_checks += 1
            self._open_probe_counts.pop(word,None)

    def learn(self, event, check_miss=True):
        c, x = event.label, event.x
        open_words = self.open[c,event.inhibitory]
        fresh = None
        positive = event.subtype >= 0 and not event.inhibitory
        if positive and check_miss and predict(self.scores(x)) != c:
            self.miss_count += 1
            if self.arm != Arm.FLAT:
                copies = consolidate(self.words[c], x, self.misses[c])
                if copies:
                    self.consolidations += 1
                    self.copied += len(copies)
                    fresh = self._new(event)
                    for switch in copies:
                        self._append(fresh, switch)
                self.misses[c].append(Miss(x,{i: w.mask(x) for i,w in enumerate(self.words[c])
                                              if w.sealed}))
        hits = {w: w.mask(x).bit_count() for w in open_words}
        for switch in event.switches:
            if positive:
                self.positive_proposals += 1
            if self.arm == Arm.FLAT:
                word = open_words[0] if open_words else None
            else:
                word, attempts, refused = choose_word(open_words,x,switch,hits)
                if positive:
                    self.attempts += attempts
                    self.refused += refused
                    self.proposals_with_refusal += bool(refused)
            if word is None:
                word = self._new(event)
                hits[word] = 0
            self._append(word,switch)
            hits[word] += switch.fires(x)
