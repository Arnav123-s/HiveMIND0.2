"""Paired trial protocol and the stress scenarios."""
from dataclasses import dataclass
import numpy as np
from .calibration import BASE, flat_threshold
from .machine import Machine
from .readout import Arm, Scores, predict
from .stream import Stream, Input, Switch, Event


@dataclass(frozen=True)
class Config:
    updates: int = 10_000
    survival_words: int = 200_000
    correlated_words: int = 100
    heldout_per_subtype: int = 24
    cue_probes: int = 256


def survival(stream, n):
    # Plant two actual disjoint words whose CMEM calibration maxima are
    # at the floor. A common correction probe has counts 20 and 16.
    starts = []
    for start in range(5_000_000,5_000_000+64*512,64):
        switches = tuple(Switch.single(w) for w in range(start,start+64))
        if stream.threshold_for(switches,stream.bank) == BASE:
            starts.append(start)
            if len(starts) == 2:
                break
    assert len(starts) == 2
    on = frozenset(w for start,k in zip(starts,(20,16)) for w in range(start,start+k))
    all_wires = frozenset(w for start in starts for w in range(start,start+64))
    correction_probe = Input(42,on,all_wires-on)
    states = {a: (Scores(a), Scores(a)) for a in Arm}
    for arm, (target, rival) in states.items():
        machine = Machine(arm,stream)
        fixture_word(machine,1,starts[1])
        fixture_word(machine,0,starts[0])
        scores = machine.scores(correction_probe)
        target.add(scores[0])
        rival.add(scores[1])
        assert target.score-rival.score == 4
    for bank, probe in stream.independent_counts("survival-unrelated", n):
        maxima = bank.max(axis=1)
        for arm, (_, rival) in states.items():
            thresholds = flat_threshold() if arm == Arm.FLAT else np.maximum(BASE,maxima)
            excess = np.maximum(0,probe[:,0]-thresholds)
            # Reduce all words, including zeros, with the common scorer.
            for e in excess:
                rival.add(int(e))
    return {a.value: {"initial_lead":4, "final_lead":target.score-rival.score,
                      "survived":target.score>rival.score,"words":n}
            for a,(target,rival) in states.items()}


def correlated(stream, n, probes, latent=False):
    rng = stream.rng("correlated-cue")
    # A shared cue occupies two slots (fanout cap exactly 2).
    # The latent variant uses 62 distinct wires per word, all carrying
    # the same bit on cue-bearing inputs; calibration is cue-free.
    cue = 2_000_000
    latent_bits = [rng.random()<.05 for _ in range(probes)]
    seeds = [rng.getrandbits(64) for _ in range(probes)]
    states = {a:[Scores(a) for _ in range(probes)] for a in Arm}
    for i in range(n):
        wires = tuple(range(cue+1+i*62,cue+1+(i+1)*62))
        switches = (Switch.single(cue),)*2 + tuple(map(Switch.single,wires))
        off = frozenset((cue,)+wires) if latent else frozenset({cue})
        bank = tuple(Input(x.seed,off=off) for x in stream.bank)
        if latent:
            # Project each shared-bit input onto this word's distinct wires.
            rows = tuple(Input(seed, frozenset((cue,)+wires) if bit else frozenset({cue}),
                               frozenset() if bit else frozenset(wires))
                         for seed,bit in zip(seeds,latent_bits))
        else:
            rows = tuple(Input(seed,frozenset({cue})) for seed in seeds)
        counts = stream.bank_counts(switches,rows)
        threshold = stream.threshold_for(switches,bank)
        for arm, scores in states.items():
            t = flat_threshold() if arm == Arm.FLAT else threshold
            for score,count in zip(scores,counts):
                score.add(max(0,int(count)-t))
    return {a.value:[x.score for x in scores] for a,scores in states.items()}


def fixture_word(machine, label, start, subtype=0):
    """Place a full word on an input where all its distinct switches fire."""
    wires = tuple(range(start,start+64))
    x = Input(start,frozenset(wires))
    machine.learn(Event(label,subtype,x,tuple(map(Switch.single,wires))),check_miss=False)


COMPOSITION_STARTS = (3_000_000, 3_000_064, 3_000_128)


def composition(stream, probes):
    # Two separately learned weak cues (16 switches each) versus one
    # stronger distractor (18 switches). Probe cues use disjoint wires.
    starts = COMPOSITION_STARTS
    all_wires = frozenset(w for start in starts for w in range(start,start+64))
    rng = stream.rng("composition")
    rows = []
    for i in range(probes):
        on = frozenset(w for start,k in zip(starts,(16,16,18))
                       for w in rng.sample(range(start,start+64),k))
        rows.append((0,0,Input(rng.getrandbits(64),on,all_wires-on)))
    result = {}
    for arm in Arm:
        machine = Machine(arm,stream)
        for label,start in zip((0,0,1),starts):
            fixture_word(machine,label,start)
        result[arm.value] = machine.accuracy(rows)
    return result


def recurrence(stream, gaps=(1,4,16,32,33,64)):
    # Two split pieces of 8 switches recur after gap-1 other class misses.
    # Gap counts distance in the class's miss history, not wall time.
    starts = (4_000_000,4_000_064)
    all_wires = frozenset(w for start in starts for w in range(start,start+64))
    on = frozenset(w for start in starts for w in range(start,start+8))
    x = Input(42,on,all_wires-on)
    blank = Input(43,off=all_wires)
    result = {}
    for gap in gaps:
        by_arm = {}
        for arm in Arm:
            machine = Machine(arm,stream)
            for start in starts:
                fixture_word(machine,0,start)
            machine.learn(Event(0,0,x,()))
            for _ in range(gap-1):
                machine.learn(Event(0,0,blank,()))
            before = machine.consolidations
            machine.learn(Event(0,0,x,()))
            count = machine.consolidations-before
            by_arm[arm.value] = {"consolidated":count,"opportunities":1,"rate":float(count)}
        result[str(gap)] = by_arm
    return result


def run_seed(seed, config):
    stream = Stream(seed)
    learning, correction, unrelated = stream.events(config.updates)
    heldout = stream.heldout(config.heldout_per_subtype)
    subtype = tuple(row for row in heldout if row[:2] == (0,0))
    probes = tuple(row[2] for row in stream.heldout(1, "probes"))
    result = {"seed":seed,"arms":{}}
    for arm, contaminated in [(a,False) for a in Arm]+[(Arm.CMEM,True)]:
        machine = Machine(arm,stream,probes,contaminated)
        for event in learning:
            machine.learn(event)
        for event in correction:
            machine.learn(event,check_miss=False)
        leads = []
        for c,s,x in stream.heldout(1, "probes"):
            scores = machine.scores(x)
            leads.append({"class":c,"subtype":s,"lead":scores[c]-max(v for i,v in enumerate(scores) if i!=c)})
        falls_before_delay = machine.falls
        for event in unrelated:
            machine.learn(event,check_miss=False)
        recall = machine.accuracy(subtype)
        if arm != Arm.FLAT:
            assert machine.falls == 0
        if contaminated:
            result["contamination"]["contaminated"] = recall
            continue
        if arm == Arm.CMEM:
            result["contamination"] = {"clean":recall}
        result["arms"][arm.value] = {
            "accuracy":machine.accuracy(heldout),
            "correction_leads":leads,
            "monotonicity":{"falls":machine.falls,"falls_before_delay":falls_before_delay,
                            "falls_during_delay":machine.falls-falls_before_delay,
                            "append_checks":machine.append_checks,
                            "seal_checks":machine.seal_checks,"inhibitory_falls":machine.inhibitory_falls},
            "fanout":{"attempts":machine.attempts,"refused":machine.refused,
                      "rate":machine.refused/machine.attempts if machine.attempts else 0.0,
                      "positive_proposals":machine.positive_proposals,
                      "proposals_with_refusal":machine.proposals_with_refusal},
            "consolidation":{"misses":machine.miss_count,"consolidations":machine.consolidations,
                             "copied":machine.copied},
            "words":sum(len(ws) for ws in machine.words)}
    result["survival"] = survival(stream,config.survival_words)
    result["correlated"] = correlated(stream,config.correlated_words,config.cue_probes)
    result["latent"] = correlated(stream,config.correlated_words,config.cue_probes,latent=True)
    result["composition"] = composition(stream,config.heldout_per_subtype)
    result["recurrence"] = recurrence(stream)
    return result
