"""Seeded, finite-feature CFG for the byte-level micro-lab grammar task.

Number and tense specialize the nonterminals (e.g. NP_plural, V_past).
Only the sampled prefix is input to the learner; derivation metadata is for
auditing and evaluation. Free lexical slots are intentionally stochastic.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
import random


NAMES = tuple("amy ben cal dan eve fay gus hal ivy jay kim liz".split())
NOUNS = tuple(zip(
    "cat dog fox bird duck goat cow pig hen rat frog bear wolf seal boy girl kid chef".split(),
    "cats dogs foxes birds ducks goats cows pigs hens rats frogs bears wolves seals boys girls kids chefs".split(),
))
# (plural present, singular present, past); all intransitive.
VERBS = tuple(zip(
    "run walk jump swim sing dance talk laugh rest sleep play wait".split(),
    "runs walks jumps swims sings dances talks laughs rests sleeps plays waits".split(),
    "ran walked jumped swam sang danced talked laughed rested slept played waited".split(),
))
ADJECTIVES = tuple("red blue green small tall young old calm glad shy kind quick".split())
ADVERBS = tuple("slowly softly gladly often daily quietly early neatly".split())
DETERMINERS = (("a", "the", "this", "that"), ("the", "these", "those", "two"))
PREPOSITIONS = tuple("near by past beside behind under".split())
TIME_WORDS = ("today", "yesterday")
COPULAS = (("is", "are"), ("was", "were"))
PATTERNS = ("agreement", "tense", "pp_agreement", "subordinate", "action")
VOCABULARY = frozenset(
    (*NAMES, *(w for pair in NOUNS for w in pair),
     *(w for triple in VERBS for w in triple), *ADJECTIVES, *ADVERBS,
     *(w for group in DETERMINERS for w in group), *PREPOSITIONS,
     *TIME_WORDS, *(w for pair in COPULAS for w in pair), "when")
)
# The existing chassis has 48 byte positions; greedy decoding reserves 14
# steps from prefix + '='. Keep the architecture and decode path unchanged.
MAX_PROMPT_BYTES = 34
HELD_SEED, HELD_N = 777000, 4096


@dataclass(frozen=True)
class Example:
    sentence: tuple[str, ...]
    target_index: int
    pattern: str
    position_type: str
    agreement_critical: bool

    @property
    def prompt(self):
        return " ".join(self.sentence[:self.target_index])

    @property
    def answer(self):
        return self.sentence[self.target_index]

    @property
    def pair(self):
        return self.prompt, self.answer


def _np(rng, number, adjective=True):
    words = [rng.choice(DETERMINERS[number])]
    if adjective:
        # Avoid the English 'a/an' ambiguity (none of the nouns starts with
        # a vowel; only 'old' does among the adjectives).
        words.append(rng.choice(ADJECTIVES if words[0] != "a" else
                                tuple(w for w in ADJECTIVES if w != "old")))
    words.append(rng.choice(NOUNS)[number])
    return words


def _pp(rng):
    return [rng.choice(PREPOSITIONS), *_np(rng, rng.randrange(2), adjective=False)]


def _derive(rng):
    pattern = rng.choice(PATTERNS)
    number = rng.randrange(2)  # 0 singular, 1 plural
    subject = _np(rng, number)
    tense = 0  # present
    if pattern == "action":
        # Distinct frame from the copular productions. Lexical verbs are
        # inflected, but their lemma is free; predict a later lexical slot.
        verb = rng.choice(VERBS)[1 - number]
        words = ["often", *subject, verb, rng.choice(ADVERBS), *_pp(rng)]
        index = 5 if rng.randrange(2) == 0 else 6
        # "often" + three-word NP + verb + adverb + PP
        return Example(tuple(words), index, pattern,
                       "adverb" if index == 5 else "preposition", False)
    if pattern == "agreement":
        prefix = [*subject, rng.choice(ADVERBS)]
    elif pattern == "tense":
        tense = rng.randrange(2)
        prefix = [TIME_WORDS[tense], *subject, rng.choice(ADVERBS)]
    elif pattern == "pp_agreement":
        prefix = [*subject, *_pp(rng)]
    else:
        tense = rng.randrange(2)
        # Subordinate clause with its own singular subject; its finite verb
        # determines the main clause tense, not the main subject number.
        verb = rng.choice(VERBS)[2 if tense else 1]
        prefix = ["when", rng.choice(NAMES), verb + ",", *subject]
    words = [*prefix, COPULAS[tense][number], rng.choice(ADJECTIVES), *_pp(rng)]
    critical = rng.randrange(2) == 0
    return Example(tuple(words), len(prefix) + (not critical), pattern,
                   "copula" if critical else "adjective", critical)


def generate(rng):
    """One fresh derivation; reject overlong prefixes and literal target copies."""
    while True:
        row = _derive(rng)
        if (len(row.prompt) <= MAX_PROMPT_BYTES
                and row.answer not in (w.rstrip(",") for w in row.sentence[:row.target_index])):
            return row


def held_examples(n=HELD_N, seed=HELD_SEED):
    """Independently seeded, internally deduplicated prompt/answer pairs."""
    if n <= 0:
        raise ValueError("grammar held_n must be positive")
    rng = random.Random(seed)
    seen, rows = set(), []
    while len(rows) < n:
        row = generate(rng)
        if row.pair not in seen:
            seen.add(row.pair)
            rows.append(row)
    return rows


def frequency_modes(rows):
    """One context-independent modal word per syntactic target type."""
    counts = defaultdict(Counter)
    for row in rows:
        counts[row.position_type][row.answer] += 1
    return {kind: min(words, key=lambda w: (-words[w], w))
            for kind, words in counts.items()}


def scores(rows, correct, modes):
    if len(rows) != len(correct) or not rows:
        raise ValueError("expected one correctness flag per grammar example")
    critical = [ok for row, ok in zip(rows, correct) if row.agreement_critical]
    baseline_hits = sum(row.answer == modes.get(row.position_type) for row in rows)
    return {
        "overall_em": sum(correct) / len(rows),
        "agreement_critical_em": sum(critical) / len(critical) if critical else None,
        "frequency_baseline": baseline_hits / len(rows),
        "overall_hits": sum(correct),
        "agreement_critical_hits": sum(critical),
        "agreement_critical_n": len(critical),
        "frequency_baseline_hits": baseline_hits,
        "n": len(rows),
        "frequency_modes": modes,
    }


def audit(n=500, seed=777002):
    """Audit raw draws (no dedup), including legitimate free-slot ambiguity."""
    rng = random.Random(seed)
    rows = [generate(rng) for _ in range(n)]
    answers = defaultdict(set)
    critical_answers = defaultdict(set)
    for row in rows:
        answers[row.prompt].add(row.answer)
        if row.agreement_critical:
            critical_answers[row.prompt].add(row.answer)
    return {
        "seed": seed, "n": n, "vocabulary_size": len(VOCABULARY),
        "pattern_counts": dict(Counter(r.pattern for r in rows)),
        "position_type_counts": dict(Counter(r.position_type for r in rows)),
        "agreement_critical_n": sum(r.agreement_critical for r in rows),
        "agreement_critical_share": sum(r.agreement_critical for r in rows) / n,
        "unique_sentences": len({r.sentence for r in rows}),
        "unique_prompts": len(answers),
        "unique_pairs": len({r.pair for r in rows}),
        "prompt_answer_copy_collisions": sum(
            r.answer in (w.rstrip(",") for w in r.sentence[:r.target_index]) for r in rows),
        "conflicting_prompt_count": sum(len(a) > 1 for a in answers.values()),
        "critical_conflicting_prompt_count": sum(len(answers[p]) > 1 for p in critical_answers),
        "max_prompt_bytes": max(len(r.prompt) for r in rows),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(audit(), indent=2, sort_keys=True))
