"""Exhaustive reachable-state verification for the parity-grid learner.

The oracle enumerates binary row/column assignments with row 0 fixed to 0
(the simultaneous complement does not affect any grid cell). A family of
possible grids is represented by a bitset over those assignments. Committing
one cell is therefore independently modeled as intersection with its bitset.
No union-find operations are used by the oracle.
"""

from collections import Counter, deque
from time import perf_counter

from .parity import ParityLearner


AUDITED_COUNTS = {2: (41, 328), 3: (1035, 18630), 4: (42785, 1369120)}


def _oracle(L):
    """Return the full grid-family bitset and masks for every variable pair."""
    n = 2 * L
    assignments = 1 << (n - 1)
    all_models = (1 << assignments) - 1
    # One bit per assignment. Variable 0 is fixed; other variables range
    # independently, so this counts every distinct parity grid exactly once.
    var_ones = [0] * n
    for assignment in range(assignments):
        for v in range(1, n):
            if (assignment >> (v - 1)) & 1:
                var_ones[v] |= 1 << assignment
    pair_masks = []
    for u in range(n):
        row = []
        for v in range(n):
            one = var_ones[u] ^ var_ones[v]
            row.append((all_models ^ one, one))
        pair_masks.append(row)
    return all_models, pair_masks


def _code_models(code, all_models, pair_masks):
    """Interpret a canonical code as an explicit family of feasible grids."""
    models = all_models
    for v, entry in enumerate(code):
        root, parity = divmod(entry, 2)
        models &= pair_masks[root][v][parity]
    return models


def _raw_state(learner):
    """Snapshot the entire mutable data structure, not its logical code."""
    return (learner.L, tuple(learner.parent), tuple(learner.potential),
            tuple(learner.size))


def _raw_models(learner, all_models, pair_masks):
    """Evaluate the actual forest's edge constraints against the oracle."""
    models = all_models
    for v, parent in enumerate(learner.parent):
        models &= pair_masks[parent][v][learner.potential[v]]
    return models


def verify_exhaustive(L):
    """Enumerate all reachable learner states and exercise every correction.

    State identity is the canonical learner encoding, independently checked
    against the feasible-grid bitset; distinct states must describe distinct
    families. For every state, replay all 2*L**2 possible corrections against
    a fresh copy. Comparing *complete* feasible-family bitsets after every
    accepted correction proves all prior commitments remain satisfied, not
    merely the new one. Rejections must preserve the raw data structure and
    its canonical encoding. Every reached code is also decoded and re-encoded
    and its forced cells compared to the oracle.
    """
    start = perf_counter()
    all_models, pair_masks = _oracle(L)
    initial_learner = ParityLearner(L)
    initial_code = initial_learner.encode()
    initial_models = _code_models(initial_code, all_models, pair_masks)
    models_by_code = {initial_code: initial_models}
    code_by_models = {initial_models: initial_code}
    pending = deque([initial_code])
    errors = Counter()
    first_error = None

    def fail(kind, code, correction=None):
        nonlocal first_error
        errors[kind] += 1
        if first_error is None:
            first_error = {
                "kind": kind,
                "state": list(code),
                "correction": correction,
            }

    if initial_models != all_models or _raw_models(initial_learner, all_models, pair_masks) != all_models:
        fail("initial_state", initial_code)

    transitions = 0
    round_trips = 0
    cells = [(i, j, pair_masks[i][L + j]) for i in range(L) for j in range(L)]
    while pending:
        code = pending.popleft()
        models = models_by_code[code]
        learner = ParityLearner.decode(L, code)
        if learner.encode() != code or _raw_models(learner, all_models, pair_masks) != models:
            fail("encode_decode", code)
        round_trips += 1
        before = _raw_state(learner)

        for i, j, value_masks in cells:
            # Independent prediction check for every possible cell in every
            # state (including states reached only after redundant commits).
            if models & value_masks[0] == 0:
                forced = 1
            elif models & value_masks[1] == 0:
                forced = 0
            else:
                forced = None
            if learner.forced(i, j) != forced:
                fail("forced_prediction", code, (i, j))

            for y, value_mask in enumerate(value_masks):
                transitions += 1
                correction = (i, j, y)
                expected = models & value_mask
                trial = learner.copy()
                trial_before = _raw_state(trial)
                if trial_before != before:
                    fail("copy_state", code, correction)
                accepted = trial.accept(i, j, y)
                if accepted and expected == 0:
                    fail("incompatible_accepted", code, correction)
                if not accepted and expected != 0:
                    fail("compatible_rejected", code, correction)

                if not accepted:
                    if _raw_state(trial) != trial_before or trial.encode() != code:
                        fail("rejection_state_change", code, correction)
                    continue

                new_code = trial.encode()
                actual = models_by_code.get(new_code)
                if actual is None:
                    actual = _code_models(new_code, all_models, pair_masks)
                    models_by_code[new_code] = actual
                    if actual in code_by_models:
                        fail("noncanonical_alias", new_code, correction)
                    else:
                        code_by_models[actual] = new_code
                    pending.append(new_code)
                # Full feasible-set equality verifies both preservation and
                # absence of accidental overconstraint. It also verifies that
                # history-independent encodings agree on every path here.
                raw_models = _raw_models(trial, all_models, pair_masks)
                if raw_models != actual:
                    fail("encoding_semantics", code, correction)
                if raw_models != expected:
                    fail("accepted_family_mismatch", code, correction)

        if _raw_state(learner) != before or learner.encode() != code:
            fail("verification_source_mutated", code)

    return {
        "L": L,
        "states": len(models_by_code),
        "transitions": transitions,
        "errors": sum(errors.values()),
        "encode_decode_checks": round_trips,
        "error_counts": dict(errors),
        "first_error": first_error,
        "runtime_seconds": perf_counter() - start,
    }


def exhaustive_passed(result):
    """Check fixed audited counts, without using them to drive enumeration."""
    expected = AUDITED_COUNTS[result["L"]]
    return (
        (result["states"], result["transitions"]) == expected
        and result["errors"] == 0
        and result["encode_decode_checks"] == result["states"]
    )
