"""Independent small exhaustive checks of round-11 history and table fees."""
from random import Random

from training.fractal import round9, round10_allocate, round11_allocate as alloc, round11_codec as codec
from training.fractal.round6_part_b import Option


def option(name, bits, score=5):
    return Option(name, "0" * bits, tuple(range(score)))


def brute(rows, labels, counting, budget, minimum):
    plans = []

    def visit(slot, history, bit, chosen, indices):
        if slot == len(rows):
            score = sum(o.score for o in chosen)
            if score < minimum:
                return
            noisy = sum(label == "noisy_parity" and o.score == 5 for label, o in zip(labels, chosen))
            f3 = any(o.name in ("Frozen3", "CodedFrozen3") for o in chosen)
            f24 = any(o.name in ("Frozen24", "CodedFrozen24") for o in chosen)
            record_bits = sum(o.bits for o in chosen)
            total = record_bits + 15*f3 + 120*f24
            plans.append((-score, -noisy, total, tuple(indices)))
            return
        eligible = labels[slot] == "jagged"
        next_bit = bit << 1 if eligible else bit
        for index, o in enumerate(rows[slot]):
            visit(slot+1, history, next_bit, chosen+[o], indices+[index])
        if eligible and history in counting[slot]:
            visit(slot+1, history | bit, next_bit, chosen+[counting[slot][history]], indices+[len(rows[slot])])

    visit(0, 0, 1, [], [])
    full = 5*len(rows)
    frontier = {s: min((p[2] for p in plans if -p[0] >= s), default=None) for s in range(minimum, full+1)}
    best = min((p for p in plans if p[2] <= budget), default=None)
    exact = min((p for p in plans if -p[0] == full), default=None)
    return frontier, best, exact


def key(result):
    if result["allocation"] is None:
        return None
    return -result["score"], -result["noisy_full"], result["used"], result["choice_indices"]


def test_persistent_history_changes_price_and_is_not_greedy():
    # Pay an extra 2 bits in slot 0 to train counts, then save 50 in slot 1.
    # A naive independent allocator (or greedy update-only-the-cheapest) fails.
    rows = ((option("raw", 10),), (option("raw", 70),))
    labels = ("jagged", "jagged")
    counting = alloc.CountingCandidates((
        {0: option("StreamKT24", 12)},
        {0: option("StreamKT24", 80), 1: option("StreamKT24", 20)}))
    result = alloc.solve(rows, labels, {}, 32, counting=counting, min_score=10)
    assert result["used"] == 32 and result["score"] == 10
    assert result["choice_indices"] == (1, 1)
    assert result["table_bits"] == 0
    assert result["full"]["allocation"] == result["allocation"]


def test_history_and_tables_match_independent_exhaustive_search():
    rng = Random(114)
    labels = ("jagged", "noisy_parity", "jagged", "parity", "jagged")
    tables = {"Frozen3": (15,)*3, "Frozen24": (15,)*24}
    for _ in range(9):
        rows = tuple(tuple(option(name, rng.randint(7, 100), score)
                           for name, score in (("raw",5),("fallback2",3),("Frozen3",5),
                                               ("CodedFrozen24",5),("fallback0",1)))
                     for _ in labels)
        counts = []
        histories = 1
        for label in labels:
            row = {}
            if label == "jagged":
                for h in range(histories):
                    if rng.randrange(5):
                        row[h] = option("StreamKT24", rng.randint(7, 100))
                histories *= 2
            counts.append(row)
        counting = alloc.CountingCandidates(counts)
        for budget in (150, 220, 500):
            frontier, best, exact = brute(rows, labels, counting, budget, 21)
            result = alloc.solve(rows, labels, tables, budget, counting=counting, min_score=21)
            assert result["frontier"] == frontier
            assert key(result) == best
            assert key(result["full"]) == exact


def test_without_counting_matches_round10_including_used_table_fees():
    rows = tuple((option("fallback2", 9, 3), option("raw", 100), option("Frozen3", 24),
                  option("Frozen24", 13)) for _ in range(4))
    labels = ("noisy_parity", "jagged", "parity", "jagged")
    tables = {"Frozen3": (15,)*3, "Frozen24": (15,)*24}
    for budget in (35, 70, 110, 125, 160, 500):
        baseline = round10_allocate.solve(rows, labels, tables, budget)
        result = alloc.solve(rows, labels, tables, budget, min_score=0)
        assert key(result) == key(baseline)
        assert result["frontier"] == baseline["frontier"]
        assert result["full"]["used"] == baseline["frontier"][20]


def test_generated_histories_replay_from_selected_records_and_persist_across_parity():
    fixture = round9.streams()["S1"][:6]
    # 4 jagged, 2 parity. Reconstruct every possible selected prior history
    # using only its previous counting record bits, not the source counts.
    counting = alloc.counting_candidates(fixture)
    states = [codec.fresh_weights()]
    for slot, (label, grid) in enumerate(fixture):
        if label != "jagged":
            assert not counting[slot]
            continue
        advanced = []
        for history, prior in enumerate(states):
            option = counting[slot][history]
            weights = [pair[:] for pair in prior]
            assert codec.decode(option.record, weights=weights) == grid
            expected = codec.best_counting_record(grid, [pair[:] for pair in prior])
            assert option.record == expected
            advanced.append(weights)
        states += advanced
