"""Independent brute-force checks of the shared table accounting and C(s)."""
from itertools import product

import pytest

from training.fractal import round9, round10_allocate
from training.fractal.round6_part_b import Option


def option(name, bits, score):
    return Option(name, "0" * bits, tuple(range(score)))


TABLES = {"Frozen3": (15,) * 3, "Frozen24": (15,) * 24}


def test_frontier_and_tie_break_match_exhaustive_plans():
    rows = (
        (option("fallback0", 10, 1), option("raw", 105, 5),
         option("Frozen3", 79, 5), option("Frozen24", 12, 5)),
        (option("fallback1", 29, 2), option("plaquette", 101, 5),
         option("KT3", 101, 5), option("Frozen3", 92, 5), option("Frozen24", 32, 5)),
        (option("fallback2", 81, 3), option("hybrid", 106, 5),
         option("Frozen3", 80, 5), option("Frozen24", 32, 5)),
        (option("fallback0", 10, 1), option("fallback3", 151, 4), option("raw", 180, 5)),
    )
    labels = ("noisy_parity", "uniform", "noisy_parity", "uniform")
    outcomes = []
    for indices in product(*(range(len(row)) for row in rows)):
        options = tuple(row[index] for row, index in zip(rows, indices))
        names = {o.name for o in options}
        bits = sum(o.bits for o in options)
        shared = sum(5 * len(table) for name, table in TABLES.items() if name in names)
        score = sum(o.score for o in options)
        noisy_full = sum(o.score == 5 and label == "noisy_parity"
                         for o, label in zip(options, labels))
        outcomes.append((-score, -noisy_full, bits + shared, indices))
    expected_frontier = {
        target: min(bits for neg, _, bits, _ in outcomes if -neg >= target)
        for target in range(21)
    }
    # Test every budget in the interesting range and both sides of no-feasibility.
    for budget in (0, 55, 130, 180, 185, 200, 250, 300, 390, 520, 780):
        measured = round10_allocate.solve(rows, labels, TABLES, budget)
        assert measured["frontier"] == expected_frontier
        feasible = [o for o in outcomes if o[2] <= budget]
        if not feasible:
            assert measured["allocation"] is None
        else:
            score, noisy, bits, indices = min(feasible)
            assert (measured["score"], measured["noisy_full"], measured["used"],
                    measured["choice_indices"]) == (-score, -noisy, bits, indices)
            assert measured["allocation"] == tuple(row[i] for row, i in zip(rows, indices))
            assert measured["used"] == measured["record_bits"] + measured["table_bits"]


def test_one_time_charges_and_unused_table_free():
    rows = ((option("raw", 100, 5), option("Frozen3", 90, 5),
             option("Frozen24", 59, 5)),) * 2
    result = round10_allocate.solve(rows, ("uniform",) * 2, TABLES)
    # Neither F3 record wins alone with 15-bit table, but both do.
    assert result["used"] == 195
    assert result["record_bits"] == 180
    assert result["table_bits"] == 15
    assert result["tables_used"] == ("Frozen3",)
    assert result["frontier"][10] == 195
    result = round10_allocate.solve(rows[:1], ("uniform",), TABLES)
    assert result["used"] == 100
    assert result["table_bits"] == 0
    assert result["tables_used"] == ()


def test_baseline_matches_round9_bit_dp_no_tables():
    labels = ("not_noisy", "noisy_parity", "noisy_parity")
    rows = (
        (option("fallback0", 10, 1), option("fallback2", 81, 3), option("raw", 258, 5)),
        (option("fallback0", 10, 1), option("hybrid", 45, 5), option("plaquette", 45, 5)),
        (option("fallback0", 10, 1), option("raw", 235, 5), option("hybrid", 175, 5)),
    )
    for budget in (30, 65, 100, 140, 200, 300, 450, 500):
        measured = round10_allocate.solve(rows, labels, {}, budget)
        assert measured["allocation"] == round9.allocate(rows, labels, budget)
        assert measured["table_bits"] == 0


def test_reject_missing_table_or_invalid_quantized_entry():
    rows = ((option("Frozen3", 20, 5),),)
    with pytest.raises(ValueError):
        round10_allocate.solve(rows, ("any",), {})
    for table in ((1, 2), (1, 2, 32), (1, -1, 2)):
        with pytest.raises(ValueError):
            round10_allocate.solve(rows, ("any",), {"Frozen3": table})


def test_both_tables_can_be_needed_and_are_charged_once_each():
    a = (option("raw", 250, 5), option("Frozen3", 50, 5),
         option("Frozen24", 250, 5))
    b = (option("raw", 250, 5), option("Frozen3", 250, 5),
         option("Frozen24", 20, 5))
    rows = (a, a, b, b)
    result = round10_allocate.solve(rows, ("uniform",) * len(rows), TABLES)
    assert result["tables_used"] == ("Frozen3", "Frozen24")
    assert result["table_bits"] == 135
    assert result["record_bits"] == 140
    assert result["frontier"][20] == result["used"] == 275
