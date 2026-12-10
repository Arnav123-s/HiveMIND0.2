"""Exact finite-array checks of the GF(2) plaquette transform and its square.

The boundary bits are placed back at their own coordinates: the anchor at
(0, 0), horizontal differences in row 0, and vertical differences in column
0. This makes P an endomorphism on L x L arrays, not a differently ordered
serialization of the boundary and interior.
"""
from __future__ import annotations

from random import Random

from . import round6_part_b


GRID = tuple[tuple[int, ...], ...]
RANDOM_ARRAYS_PER_SIDE = 128
SQUARE_SEED = 20261210


def plaquette_transform(cells, span: int = 1) -> GRID:
    """Horizontal then vertical XOR differences at lag span, zero-padded.

    For span=1 this is exactly P. No wrap or periodic boundary is used.
    The two passes make this explicitly linear over GF(2).
    """
    side = len(cells)
    if not side or any(len(row) != side or any(b not in (0, 1) for b in row) for row in cells):
        raise ValueError("expected a nonempty square binary array")
    if not isinstance(span, int) or span < 1:
        raise ValueError("span must be a positive integer")
    horizontal = tuple(
        tuple(int(row[j]) ^ (int(row[j - span]) if j >= span else 0) for j in range(side))
        for row in cells
    )
    return tuple(
        tuple(horizontal[i][j] ^ (horizontal[i - span][j] if i >= span else 0) for j in range(side))
        for i in range(side)
    )


def span_two_field(cells) -> GRID:
    """Independent four-corner formula with out-of-bounds cells equal to zero.

    In rows i<2 and columns j<2 the missing corners vanish. Thus the top
    left 2-by-2 is unchanged, the top two rows to its right are lag-two
    horizontal differences and the left two columns below it are lag-two
    vertical differences. Only i,j >= 2 have all four source corners.
    """
    side = len(cells)

    def value(i, j):
        return int(cells[i][j]) if i >= 0 and j >= 0 else 0

    return tuple(
        tuple(value(i, j) ^ value(i - 2, j) ^ value(i, j - 2) ^ value(i - 2, j - 2)
              for j in range(side))
        for i in range(side)
    )


def _mixed_boundary_span_two(cells) -> GRID:
    """Alternative ambiguous convention: retain lag-one on the two-cell rim."""
    first = plaquette_transform(cells)
    second = span_two_field(cells)
    return tuple(
        tuple(first[i][j] if i < 2 or j < 2 else second[i][j] for j in range(len(cells)))
        for i in range(len(cells))
    )


def _basis(side: int, index: int) -> GRID:
    return tuple(tuple(int(i * side + j == index) for j in range(side)) for i in range(side))


def _ones(grid) -> list[list[int]]:
    return [[i, j] for i, row in enumerate(grid) for j, bit in enumerate(row) if bit]


def _rows(grid) -> list[str]:
    return ["".join(map(str, row)) for row in grid]


def _repo_representation(field) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Convert a field to round 6B's (boundary bits, sorted interior ones)."""
    side = len(field)
    boundary = tuple(field[0]) + tuple(field[i][0] for i in range(1, side))
    interior = tuple(
        (i - 1) * (side - 1) + j - 1
        for i in range(1, side) for j in range(1, side) if field[i][j]
    )
    return boundary, interior



def check_convention_discriminator() -> dict:
    """Literally iterate P on E_11 at L=4 using both index conventions.

    The separately proposed E_11+E_34+E_43 is not an array in zero-based
    indexing. In one-based indexing it is a well-defined but unequal array.
    Both powers are evaluated rather than deduced from the order check.
    """
    side = 4
    cases = {}
    for base in (0, 1):
        anchor = 1 - base
        original = _basis(side, anchor * side + anchor)
        candidate_terms = [[1, 1], [3, 4], [4, 3]]
        invalid = [[i, j] for i, j in candidate_terms
                   if not (base <= i < side + base and base <= j < side + base)]
        candidate = None if invalid else tuple(
            tuple(int([i + base, j + base] in candidate_terms) for j in range(side))
            for i in range(side)
        )
        field = original
        powers = {}
        for step in range(1, 9):
            field = plaquette_transform(field)
            if step in (4, 8):
                powers[str(step)] = {
                    "output_rows": _rows(field),
                    "output_ones_zero_based": _ones(field),
                    "output_ones_in_stated_indexing": [[i + base, j + base] for i, j in _ones(field)],
                    "equals_input": field == original,
                    "equals_candidate": None if candidate is None else field == candidate,
                    "candidate_differing_cells_zero_based": None if candidate is None else [
                        [i, j] for i in range(side) for j in range(side) if field[i][j] != candidate[i][j]
                    ],
                }
        cases["zero_based" if base == 0 else "one_based"] = {
            "index_base": base,
            "input_rows": _rows(original),
            "input_ones_zero_based": _ones(original),
            "input_ones_in_stated_indexing": [[1, 1]],
            "candidate_terms_in_stated_indexing": candidate_terms,
            "invalid_candidate_terms": invalid,
            "candidate_rows": None if candidate is None else _rows(candidate),
            "candidate_ones_zero_based": None if candidate is None else _ones(candidate),
            "candidate_is_defined": candidate is not None,
            "powers": powers,
        }
    return {
        "L": side,
        "method": "Two independent literal eight-step P compositions on E_11 using the respective index conventions; record the fourth and eighth iterates. Row strings and zero-based supports fully specify each array.",
        "P_applications": 16,
        "coordinate_note": "The brief uses zero-based indexing (primary), so E_34 and E_43 lie outside L=4. If the candidate uses one-based indexing instead, E_11 is the top-left array cell and E_34, E_43 are the zero-based cells (2,3), (3,2).",
        "zero_based": cases["zero_based"],
        "one_based": cases["one_based"],
    }

def check_order() -> dict:
    """Enumerate every standard basis vector at every relevant power of 2."""
    by_l = {}
    for side in range(2, 17):
        target = 1 << (side - 1).bit_length()
        powers = [1 << k for k in range(target.bit_length())]
        records = {
            power: {
                "power": power,
                "expected_identity": power == target,
                "basis_vectors_checked": side * side,
                "nonidentity_basis_count": 0,
                "first_nonidentity_witness": None,
                "unexpected_nonidentity_witnesses": [],
            }
            for power in powers
        }
        repo_mismatches = []
        for index in range(side * side):
            original = _basis(side, index)
            field = original
            # Compose P literally power times, not by using the span-power
            # formula we are verifying. Reuse preceding iterates as we go.
            for step in range(1, target + 1):
                field = plaquette_transform(field)
                if side == round6_part_b.SIDE and step == 1:
                    actual = _repo_representation(field)
                    expected = round6_part_b.transform(original)
                    if actual != expected:
                        repo_mismatches.append({
                            "input_ones": _ones(original),
                            "actual_boundary": list(actual[0]),
                            "actual_interior_ones": list(actual[1]),
                            "repo_boundary": list(expected[0]),
                            "repo_interior_ones": list(expected[1]),
                        })
                if step not in records or field == original:
                    continue
                record = records[step]
                record["nonidentity_basis_count"] += 1
                witness = {"input_ones": _ones(original), "output_ones": _ones(field)}
                if record["first_nonidentity_witness"] is None:
                    record["first_nonidentity_witness"] = witness
                if step == target:
                    # Store every unexpected nonidentity basis vector, not
                    # just the first; supports specify the entire arrays.
                    record["unexpected_nonidentity_witnesses"].append(witness)

        for record in records.values():
            record["is_identity"] = record["nonidentity_basis_count"] == 0
            record["passed"] = record["is_identity"] == record["expected_identity"]
        tested = list(records.values())
        observed = next((row["power"] for row in tested if row["is_identity"]), None)
        mismatch_count = sum(not row["passed"] for row in tested) + len(repo_mismatches)
        by_l[str(side)] = {
            "target_order": target,
            "basis_vectors": side * side,
            "P_applications": target * side * side,
            "tested_powers": tested,
            "observed_order": observed,
            "repo_crosscheck": {
                "basis_vectors_checked": side * side,
                "mismatch_count": len(repo_mismatches),
                "mismatches": repo_mismatches,
            } if side == round6_part_b.SIDE else None,
            "mismatch_count": mismatch_count,
            "passed": mismatch_count == 0,
        }
    return {
        "method": "Exact enumeration of all L^2 one-hot arrays and literal repeated P. P is GF(2)-linear, so identity on this basis implies identity on all 2^(L^2) arrays. If a power of two is the identity, the order divides it; ruling out smaller powers of two establishes the order.",
        "coordinate_convention": "zero-based row, column; one-valued supports completely specify arrays",
        "mismatch_count_definition": "number of power-level identity contradictions plus count of mismatching round-6B basis crosschecks",
        "total_basis_vectors": sum(row["basis_vectors"] for row in by_l.values()),
        "total_basis_power_comparisons": sum(row["basis_vectors"] * len(row["tested_powers"]) for row in by_l.values()),
        "total_P_applications": sum(row["P_applications"] for row in by_l.values()),
        "convention_discriminator": check_convention_discriminator(),
        "mismatch_count": sum(row["mismatch_count"] for row in by_l.values()),
        "passed": all(row["passed"] for row in by_l.values()),
        "by_L": by_l,
    }


def _square_mismatch(original, actual, expected, index: int) -> dict:
    return {
        "index": index,
        "input_rows": _rows(original),
        "P_squared_rows": _rows(actual),
        "span_two_rows": _rows(expected),
        "differing_cells": [
            [i, j] for i, row in enumerate(actual) for j, bit in enumerate(row) if bit != expected[i][j]
        ],
    }


def check_squared() -> dict:
    """Compare two literal P applications against an independent lag-2 rule."""
    by_l = {}
    for side in (4, 8, 16):
        seed = SQUARE_SEED + side
        rng = Random(seed)
        basis_mismatches = []
        random_mismatches = []
        alternate_random_disagreements = []
        alternate_basis_disagreements = []
        alternate_witness = None
        for source, count, mismatches in (
            ("basis", side * side, basis_mismatches),
            ("random", RANDOM_ARRAYS_PER_SIDE, random_mismatches),
        ):
            for index in range(count):
                original = _basis(side, index) if source == "basis" else tuple(
                    tuple(rng.getrandbits(1) for _ in range(side)) for _ in range(side)
                )
                actual = plaquette_transform(plaquette_transform(original))
                expected = span_two_field(original)
                if actual != expected:
                    mismatches.append(_square_mismatch(original, actual, expected, index))
                alternate = _mixed_boundary_span_two(original)
                if actual != alternate:
                    record = {"source": source, **_square_mismatch(original, actual, alternate, index)}
                    record["mixed_boundary_rows"] = record.pop("span_two_rows")
                    if source == "basis":
                        alternate_basis_disagreements.append(record)
                    else:
                        alternate_random_disagreements.append(record)
                    if alternate_witness is None:
                        alternate_witness = record
        mismatch_count = len(basis_mismatches) + len(random_mismatches)
        by_l[str(side)] = {
            "seed": seed,
            "basis_vectors": side * side,
            "random_arrays": RANDOM_ARRAYS_PER_SIDE,
            "basis_mismatch_count": len(basis_mismatches),
            "random_mismatch_count": len(random_mismatches),
            "basis_mismatches": basis_mismatches,
            "random_mismatches": random_mismatches,
            "mismatch_count": mismatch_count,
            "alternative_mixed_boundary": {
                "basis_disagreements": len(alternate_basis_disagreements),
                "random_disagreements": len(alternate_random_disagreements),
                "basis_disagreement_records": alternate_basis_disagreements,
                "random_disagreement_records": alternate_random_disagreements,
                "first_disagreement": alternate_witness,
            },
            "passed": mismatch_count == 0,
        }
    return {
        "span_two_rule": "S2[i,j] = X[i,j] XOR X[i-2,j] XOR X[i,j-2] XOR X[i-2,j-2]; any negative index gives zero, never wrapping. Top-left 2x2 is unchanged; top two rows and left two columns outside that corner use lag-two one-axis differences.",
        "method": "Compare literal P(P(X)) to an independently coded four-corner S2 for every basis vector and seeded random arrays. Both maps are linear, so the basis comparisons establish equality for all arrays at these sizes.",
        "random_generation": "Python random.Random(seed).getrandbits(1) per cell, row-major; independent generator per L",
        "ambiguity": "Span 2 needs a two-cell top/left boundary. Keeping lag-one values on that rim while applying span-two interior corners is a different rule; all of its disagreement records are reported separately, not counted as mismatches against the chosen zero-padding convention. Retaining lag-one only on row 0/column 0 and using zero padding for the remaining rim is yet another convention, not equal to P^2 (e.g. the same anchor witness differs at (0,1)). A periodic or clipped-without-padding convention would also change the boundary or output shape.",
        "total_basis_vectors": sum(row["basis_vectors"] for row in by_l.values()),
        "total_random_arrays": sum(row["random_arrays"] for row in by_l.values()),
        "mismatch_count": sum(row["mismatch_count"] for row in by_l.values()),
        "passed": all(row["passed"] for row in by_l.values()),
        "by_L": by_l,
    }
