"""Direct GF(2) rank checks for stencil, polynomial and tensor families.

Bit i of an integer vector is coordinate i (row-major for a square grid).
These checks use a separate, least-significant-pivot elimination routine,
independent of the discovery learner and of the expected dimension formulas.
"""

from itertools import combinations
from math import comb, log2
from typing import Iterable


def direct_rank(vectors: Iterable[int]) -> int:
    """Rank of explicit binary vectors using XOR row elimination."""
    pivots: dict[int, int] = {}
    for vector in vectors:
        if vector < 0:
            raise ValueError("vectors must be nonnegative masks")
        while vector:
            pivot = vector & -vector  # least significant nonzero coordinate
            if pivot not in pivots:
                pivots[pivot] = vector
                break
            vector ^= pivots[pivot]
    return len(pivots)


def stencil_constraints(
    L: int, offsets: tuple[tuple[int, int], ...]
) -> tuple[int, ...]:
    """Build every valid translated homogeneous stencil equation."""
    if L < 1 or not offsets:
        raise ValueError("positive grid size and nonempty stencil required")
    if len(set(offsets)) != len(offsets):
        raise ValueError("stencil offsets must be distinct")
    min_row = min(i for i, _ in offsets)
    min_col = min(j for _, j in offsets)
    normalized = tuple((i - min_row, j - min_col) for i, j in offsets)
    h = max(i for i, _ in normalized) + 1
    w = max(j for _, j in normalized) + 1
    if h > L or w > L:
        raise ValueError("stencil does not fit the grid")
    return tuple(
        sum(1 << ((row + i) * L + col + j) for i, j in normalized)
        for row in range(L - h + 1)
        for col in range(L - w + 1)
    )


def _bounding_supports(h: int, w: int) -> Iterable[tuple[tuple[int, int], ...]]:
    """All nonempty subsets whose bounding box is exactly h by w."""
    for mask in range(1, 1 << (h * w)):
        offsets = tuple(divmod(i, w) for i in range(h * w) if mask >> i & 1)
        rows = {row for row, _ in offsets}
        cols = {col for _, col in offsets}
        if {0, h - 1} <= rows and {0, w - 1} <= cols:
            yield offsets


def stencil_checks(L: int = 16) -> list[dict]:
    """Compare direct dimensions to the formula for all supports of each shape."""
    cases = (
        (2, 2, ((0, 0), (0, 1), (1, 0), (1, 1)), 31),
        (2, 3, ((0, 0), (0, 2), (1, 1)), 46),  # Rule 90
        (3, 3, tuple((i, j) for i in range(3) for j in range(3)), 60),
    )
    results = []
    for h, w, representative, fixed_expected in cases:
        constraints = stencil_constraints(L, representative)
        rank = direct_rank(constraints)
        dimension = L * L - rank
        formula = (h + w - 2) * L - (h - 1) * (w - 1)
        # The formula claims dependence on just the bounding box. Check that
        # directly for every such support, not only the representative.
        ranks = [
            direct_rank(stencil_constraints(L, support))
            for support in _bounding_supports(h, w)
        ]
        rank_min, rank_max = min(ranks), max(ranks)
        expected = fixed_expected if L == 16 else formula
        results.append({
            "shape": [h, w],
            "representative_offsets": [list(cell) for cell in representative],
            "constraint_count": len(constraints),
            "rank": rank,
            "dimension": dimension,
            "formula_dimension": formula,
            "expected_dimension": expected,
            "supports_checked": len(ranks),
            "rank_min": rank_min,
            "rank_max": rank_max,
            "passed": dimension == formula == expected
            and rank_min == rank_max == rank,
        })
    return results


def dyadic_monomial_masks(order: int, variables: int = 8) -> tuple[int, ...]:
    """Truth-table vectors for all square-free Boolean monomials up to order.

    For eight variables, coordinate 16*r+c encodes the four binary digits of
    the column c followed by the four binary digits of the row r. A monomial
    is evaluated pointwise as the AND of the selected coordinate-bit masks.
    """
    if not 0 <= order <= variables:
        raise ValueError("order must be between zero and variable count")
    n = 1 << variables
    all_ones = (1 << n) - 1
    coordinates = [
        sum(1 << point for point in range(n) if point >> bit & 1)
        for bit in range(variables)
    ]
    masks = []
    for degree in range(order + 1):
        for indices in combinations(range(variables), degree):
            mask = all_ones
            for i in indices:
                mask &= coordinates[i]
            masks.append(mask)
    return tuple(masks)


def reed_muller_checks() -> list[dict]:
    """Compute RM(2,8) and RM(3,8) dimensions from monomial-vector ranks."""
    results = []
    for order, expected in ((2, 37), (3, 93)):
        masks = dyadic_monomial_masks(order)
        dimension = direct_rank(masks)
        results.append({
            "order": order,
            "variables": 8,
            "monomial_count": len(masks),
            "dimension": dimension,
            "expected_dimension": expected,
            "passed": dimension == expected,
        })
    return results


def parity_tensor_basis(folds: int) -> tuple[int, ...]:
    """Explicit basis vectors for the dyadic tensor product of 2x2 parity.

    The base basis toggles the fourth cell together with one of the first
    three (even parity). Each product with another base vector subdivides
    every coarse cell into a 2x2 block, yielding genuine 2^folds by 2^folds
    row-major vectors, not a rank inferred from multiplying dimensions.
    """
    if folds < 0:
        raise ValueError("folds must be nonnegative")
    local_basis = (0b1001, 0b1010, 0b1100)
    basis = (1,)
    side = 1
    for _ in range(folds):
        fine_side = 2 * side
        products = []
        for coarse in basis:
            for local in local_basis:
                product = 0
                for i in range(side * side):
                    if not coarse >> i & 1:
                        continue
                    row, col = divmod(i, side)
                    for j in range(4):
                        if local >> j & 1:
                            dy, dx = divmod(j, 2)
                            product |= 1 << (
                                (2 * row + dy) * fine_side + 2 * col + dx
                            )
                products.append(product)
        basis = tuple(products)
        side = fine_side
    return basis


def spotcheck_results() -> dict:
    """Return the requested measured quantities and the fixed comparison lines."""
    stencils = stencil_checks()
    reed_muller = reed_muller_checks()
    tensor_basis = parity_tensor_basis(4)
    tensor_rank = direct_rank(tensor_basis)
    tensor_stack = {
        "folds": 4,
        "grid_side": 16,
        "basis_count": len(tensor_basis),
        "dimension": tensor_rank,
        "expected_dimension": 81,
        "passed": tensor_rank == 81,
    }
    value = log2(comb(256, 46))
    binomial = {
        "n": 256,
        "k": 46,
        "value": value,
        "expected": 170.0,
        "tolerance": 0.5,
        "passed": abs(value - 170.0) <= 0.5,
    }
    return {
        "grid_side": 16,
        "stencil_families": stencils,
        "reed_muller": reed_muller,
        "tensor_stack": tensor_stack,
        "log2_binomial": binomial,
        "passed": all(row["passed"] for row in stencils + reed_muller)
        and tensor_stack["passed"] and binomial["passed"],
    }
