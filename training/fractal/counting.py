"""Exact compatible-family counting and the odd-block majority-anchor bijection."""

from functools import lru_cache
from math import comb
from random import Random


# Fixed audit targets; they are not used by the counting recurrence.
AUDITED_MINIMUM_BITS = {2: 6, 3: 11, 4: 16, 5: 22, 8: 42, 16: 105}
AUDITED_SMALL_COUNTS = {2: 41, 3: 1035, 4: 42785}
ANCHOR_SAMPLE_SEED = 20261209
ANCHOR_SAMPLE_SIZE = 200_000


def ceil_log2(n: int) -> int:
    """The least number of bits needed to distinguish n possibilities."""
    if n < 1:
        raise ValueError("n must be positive")
    return (n - 1).bit_length()


@lru_cache(maxsize=None)
def compatible_family_count(a: int, b: int) -> int:
    """Count logical states of a bipartite parity learner on a rows and b columns.

    A state consists of isolated variables and connected components with at
    least one row and one column. Each component's parity labels are defined
    up to simultaneous XOR by 1. Consider a distinguished row: it is either
    isolated, or in a component of i rows and j columns. Select its other
    i-1 rows and j columns, choose the i+j-1 relative parity labels, and
    recurse on the remaining variables. All arithmetic is exact integer.
    """
    if a < 0 or b < 0:
        raise ValueError("row and column counts must be nonnegative")
    if a == 0 or b == 0:
        return 1
    return compatible_family_count(a - 1, b) + sum(
        comb(a - 1, i - 1)
        * comb(b, j)
        * (1 << (i + j - 1))
        * compatible_family_count(a - i, b - j)
        for i in range(1, a + 1)
        for j in range(1, b + 1)
    )


def complete_learner_bits(L: int) -> int:
    """Minimum fixed-width logical state code for an L by L learner."""
    return ceil_log2(compatible_family_count(L, L))


def counting_results() -> list[dict]:
    """Evaluate the fixed audit targets without substituting expected counts."""
    results = []
    for L, expected_bits in AUDITED_MINIMUM_BITS.items():
        count = compatible_family_count(L, L)
        bits = ceil_log2(count)
        expected_count = AUDITED_SMALL_COUNTS.get(L)
        results.append({
            "L": L,
            "family_count": count,
            "minimum_bits": bits,
            "expected_minimum_bits": expected_bits,
            "expected_family_count": expected_count,
            "passed": bits == expected_bits and (
                expected_count is None or count == expected_count
            ),
        })
    return results


def _validate_width(b: int) -> None:
    if b < 1 or b % 2 == 0:
        raise ValueError("block width must be positive and odd")


def majority_anchor_encode(block: int, b: int) -> tuple[int, int]:
    """Map b bits to (majority bit, b-1 packed contrasts to the center).

    Bit indices increase from the least significant bit. Contrasts retain
    that order, omitting index b//2 (the center).
    """
    _validate_width(b)
    mask = (1 << b) - 1
    if not 0 <= block <= mask:
        raise ValueError("block must fit in b bits")
    center = b // 2
    low_mask = (1 << center) - 1
    center_bit = (block >> center) & 1
    relative = block ^ (mask if center_bit else 0)
    contrasts = (relative & low_mask) | ((relative >> (center + 1)) << center)
    majority = int(block.bit_count() > center)
    return majority, contrasts


def majority_anchor_decode(majority: int, contrasts: int, b: int) -> int:
    """Invert majority_anchor_encode.

    The contrasts specify two complementary blocks. Start with a zero
    center and complement the whole block iff its majority disagrees with
    the encoded majority. Odd b ensures exactly one of the two choices.
    """
    _validate_width(b)
    if majority not in (0, 1) or not 0 <= contrasts < (1 << (b - 1)):
        raise ValueError("invalid majority or contrast bits")
    center = b // 2
    low_mask = (1 << center) - 1
    relative = (contrasts & low_mask) | ((contrasts >> center) << (center + 1))
    if int(relative.bit_count() > center) != majority:
        relative ^= (1 << b) - 1
    return relative


def majority_anchor_results() -> list[dict]:
    """Check all states at b=3 and 9, and 200,000 distinct seeded states at b=25."""
    results = []
    for b in (3, 9, 25):
        exhaustive = b < 25
        population = range(1 << b)
        # sample(range(...)) avoids constructing a 33-million-item population.
        sample = population if exhaustive else Random(ANCHOR_SAMPLE_SEED).sample(
            population, ANCHOR_SAMPLE_SIZE
        )
        errors = 0
        for block in sample:
            majority, contrasts = majority_anchor_encode(block, b)
            decoded = majority_anchor_decode(majority, contrasts, b)
            # Independently check the forward definition, not just that the
            # two functions happen to invert each other.
            bits = [(block >> i) & 1 for i in range(b)]
            center = b // 2
            expected_majority = int(sum(bits) > center)
            others = bits[:center] + bits[center + 1:]
            expected_contrasts = sum(
                (bit ^ bits[center]) << i for i, bit in enumerate(others)
            )
            if (majority, contrasts, decoded) != (
                expected_majority, expected_contrasts, block
            ):
                errors += 1
        results.append({
            "b": b,
            "mode": "exhaustive" if exhaustive else "random_without_replacement",
            "seed": None if exhaustive else ANCHOR_SAMPLE_SEED,
            "samples": len(sample),
            "errors": errors,
            "passed": errors == 0,
        })
    return results
