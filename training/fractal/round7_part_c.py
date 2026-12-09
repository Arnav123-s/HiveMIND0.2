"""Round 7C: locate the mixed-difference seam between two parity rules."""
from __future__ import annotations

from random import Random

from . import round2_sieve as repo
from . import round7_codec as codec

SIDE = 32
SEAM_ROW = SIDE // 2
SEAM_SEED = 20261217
PATTERNS = 16


def parity_pairs(seed: int = SEAM_SEED, patterns: int = PATTERNS):
    """Independent generator draws, without rejecting a coincident column rule."""
    if patterns < 1:
        raise ValueError("need at least one seam pattern")
    rng = Random(seed)
    return tuple(
        (repo.parity_grid(rng, SIDE), repo.parity_grid(rng, SIDE))
        for _ in range(patterns)
    )


def measure_pair(top, bottom) -> dict:
    """Splice two parity grids at row 16; compare to the matched top rule.

    A D coordinate (i, j) refers to the lower-right cell of its plaquette,
    so the crossing band is row 16 (between grid rows 15 and 16).
    """
    for grid in (top, bottom):
        if (len(grid) != SIDE or any(len(r) != SIDE for r in grid)
                or any(x not in (0, 1) for r in grid for x in r)):
            raise ValueError("expected a 32x32 binary parity grid")
        if not repo.independent_parity(grid):
            raise ValueError("expected one parity rule per half")
    top, bottom = tuple(map(tuple, top)), tuple(map(tuple, bottom))
    mixed = top[:SEAM_ROW] + bottom[SEAM_ROW:]
    record, _boundary, positions = codec.verified_plaquette(mixed)
    control_record, _control_boundary, control_positions = codec.verified_plaquette(top)
    if control_positions:
        raise AssertionError("single-rule control has a nonzero plaquette")

    # For a parity grid, the row-generator bit cancels from a horizontal
    # difference. Only the difference of the two column-difference rules
    # can contribute to D at a crossing; every other D must be zero.
    expected_positions = tuple(
        (SEAM_ROW - 1) * (SIDE - 1) + j - 1
        for j in range(1, SIDE)
        if (top[SEAM_ROW - 1][j] ^ top[SEAM_ROW - 1][j - 1]
            ^ bottom[SEAM_ROW][j] ^ bottom[SEAM_ROW][j - 1])
    )
    if positions != expected_positions:
        raise AssertionError("observed defects differ from the seam identity")
    rows = [0] * (SIDE - 1)
    for p in positions:
        rows[p // (SIDE - 1)] += 1
    return {
        "D_ones": len(positions),
        "D_rows": rows,
        "plaquette_bits": len(record),
        "single_rule_bits": len(control_record),
        "single_rule_D_ones": len(control_positions),
    }


def run_part_c(seed: int = SEAM_SEED, patterns: int = PATTERNS) -> dict:
    allocation = [
        {"index": i, **measure_pair(top, bottom)}
        for i, (top, bottom) in enumerate(parity_pairs(seed, patterns))
    ]
    row_totals = [sum(item["D_rows"][i] for item in allocation) for i in range(SIDE - 1)]
    total_D = sum(row_totals)
    on_seam = row_totals[SEAM_ROW - 1]
    total_mixed_bits = sum(p["plaquette_bits"] for p in allocation)
    total_single_bits = sum(p["single_rule_bits"] for p in allocation)
    return {
        "size": SIDE,
        "seed": seed,
        "patterns": patterns,
        "seam_row": SEAM_ROW,
        "generator": (
            "For each pattern draw two independent 32x32 parity grids using "
            "round2_sieve.parity_grid; retain rows 0..15 of the first and rows "
            "16..31 of the second. The matched single-rule control retains all "
            "rows of the first draw. No rejection or conditioning on the resulting D."
        ),
        "D_row_indices": list(range(1, SIDE)),
        "D_row_totals": row_totals,
        "D_row_means": [n / patterns for n in row_totals],
        "D_values": [p["D_ones"] for p in allocation],
        "D_total": total_D,
        "D_on_seam": on_seam,
        "D_off_seam": total_D - on_seam,
        "seam_fraction": on_seam / total_D if total_D else None,
        "mean_D": total_D / patterns,
        "mean_plaquette_bits": total_mixed_bits / patterns,
        "mean_single_rule_bits": total_single_bits / patterns,
        "total_plaquette_bits": total_mixed_bits,
        "total_single_rule_bits": total_single_bits,
        # Each row above was produced only after verified_plaquette checked
        # exact raw reconstruction and every aligned count for both records.
        "round_trip_exact": len(allocation),
        "round_trip_candidates": patterns,
        "single_rule_round_trip_exact": len(allocation),
        "single_rule_round_trip_candidates": patterns,
        "allocation": allocation,
    }
