"""Round 7B — rough random-walk geometry, uniform bit flips, and cost crossover.

All plaquette candidates must decode exactly, whether or not the budget DP
chooses them. A fallback, by contrast, stores exact complete count levels,
not guessed fine cells. The 81-bit comparison is to its Scale-2 record.
"""
from __future__ import annotations

from collections import defaultdict
from random import Random
from statistics import mean

from . import round2_sieve as repo
from . import round7_codec as codec

SIDE = 16
BUDGET = 2560
WALK_SEED = 20261215
FLIP_SEED = 20261216
WALK_STEPS = SIDE * SIDE
MAX_BRUSH_RADIUS = 5
ROUGHNESS_LEVELS = tuple(range(MAX_BRUSH_RADIUS + 1))
FLIP_PERCENTS = (1, 2, 5)
AUXILIARY_FLIP_COUNTS = (0, 1, 2)
_CARDINAL = ((-1, 0), (1, 0), (0, -1), (0, 1))


def walk_paths(seed: int = WALK_SEED):
    """One independent seeded cardinal walk per clumped slot, shared by all levels."""
    rng = Random(seed)
    paths = []
    for _ in range(16):
        i, j = rng.randrange(SIDE), rng.randrange(SIDE)
        path = [(i, j)]
        for _ in range(WALK_STEPS):
            di, dj = rng.choice(_CARDINAL)
            i = max(0, min(SIDE - 1, i + di))
            j = max(0, min(SIDE - 1, j + dj))
            path.append((i, j))
        paths.append(tuple(path))
    return tuple(paths)


def walk_blob(path, roughness: int):
    """Fill a clipped square brush at each visited cell of the walk.

    Roughness 0 uses radius 5 (a thick, smoother mask); roughness 5
    uses radius 0 (the thin, potentially perforated trace). Intermediate
    masks are nested. Occupancy is measured, not held constant.
    """
    if roughness not in ROUGHNESS_LEVELS:
        raise ValueError("invalid roughness")
    radius = MAX_BRUSH_RADIUS - roughness
    grid = [[0] * SIDE for _ in range(SIDE)]
    for i, j in path:
        for a in range(max(0, i - radius), min(SIDE, i + radius + 1)):
            for b in range(max(0, j - radius), min(SIDE, j + radius + 1)):
                grid[a][b] = 1
    return tuple(map(tuple, grid))


def _hole_count(grid) -> int:
    """Count 4-connected zero components not connected to the grid boundary."""
    unvisited = {(i, j) for i in range(SIDE) for j in range(SIDE) if not grid[i][j]}
    holes = 0
    while unvisited:
        point = unvisited.pop()
        stack = [point]
        touches_boundary = False
        while stack:
            i, j = stack.pop()
            touches_boundary |= i in (0, SIDE - 1) or j in (0, SIDE - 1)
            for di, dj in _CARDINAL:
                child = i + di, j + dj
                if child in unvisited:
                    unvisited.remove(child)
                    stack.append(child)
        holes += not touches_boundary
    return holes


def run_b1() -> dict:
    """Substitute the same seeded walk paths at six roughnesses in the standard stream."""
    standard = repo.generate_stream()
    paths = walk_paths()
    levels = []
    for roughness in ROUGHNESS_LEVELS:
        path_iter = iter(paths)
        stream = [
            (label, grid) if label == "parity" else ("jagged", walk_blob(next(path_iter), roughness))
            for label, grid in standard
        ]
        jagged = [grid for label, grid in stream if label == "jagged"]
        occupancies = [sum(map(sum, grid)) / (SIDE * SIDE) for grid in jagged]
        hole_counts = [_hole_count(grid) for grid in jagged]
        measurement = codec.measure_stream(stream, SIDE, BUDGET)
        levels.append({
            "roughness": roughness,
            "brush_radius": MAX_BRUSH_RADIUS - roughness,
            "mean_occupancy": mean(occupancies),
            "occupancies": occupancies,
            "mean_holes": mean(hole_counts),
            "hole_counts": hole_counts,
            **measurement,
        })
    return {
        "seed": WALK_SEED,
        "standard_stream_seed": repo.STREAM_SEED,
        "walk_steps": WALK_STEPS,
        "generator": (
            "For each of the 16 standard clumped slots in arrival order, start a walk at a "
            "uniform random cell. Take 256 uniformly selected cardinal unit steps, clamping "
            "coordinates at the grid boundary (an outward step stays at its edge cell). Fill "
            "the union of all clipped square brushes of Chebyshev radius (5 - roughness) "
            "centered at the start and every visited cell. Reuse identical paths at every "
            "roughness, preserve the 16 standard parity grids and their slots, and use the "
            "whole-stream DP. Roughness 0 means a thick smooth mask; 5 is the unthickened, "
            "sponge-like walk trace. All masks are 4-connected; coverage changes with radius. "
            "Hole counts measure 4-connected zero components that never touch the grid edge."
        ),
        "roughness_levels": levels,
    }


def _flip_count(percent: int) -> int:
    """Round exact requested percentages to the nearest cell, half upward."""
    return (percent * SIDE * SIDE + 50) // 100


def _flip_grid(grid, positions):
    flipped = set(positions)
    return tuple(
        tuple(bit ^ int(i * SIDE + j in flipped) for j, bit in enumerate(row))
        for i, row in enumerate(grid)
    )


def _comparison(bits: int, fallback_bits: int) -> str:
    if bits < fallback_bits:
        return "plaquette_cheaper"
    if bits > fallback_bits:
        return "fallback_cheaper"
    return "tie"


def _noise_level(parity, flips: int, percent: int | None = None) -> dict:
    fallback_bits = codec.fallback_bits(SIDE, 2)
    if fallback_bits != 81:
        raise AssertionError("round-6 Scale-2 charge changed")
    rows = []
    for index, grid, permutation in parity:
        positions = sorted(permutation[:flips])
        noisy = _flip_grid(grid, positions)
        # Verify the actual emitted record and each retained fallback count.
        record, boundary, ones = codec.verified_plaquette(noisy)
        fallback = codec.encode_fallback(noisy, 2)
        nominal, extra = codec.verify_fallback(noisy, fallback)
        if len(fallback) != fallback_bits or tuple(nominal) != (0, 1, 2):
            raise AssertionError("incorrect Scale-2 fallback record or retained levels")
        if sum(a != b for ar, br in zip(grid, noisy) for a, b in zip(ar, br)) != flips:
            raise AssertionError("noise count does not match selected distinct cells")
        rows.append({
            "index": index,
            "flip_positions": positions,
            "D_ones": len(ones),
            "boundary_nonzero": any(boundary),
            "plaquette_bits": len(record),
            "fallback_bits": len(fallback),
            "fallback_extra_complete_scales": list(extra),
            "fallback_scale_2_comparison": _comparison(len(record), fallback_bits),
        })
    costs = [row["plaquette_bits"] for row in rows]
    return {
        "nominal_flip_rate": None if percent is None else percent / 100,
        "flips_per_pattern": flips,
        "measured_flip_rate": flips / (SIDE * SIDE),
        "mean_D": mean(row["D_ones"] for row in rows),
        "mean_plaquette_bits": mean(costs),
        "min_plaquette_bits": min(costs),
        "max_plaquette_bits": max(costs),
        "plaquette_cheaper_count": sum(cost < fallback_bits for cost in costs),
        "tie_count": sum(cost == fallback_bits for cost in costs),
        "fallback_cheaper_count": sum(cost > fallback_bits for cost in costs),
        "round_trip_exact": len(rows),
        "round_trip_candidates": len(rows),
        "patterns": rows,
    }


def _level_summary(level: dict) -> dict:
    return {key: level[key] for key in (
        "nominal_flip_rate", "flips_per_pattern", "measured_flip_rate", "mean_D",
        "mean_plaquette_bits", "fallback_cheaper_count", "tie_count",
    )}


def run_b2() -> dict:
    rng = Random(FLIP_SEED)
    parity = [
        (index, grid, rng.sample(range(SIDE * SIDE), SIDE * SIDE))
        for index, (label, grid) in enumerate(repo.generate_stream()) if label == "parity"
    ]
    levels = [_noise_level(parity, _flip_count(percent), percent) for percent in FLIP_PERCENTS]
    auxiliary = [_noise_level(parity, flips) for flips in AUXILIARY_FLIP_COUNTS]
    sorted_levels = sorted(auxiliary + levels, key=lambda row: row["flips_per_pattern"])
    fallback_bits = codec.fallback_bits(SIDE, 2)
    first_mean = next((level for level in sorted_levels if level["mean_plaquette_bits"] > fallback_bits), None)
    first_individual = next((level for level in sorted_levels if level["fallback_cheaper_count"]), None)
    first_all = next((level for level in sorted_levels if level["fallback_cheaper_count"] == len(parity)), None)
    return {
        "seed": FLIP_SEED,
        "standard_stream_seed": repo.STREAM_SEED,
        "flip_policy": (
            "Keep the 16 original parity patterns/arrival indices. Independently draw a "
            "uniform random permutation of all 256 cells for each pattern from a seeded PRNG; "
            "XOR the first n positions, so each level uses a uniform n-element sample without "
            "replacement, nested across levels. Round requested percentages to the nearest "
            "integer cell (half upward); report proportions n/256. Measured crossover uses "
            "strict inequality (tie is not cheaper); the auxiliary 0, 1 and 2 flip levels "
            "resolve the small-n onset between no noise and requested 1%."
        ),
        "fallback_scale_2_bits": fallback_bits,
        "levels": levels,
        "auxiliary_levels": auxiliary,
        "first_measured_mean_crossover": _level_summary(first_mean) if first_mean else None,
        "first_measured_individual_crossover": _level_summary(first_individual) if first_individual else None,
        "first_measured_all_patterns_crossover": _level_summary(first_all) if first_all else None,
    }


def run_b3(b1: dict, b2: dict) -> dict:
    """Empirical D versus 81-bit cost curve; retain overlap rather than fit a magic cutoff."""
    fallback_bits = b2["fallback_scale_2_bits"]
    # Don't replicate the same unperturbed parity patterns six times: each B1
    # jagged candidate is one observation and B2's auxiliary zero level covers
    # the parity controls once. None of these are DP-selection-filtered.
    jagged = [row for level in b1["roughness_levels"] for row in level["allocation"]
              if row["family"] == "jagged"]
    noisy = [row for level in b2["levels"] + b2["auxiliary_levels"] for row in level["patterns"]]
    points = jagged + noisy
    fully_recoverable_fallbacks = []
    for level in b1["roughness_levels"]:
        for row in level["allocation"]:
            full = [candidate for candidate in row["fallback_candidates"]
                    if 4 in candidate["repo_extra_complete_scales"]]
            if full:
                best = min(full, key=lambda candidate: candidate["bits"])
                fully_recoverable_fallbacks.append({
                    "source": "b1", "roughness": level["roughness"], "index": row["index"],
                    "D_ones": row["D_ones"], "plaquette_bits": row["plaquette_bits"],
                    "cheapest_full_fallback_bits": best["bits"],
                    "cheapest_full_fallback_option": best["option"],
                })
    for level in b2["levels"] + b2["auxiliary_levels"]:
        for row in level["patterns"]:
            if 4 in row["fallback_extra_complete_scales"]:
                fully_recoverable_fallbacks.append({
                    "source": "b2", "flips_per_pattern": level["flips_per_pattern"], "index": row["index"],
                    "D_ones": row["D_ones"], "plaquette_bits": row["plaquette_bits"],
                    "verified_full_fallback_bits": row["fallback_bits"],
                    "verified_full_fallback_option": "fallback_scale_2",
                })
    by_D = defaultdict(list)
    for row in points:
        by_D[row["D_ones"]].append(row["plaquette_bits"])
    observations = []
    for D, costs in sorted(by_D.items()):
        observations.append({
            "D_ones": D,
            "patterns": len(costs),
            "min_plaquette_bits": min(costs),
            "max_plaquette_bits": max(costs),
            "mean_plaquette_bits": mean(costs),
            "plaquette_cheaper_count": sum(c < fallback_bits for c in costs),
            "tie_count": sum(c == fallback_bits for c in costs),
            "fallback_cheaper_count": sum(c > fallback_bits for c in costs),
        })
    cheap_D = [row["D_ones"] for row in observations if row["plaquette_cheaper_count"]]
    expensive_D = [row["D_ones"] for row in observations if row["fallback_cheaper_count"]]
    overlap = [row["D_ones"] for row in observations if row["plaquette_cheaper_count"] and row["fallback_cheaper_count"]]
    first_mean = next((row for row in observations if row["mean_plaquette_bits"] > fallback_bits), None)
    last_nonexpensive = max((row["D_ones"] for row in observations
                             if row["plaquette_cheaper_count"] or row["tie_count"]), default=None)
    first_consistently_expensive = next((row["D_ones"] for row in observations
                                         if last_nonexpensive is None or row["D_ones"] > last_nonexpensive), None)
    crossover = None if first_mean is None else {
        "first_D_with_mean_above_81": first_mean["D_ones"],
        "mean_plaquette_bits": first_mean["mean_plaquette_bits"],
        "subsequent_D_with_mean_at_or_below_81": [
            row["D_ones"] for row in observations if row["D_ones"] > first_mean["D_ones"]
            and row["mean_plaquette_bits"] <= fallback_bits
        ],
    }
    return {
        "scale_2_bits": fallback_bits,
        "fallback_points": {f"scale_{s}": codec.fallback_bits(SIDE, s) for s in (0, 1, 2)},
        "fully_recoverable_fallback_observations": fully_recoverable_fallbacks,
        "combined_observations": len(points),
        "jagged_observations": len(jagged),
        "noise_observations_including_control": len(noisy),
        "observations_by_D": observations,
        "cheaper_D_max": max(cheap_D, default=None),
        "fallback_cheaper_D_min": min(expensive_D, default=None),
        "overlap_D_values": overlap,
        "first_observed_D_always_strictly_more_expensive_at_or_above": first_consistently_expensive,
        "mean_cost_crossover": crossover,
        "interpretation": (
            "Compare actual plaquette record lengths with the tagged 81-bit Scale-2 fallback "
            "(the round-6 nominal three-scale point). A small D does not uniquely determine bit "
            "cost: optional nonzero boundary adds 31 bits and row-major gaps affect the optimal "
            "Rice parameter and word lengths. This empirical bracket and overlap do not prove a "
            "universal D-only cutoff. Scale-0 and Scale-1 fallback points are cheaper still but "
            "retain fewer complete levels. Scale-2 does not generally recover every raw cell; "
            "its exactness is of its retained counts, not of a guessed grid. Among round-6's "
            "candidate points, only the plaquette option guarantees whole-grid recovery for "
            "arbitrary grids. The separately listed fallback exceptions have finer counts "
            "fully forced by saturated retained blocks; round 6 still scores only nominal scales. "
            "Consequently there is no general cheaper *lossless* crossover "
            "to the offered fallbacks; the observed crossover is their cost/retained-scale tradeoff."
        ),
    }


def run_part_b() -> dict:
    b1, b2 = run_b1(), run_b2()
    return {"b1": b1, "b2": b2, "b3": run_b3(b1, b2)}
