"""Check count-matrix rank bounds by direct integer counts and exact rank.

The clarified substantive claim is rank(C) <= min(p,q,k+2), where
p,q are the dimensions of the count matrix and k counts nonzero interior
plaquettes in X. We keep the earlier block-cell-size interpretation as a
separate diagnostic, extending round2_sieve.FlatCountArray's aligned square
partition convention to rectangles, including the finest scale.
"""

from __future__ import annotations

from math import gcd
from random import Random

from .round2_sieve import random_grid


SEED_BASE = 20261210
RANDOM_SAMPLES = 64


def exact_rank(matrix) -> int:
    """Row rank over Q (equivalently R for integer matrices), no float ops.

    Eliminate beneath each pivot via integer cross-multiplication, reducing
    the multipliers and resulting row by their gcd to control growth. Scaling
    a row by a nonzero rational and adding a multiple of another row preserve
    rank over Q. Counts are NOT reduced modulo two.
    """
    rows = [list(row) for row in matrix]
    if not rows:
        return 0
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("matrix must be rectangular")
    rank = 0
    for col in range(width):
        pivot_row = next((i for i in range(rank, len(rows)) if rows[i][col]), None)
        if pivot_row is None:
            continue
        rows[rank], rows[pivot_row] = rows[pivot_row], rows[rank]
        pivot = rows[rank][col]
        for i in range(rank + 1, len(rows)):
            entry = rows[i][col]
            if not entry:
                continue
            factor = gcd(pivot, entry)
            a, b = pivot // factor, entry // factor
            rows[i] = [a * x - b * y for x, y in zip(rows[i], rows[rank])]
            divisor = gcd(*rows[i])
            if divisor > 1:
                rows[i] = [x // divisor for x in rows[i]]
        rank += 1
        if rank == len(rows):
            break
    return rank


def block_counts(grid, p: int, q: int, *, clipped: bool = False) -> tuple:
    """Direct sums of disjoint contiguous aligned height-p width-q blocks.

    Default: require an exact whole-grid tiling (p|L and q|L). Only the
    explicit clipped-edge variant allows shorter bottom/right edge blocks.
    """
    size = len(grid)
    if size < 1 or any(len(row) != size for row in grid):
        raise ValueError("expected a nonempty square grid")
    if not (1 <= p <= size and 1 <= q <= size):
        raise ValueError("block sizes must be between 1 and L")
    if not clipped and (size % p or size % q):
        raise ValueError("equal-size blocks must tile the whole grid")
    return tuple(tuple(
        sum(grid[i][j]
            for i in range(r, min(r + p, size))
            for j in range(c, min(c + q, size)))
        for c in range(0, size, q))
        for r in range(0, size, p))


def sample_arrays(size: int) -> list[tuple]:
    """Deterministic structured cases plus 64 iid uniform binary grids."""
    # Include unrestricted full-rank arrays as well as low-rank/parity
    # patterns, clustered arrays, stripe structures and perturbed parity.
    structured = (
        ("zeros", lambda i, j: 0),
        ("ones", lambda i, j: 1),
        ("identity", lambda i, j: i == j),
        ("anti_identity", lambda i, j: i + j == size - 1),
        ("cyclic_permutation", lambda i, j: j == (i + 1) % size),
        ("checkerboard", lambda i, j: (i + j) % 2),
        ("horizontal_stripes", lambda i, j: i % 2),
        ("vertical_stripes", lambda i, j: j % 2),
        ("dyadic_checker", lambda i, j: (i // 2 + j // 2) % 2),
        ("lower_triangle", lambda i, j: i >= j),
        ("single_corner", lambda i, j: i == j == 0),
        ("single_interior", lambda i, j: i == j == size // 2),
        ("rectangle", lambda i, j: size // 4 <= i < 3 * size // 4 and j < size // 2),
        ("two_rectangles", lambda i, j: (i < size // 2) == (j < size // 2)),
        ("parity_one_flip", lambda i, j: ((i + j) % 2) ^ int(i == j == size // 2)),
        ("parity_diagonal_flips", lambda i, j: ((i + j) % 2) ^ int(i == j)),
    )
    samples = [
        (name, "structured", tuple(tuple(int(f(i, j)) for j in range(size))
                                   for i in range(size)))
        for name, f in structured
    ]
    rng = Random(SEED_BASE + size)
    samples.extend(
        (f"random_{i:02d}", "random", random_grid(rng, size))
        for i in range(RANDOM_SAMPLES)
    )
    return samples


def _rank_cases(samples, block_sizes, *, clipped=False, relabel=False) -> dict:
    """Evaluate every sampled array at every listed size, retaining every failure."""
    by_p_q = []
    mismatches = []
    for p, q in block_sizes:
        max_rank = -1
        max_witness = None
        mismatch_count = 0
        ranks = []
        for sample_id, _, grid in samples:
            counts = block_counts(grid, p, q, clipped=clipped)
            shape = [len(counts), len(counts[0])]
            labels = shape if relabel else [p, q]
            bound = 2 + min(labels)
            rank = exact_rank(counts)
            ranks.append(rank)
            if rank > max_rank:
                max_rank, max_witness = rank, sample_id
            if rank > bound:
                mismatch_count += 1
                mismatches.append({
                    "sample_id": sample_id,
                    "p": labels[0],
                    "q": labels[1],
                    "block_height": p,
                    "block_width": q,
                    "matrix_shape": shape,
                    "rank": rank,
                    "bound": bound,
                    "count_matrix": [list(row) for row in counts],
                })
        by_p_q.append({
            "p": labels[0],
            "q": labels[1],
            "block_height": p,
            "block_width": q,
            "matrix_shape": shape,
            "bound": bound,
            "cases_checked": len(samples),
            "max_rank": max_rank,
            "max_rank_sample_id": max_witness,
            "ranks_in_sample_order": ranks,
            "mismatch_count": mismatch_count,
        })
    by_p_q.sort(key=lambda record: (record["p"], record["q"]))
    return {
        "status": "FAIL" if mismatches else "PASS",
        "partition_shapes": len(block_sizes),
        "cases_checked": len(samples) * len(block_sizes),
        "mismatch_count": len(mismatches),
        "by_p_q": by_p_q,
        "mismatches": mismatches,
    }


def defect_positions(grid) -> list[list[int]]:
    """Coordinates (i,j) of all nonzero interior plaquettes, never boundary bits."""
    size = len(grid)
    return [[i, j] for i in range(1, size) for j in range(1, size)
            if grid[i][j] ^ grid[i - 1][j] ^ grid[i][j - 1] ^ grid[i - 1][j - 1]]


def _defect_rank_cases(samples, sample_defects, equal, clipped) -> dict:
    """Check rank <= min(p,q,k+2) on every already rank-measured matrix.

    p,q are actual matrix row/column dimensions; a specific tiling is still
    identified by block_height, block_width so clipped tilings with identical
    matrix dimensions are not conflated. Group maxima are over every such
    tiling. The rank values are computed by _rank_cases, not inferred from k.
    """
    by_p_q = {}
    by_block_size = []
    mismatches = []
    vacuous_mismatch_count = 0
    for section, is_clipped in ((equal, False), (clipped, True)):
        for row in section["by_p_q"]:
            p, q = row["matrix_shape"]
            h, w = row["block_height"], row["block_width"]
            ranks = row["ranks_in_sample_order"]
            k_values = [len(d) for d in sample_defects]
            bounds = [min(p, q, k + 2) for k in k_values]
            tight = sum(r == b for r, b in zip(ranks, bounds))
            substantive = sum(k + 2 < min(p, q) for k in k_values)
            substantive_tight = sum(r == b and k + 2 < min(p, q)
                                    for r, b, k in zip(ranks, bounds, k_values))
            failures = 0
            for (sample_id, _, grid), k, r, b, defects in zip(
                    samples, k_values, ranks, bounds, sample_defects):
                vacuous_mismatch_count += r > 2 + min(p, q)
                if r > b:
                    failures += 1
                    counts = block_counts(grid, h, w, clipped=is_clipped)
                    mismatches.append({
                        "sample_id": sample_id, "p": p, "q": q,
                        "block_height": h, "block_width": w,
                        "edge_clipped": is_clipped, "rank": r, "bound": b,
                        "k": k, "defect_positions": defects,
                        "count_matrix": [list(row) for row in counts],
                    })
            record = {
                "p": p, "q": q,
                "block_height": h, "block_width": w,
                "edge_clipped": is_clipped,
                "cases_checked": len(samples),
                "max_rank": max(ranks),
                "max_rank_sample_id": row["max_rank_sample_id"],
                "min_bound": min(bounds), "max_bound": max(bounds),
                "min_k": min(k_values), "max_k": max(k_values),
                "tight_cases": tight,
                "substantive_cases": substantive,
                "substantive_tight_cases": substantive_tight,
                "mismatch_count": failures,
                "ranks_in_sample_order": ranks,
                "k_in_sample_order": k_values,
                "bounds_in_sample_order": bounds,
            }
            by_block_size.append(record)
            group = by_p_q.setdefault((p, q), {
                "p": p, "q": q, "block_size_pairs": [],
                "cases_checked": 0, "max_rank": -1,
                "min_bound": min(bounds), "max_bound": max(bounds),
                "min_k": min(k_values), "max_k": max(k_values),
                "tight_cases": 0, "substantive_cases": 0,
                "substantive_tight_cases": 0, "mismatch_count": 0,
            })
            group["block_size_pairs"].append([h, w])
            for key in ("cases_checked", "tight_cases", "substantive_cases",
                        "substantive_tight_cases", "mismatch_count"):
                group[key] += record[key]
            if record["max_rank"] > group["max_rank"]:
                group["max_rank"] = record["max_rank"]
                group["max_rank_sample_id"] = record["max_rank_sample_id"]
                group["max_rank_block_size"] = [h, w]
            for key in ("min_bound", "min_k"):
                group[key] = min(group[key], record[key])
            for key in ("max_bound", "max_k"):
                group[key] = max(group[key], record[key])
    result = {
        "status": "FAIL" if mismatches else "PASS",
        "block_size_pairs": len(by_block_size),
        "matrix_shapes": len(by_p_q),
        "equal_cases_checked": equal["cases_checked"],
        "edge_clipped_cases_checked": clipped["cases_checked"],
        "vacuous_bound_mismatch_count": vacuous_mismatch_count,
        "by_p_q": [by_p_q[key] for key in sorted(by_p_q)],
        "by_block_size": sorted(by_block_size,
                                key=lambda row: (row["block_height"], row["block_width"])),
        "mismatches": mismatches,
    }
    for key in ("cases_checked", "tight_cases", "substantive_cases",
                "substantive_tight_cases", "mismatch_count"):
        result[key] = sum(row[key] for row in by_block_size)
    return result


def _tight_example_L3() -> dict:
    """One-defect tight example requested separately from the L=8,16 samples."""
    grid = ((0, 1, 0), (1, 0, 1), (0, 1, 1))
    defects = defect_positions(grid)
    counts = block_counts(grid, 1, 1)
    p, q = len(counts), len(counts[0])
    k = len(defects)
    rank = exact_rank(counts)
    a, b, c = counts
    determinant = (a[0] * (b[1] * c[2] - b[2] * c[1])
                   - a[1] * (b[0] * c[2] - b[2] * c[0])
                   + a[2] * (b[0] * c[1] - b[1] * c[0]))
    bound = min(p, q, k + 2)
    return {
        "L": 3, "rows": ["".join(map(str, row)) for row in grid],
        "p": p, "q": q, "block_height": 1, "block_width": 1,
        "defect_positions": defects, "k": k,
        "count_matrix": [list(row) for row in counts],
        "rank": rank, "determinant": determinant, "bound": bound,
        "tight": rank == bound, "attains_k_plus_2": rank == k + 2,
    }


def check_rank() -> dict:
    """Audit aligned contiguous block partitions at L=8,16.

    Every divisor pair gives an exact equal-size tiling of the whole array.
    Also test ALL remaining p,q in [1,L] as clipped-edge variants, separately.
    The clarified bound uses p,q as number of block rows and columns, and
    includes all aligned equal and clipped tilings. Earlier block-cell-size
    and vacuous shape bounds are retained as separate diagnostics.
    """
    by_size = []
    for size in (8, 16):
        samples = sample_arrays(size)
        equal_sizes = [(p, q) for p in range(1, size + 1)
                       for q in range(1, size + 1) if size % p == size % q == 0]
        clipped_sizes = [(p, q) for p in range(1, size + 1)
                         for q in range(1, size + 1) if size % p or size % q]
        sample_defects = [defect_positions(grid) for _, _, grid in samples]
        equal = _rank_cases(samples, equal_sizes)
        clipped = _rank_cases(samples, clipped_sizes, clipped=True)
        by_size.append({
            "L": size,
            "seed": SEED_BASE + size,
            "structured_samples": len(samples) - RANDOM_SAMPLES,
            "random_samples": RANDOM_SAMPLES,
            "samples": [{"id": sample_id, "family": family,
                         "rows": ["".join(map(str, row)) for row in grid],
                         "k": len(defects), "defect_positions": defects}
                        for (sample_id, family, grid), defects in zip(samples, sample_defects)],
            "equal_tilings": equal,
            "edge_clipped_extra_tilings": clipped,
            "block_grid_shape_labels": _rank_cases(samples, equal_sizes, relabel=True),
            "defect_rank_bound": _defect_rank_cases(samples, sample_defects, equal, clipped),
        })
    return {
        "status": "FAIL" if any(
            item["defect_rank_bound"]["mismatch_count"] for item in by_size) else "PASS",
        "block_size_label_status": "FAIL" if any(
            item["equal_tilings"]["mismatch_count"] for item in by_size) else "PASS",
        "clarified_definition": (
            "p,q are the actual numbers of block rows and columns in C. "
            "k is the number of nonzero interior plaquettes D(i,j), computed "
            "by XORing the four adjacent corners for every 1<=i,j<L, "
            "excluding all boundary entries. Check rank(C) <= min(p,q,k+2) "
            "on every tested equal or clipped block partition. The earlier "
            "rank(C) <= 2+min(p,q) is vacuous by matrix dimensions."
        ),
        "tight_example_L3": _tight_example_L3(),
        "rank_field": "Q (equivalently R for integer counts), not GF(2)",
        "rank_algorithm": "exact integer row elimination with gcd reduction",
        "primary_definition": (
            "Earlier alternative block-cell-size diagnostic: "
            "C[a,b] = sum(X[i,j] for a*p <= i < (a+1)*p and "
            "b*q <= j < (b+1)*q). p,q denote block height,width in cells. "
            "Origin is (0,0); p and q divide L; C has (L/p) rows and (L/q) columns. "
            "This extends the repository's aligned equal-square direct-count convention "
            "(round2_sieve.FlatCountArray/direct_count) to rectangles."
        ),
        "edge_clipped_definition": (
            "All additional pairs 1<=p,q<=L where p or q does not divide L. "
            "Same grid origin and sum, but intervals stop at L: edge blocks "
            "may be shorter; C has ceil(L/p) rows and ceil(L/q) columns."
        ),
        "block_shape_alternative": (
            "The original vacuous bound, tested on equal-size tilings: "
            "Relabel each equal-size tiling by p=L/block_height and "
            "q=L/block_width, i.e. p,q denote the numbers of block rows and "
            "columns; bound is tautological by matrix shape. No assertion "
            "of enumeration of arbitrary nonuniform row/column cuts."
        ),
        "not_enumerated": (
            "All binary grids at L=8 or L=16; overlapping/sliding windows "
            "(not partitions); unaligned or arbitrary nonuniform cuts "
            "(not equal p-by-q blocks or the defined edge-clipped tiling)."
        ),
        "by_size": by_size,
    }
