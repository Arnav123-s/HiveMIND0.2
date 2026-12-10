"""Exact single-cell incidence and raw-table consistency checks.

The raw-table experiment deliberately uses the repository's row-XOR-column
commitment model, *not* arbitrary binary arrays. It concerns an unindexed
partial table with cell queries, rather than a lower bound on all encodings.
"""

from collections import Counter
from itertools import product

from .claims_verify_transform import plaquette_transform
from .parity import ParityLearner
from .round7_codec import transform as codec_transform


SIZES = (4, 8, 16)


def _touches(L):
    zeros = tuple((0,) * L for _ in range(L))
    baseline = plaquette_transform(zeros)
    base_boundary, base_ones = codec_transform(zeros)
    mismatches = []
    by_cell = []
    counts = Counter()
    for r, c in product(range(L), repeat=2):
        # The XOR transform is linear. P(e_rc) XOR P(0) is the exact
        # output difference P(X XOR e_rc) XOR P(X) for every X.
        basis = tuple(tuple(int((i, j) == (r, c)) for j in range(L))
                      for i in range(L))
        changed = plaquette_transform(basis)
        actual = {(i, j) for i, j in product(range(L), repeat=2)
                  if changed[i][j] != baseline[i][j]}
        expected = {(i, j) for i in (r, r + 1) for j in (c, c + 1)
                    if i < L and j < L}

        # Cross-check the actual round-7/8/9 storage format (corner, row
        # differences, column differences, sparse interior positions).
        boundary, ones = codec_transform(basis)
        boundary_coords = ([(0, j) for j in range(L)]
                           + [(i, 0) for i in range(1, L)])
        codec_actual = {coord for coord, a, b in zip(
            boundary_coords, base_boundary, boundary) if a != b}
        codec_actual.update((p // (L - 1) + 1, p % (L - 1) + 1)
                            for p in set(ones) ^ set(base_ones))

        interior = sum(i > 0 and j > 0 for i, j in actual)
        total = len(actual)
        outside = total - interior
        if actual != expected or codec_actual != expected or interior > 4:
            mismatches.append({
                "cell": [r, c],
                "actual_changed_coordinates": [list(x) for x in sorted(actual)],
                "codec_changed_coordinates": [list(x) for x in sorted(codec_actual)],
                "expected_changed_coordinates": [list(x) for x in sorted(expected)],
                "interior": interior, "boundary": outside, "total": total,
            })
        by_cell.append({"cell": [r, c], "interior": interior,
                        "boundary": outside, "total": total})
        counts[(interior, outside, total)] += 1

    maxima = {kind: max(row[kind] for row in by_cell)
              for kind in ("interior", "boundary", "total")}
    return {
        "L": L,
        "cells_checked": len(by_cell),
        "existing_codec_cells_checked": len(by_cell),
        "maximum_interior": maxima["interior"],
        "maximum_boundary": maxima["boundary"],
        "maximum_total": maxima["total"],
        "maximizing_cells": {kind: [row["cell"] for row in by_cell
                                    if row[kind] == maximum]
                             for kind, maximum in maxima.items()},
        "histogram": [{"interior": i, "boundary": b, "total": t, "cells": n}
                      for (i, b, t), n in sorted(counts.items())],
        "per_cell": by_cell,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


def _raw_table(L, row_edge, col_edge):
    # The candidate (0,0)=1 is not yet accepted. Off-cross accepted
    # corrections are all zero; on each arm of the cross there is at most
    # one accepted zero.  None means no previously accepted correction.
    return tuple(tuple(0 if (i > 0 and j > 0
                            or i == 0 and j == row_edge
                            or j == 0 and i == col_edge)
                       else None for j in range(L))
                 for i in range(L))


def _raw_scan(table):
    """Scan the two arms in order; return whether (0,0)=1 is compatible.

    Valid only in the specified witness family, where the fully observed
    zero interior guarantees a connection between any two cross neighbors.
    Each accessed position is counted, even if known absent on inspection.
    The candidate position is known to be uncommitted, so it is not read.
    """
    L = len(table)
    probes = []

    def observed(positions):
        for i, j in positions:
            probes.append([i, j])
            if table[i][j] is not None:
                return True
        return False

    has_row = observed((0, j) for j in range(1, L))
    has_col = has_row and observed((i, 0) for i in range(1, L))
    return not (has_row and has_col), probes


def _raw_correctness(L):
    # Off-cross zeros imply that all non-target row/column potentials are
    # equal. Fix that common bit to zero (gauge), leaving exactly four
    # potential assignments to brute-force: r0, c0 in {0,1}.
    positions = [None, *range(1, L)]
    cases = {}
    mismatches = []
    accepting = rejecting = assignments_checked = max_reads = 0
    witness = None
    for j, i in product(positions, repeat=2):
        table = _raw_table(L, j, i)
        prior = [(r, c, value) for r, row in enumerate(table)
                 for c, value in enumerate(row) if value is not None]
        completions = []
        for a, b in product((0, 1), repeat=2):
            assignments_checked += 1
            if all(((a if r == 0 else 0) ^ (b if c == 0 else 0)) == value
                   for r, c, value in prior) and a ^ b == 1:
                completions.append([a, b])
        compatible = bool(completions)
        learner = ParityLearner(L)
        rejected_prior = [list(edge) for edge in prior if not learner.accept(*edge)]
        learner_accepts = learner.accept(0, 0, 1)
        scan_accepts, probes = _raw_scan(table)
        cases[(j, i)] = compatible
        accepting += compatible
        rejecting += not compatible
        max_reads = max(max_reads, len(probes))
        if (rejected_prior or learner_accepts != compatible
                or scan_accepts != compatible
                or compatible != (j is None or i is None)):
            mismatches.append({
                "kind": "raw_consistency", "row_edge_column": j,
                "column_edge_row": i, "accepted_corrections": prior,
                "rejected_prior": rejected_prior,
                "consistent_gauge_assignments": completions,
                "learner_accepts": learner_accepts, "scan_accepts": scan_accepts,
                "query_positions": probes,
            })
        if j == i == L - 1:
            witness = {
                "candidate": [0, 0, 1],
                "raw_table_rows": ["".join("." if v is None else str(v) for v in row)
                                   for row in table],
                "accepted_corrections": len(prior),
                "compatible": compatible,
                "query_positions": probes,
                "queries": len(probes),
                "consistent_gauge_assignments": completions,
            }

    # Decision-tree certificate for the worst-case raw cell-query model.
    # An adversary replies "absent" until the last unqueried position of
    # each arm, where it replies "accepted zero". Any query ordering is
    # equivalent to a prefix of a relabeled arm. Enumerate all pairs of
    # prefix lengths and filter all L² possibilities against that transcript.
    # Until both arms have been completely read, each transcript is
    # compatible with at least one acceptance and one rejection.
    ambiguous_prefixes = 0
    for row_reads, col_reads in product(range(L), repeat=2):
        row_options = ({L - 1} if row_reads == L - 1 else
                       {None, *range(row_reads + 1, L)})
        col_options = ({L - 1} if col_reads == L - 1 else
                       {None, *range(col_reads + 1, L)})
        decisions = {cases[(j, i)] for j, i in product(row_options, col_options)}
        expected = ({False} if row_reads == col_reads == L - 1 else {False, True})
        ambiguous_prefixes += len(decisions) > 1
        if decisions != expected:
            mismatches.append({
                "kind": "query_prefix", "row_reads": row_reads,
                "column_reads": col_reads, "decisions": sorted(decisions),
                "expected": sorted(expected),
            })

    return {
        "L": L,
        "placements_checked": len(cases),
        "gauge_assignments_checked": assignments_checked,
        "learner_replays": len(cases),
        "compatible_placements": accepting,
        "incompatible_placements": rejecting,
        "query_prefix_pairs_checked": L * L,
        "ambiguous_proper_prefix_pairs": ambiguous_prefixes,
        "maximum_other_cross_cell_reads": max_reads,
        "full_row_column_union_including_known_candidate": 2 * L - 1,
        "worst_case_witness": witness,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


def check_touch():
    """Return fully deterministic results for the claim's two parts."""
    touch = [_touches(L) for L in SIZES]
    raw = [_raw_correctness(L) for L in SIZES]
    mismatch_count = sum(r["mismatch_count"] for r in touch + raw)
    return {
        "method": "Every unit-cell flip at L=4,8,16; GF(2) linearity covers "
                  "every starting array. Cross-checked against round7_codec.transform.",
        "raw_model": "Unindexed raw table of accepted row-XOR-column commitments; "
                     "candidate (0,0)=1 is uncommitted; the off-cross interior is "
                     "fully observed zero. Each cross arm has zero or one accepted zero. "
                     "Enumerate every placement, brute-force the four gauge-fixed "
                     "potentials, and compare with ParityLearner and a raw scan.",
        "raw_certificate": "With no auxiliary index or cached summary, an adversary "
                           "can answer absent until the last position queried in each "
                           "arm and then answer accepted zero. Enumerating all pairs of "
                           "arm-prefix lengths (up to relabeling) finds both decisions "
                           "possible until inspection of all 2(L-1) other cross cells.",
        "qualification": "This is a conditional raw cell-query worst case, not a "
                         "universal cost bound: indexed/cached parity/connectivity or "
                         "the repository's parity union-find avoid such an obligatory "
                         "cross scan. Unrestricted arrays have no cycle constraints.",
        "touch": touch,
        "raw": raw,
        "mismatch_count": mismatch_count,
        "passed": mismatch_count == 0,
    }
