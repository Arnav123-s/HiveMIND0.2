"""Exhaustive L=3 audit of the row-column incidence completability claim.

The primary universe is *all* 512 binary grids, without a plaquette prior.
A separate audit of the D=0 subspace explains when the incidence claim holds.
Bit k=3*i+j is cell (i,j); masks are ordinary nonnegative integers.
"""
from .gf2 import rank


_L = 3
_N = _L * _L
_FULL_ARRAYS = tuple(range(1 << _N))
_EDGE_VECTORS = tuple((1 << i) | (1 << (_L + j))
                      for i in range(_L) for j in range(_L))
_VERTEX_EDGE_MASKS = tuple(
    sum(1 << k for k, edge in enumerate(_EDGE_VECTORS) if edge & (1 << vertex))
    for vertex in range(2 * _L)
)
_CORNERS = tuple(
    sum(1 << (_L * a + b) for a in (i - 1, i) for b in (j - 1, j))
    for i in range(1, _L) for j in range(1, _L)
)


def _submasks(mask: int) -> list[int]:
    """Every subset of the observed cells; ascending order for reproducibility."""
    return [value for value in _FULL_ARRAYS if value & mask == value]


def _components(mask: int) -> int:
    """Count all six vertices' connected components, including isolates."""
    neighbors: list[list[int]] = [[] for _ in range(2 * _L)]
    for i in range(_L):
        for j in range(_L):
            if mask & (1 << (_L * i + j)):
                neighbors[i].append(_L + j)
                neighbors[_L + j].append(i)
    seen: set[int] = set()
    components = 0
    for vertex in range(2 * _L):
        if vertex in seen:
            continue
        components += 1
        pending = [vertex]
        seen.add(vertex)
        while pending:
            for next_vertex in neighbors[pending.pop()]:
                if next_vertex not in seen:
                    seen.add(next_vertex)
                    pending.append(next_vertex)
    return components


def _cycle_masks(submasks: list[int]) -> list[int]:
    """All nonempty Eulerian edge subsets, not just a selected cycle basis.

    Even vertex degrees characterize the GF(2) cycle space. Checking parity
    on every such subset includes every simple graph cycle, even length six.
    """
    return [subset for subset in submasks if subset and all(
        (subset & incident).bit_count() % 2 == 0
        for incident in _VERTEX_EDGE_MASKS)]


def _zero_interior_d(array: int) -> bool:
    """Direct four-corner check, independent of row/column potentials."""
    return all((array & corners).bit_count() % 2 == 0 for corners in _CORNERS)


def _potential_arrays() -> list[int]:
    """Map all 64 assignments of the 6 vertex bits onto complete grids."""
    return sorted({
        sum((((potentials >> i) ^ (potentials >> (_L + j))) & 1) << (_L * i + j)
            for i in range(_L) for j in range(_L))
        for potentials in range(1 << (2 * _L))
    })


def _affine_profile(solutions: list[int]) -> tuple[int | None, bool]:
    """Exact test for a nonempty affine subspace; empty is not an affine flat.

    Translate by a solution. Every translated point belongs to its linear
    span; equality of set size with 2**span_rank then proves set equality.
    The caller constructs distinct full arrays, so no duplicates are counted.
    """
    if not solutions:
        return None, False
    dimension = rank(solution ^ solutions[0] for solution in solutions)
    return dimension, len(solutions) == 1 << dimension


def _grid(mask: int, value: int) -> list[list[int | None]]:
    return [[(value >> k) & 1 if mask & (1 << k) else None
             for k in range(i * _L, (i + 1) * _L)] for i in range(_L)]


def _witness(mask: int, values: int, solutions: list[int], dimension: int | None,
             incidence_rank: int, components: int, cycle_masks: list[int],
             violations: list[int], restricted: list[int]) -> dict:
    return {
        "observation_mask": mask,
        "observed_one_mask": values,
        "partial_grid": _grid(mask, values),
        "observation_count": mask.bit_count(),
        "components_including_isolates": components,
        "incidence_rank_gf2": incidence_rank,
        "cycle_masks": cycle_masks,
        "violated_cycle_masks": violations,
        "full_completion_count": len(solutions),
        "full_completion_masks": solutions,
        "example_full_completion": _grid((1 << _N) - 1, solutions[0]) if solutions else None,
        "affine_dimension": dimension,
        "actual_codimension_ambient_9": _N - dimension if dimension is not None else None,
        "predicted_incidence_codimension": incidence_rank,
        "restricted_d_zero_completion_count": len(restricted),
    }


def _count_row(observation_count: int) -> dict:
    return {
        "observation_count": observation_count,
        "observation_patterns": 0,
        "cyclic_patterns": 0,
        "partial_configurations": 0,
        "completable_configurations": 0,
        "affine_solution_sets": 0,
        "affine_mismatches": 0,
        "codimension_mismatches": 0,
        "cycle_satisfying_configurations": 0,
        "cycle_constraint_mismatches": 0,
        "total_mismatches": 0,
    }


def _compressed_assignments(values: list[int], all_values: list[int]) -> list[int] | str:
    """Lossless shorthand for all assignments of a given observation mask."""
    return "all" if values == all_values else values


def check_completability() -> dict:
    """Check every mask and every assignment, matching all 512 grids per case.

    The zero-D audit is deliberately a separate universe; it is not used to
    classify unrestricted completions or to turn a failed claim into a pass.
    """
    d_zero_arrays = [array for array in _FULL_ARRAYS if _zero_interior_d(array)]
    potential_arrays = _potential_arrays()
    d_zero_set = set(d_zero_arrays)
    d_zero_dimension, d_zero_affine = _affine_profile(d_zero_arrays)
    # The additive universe contains zero and has dimension 2L-1. Calculate
    # its dimension as well, rather than assuming it in restricted codims.
    alternative = {
        "restricted_universe": "All full arrays with D(i,j)=0 for every interior plaquette",
        "potential_model": "X(i,j)=u(i) XOR v(j); 64 choices of vertex bits, 32 distinct X",
        "full_arrays": len(d_zero_arrays),
        "full_array_masks": d_zero_arrays,
        "distinct_potential_arrays": len(potential_arrays),
        "vertex_potential_assignments_examined": 1 << (2 * _L),
        "universes_equal": d_zero_arrays == potential_arrays,
        "universe_is_affine": d_zero_affine,
        "ambient_dimension": d_zero_dimension,
        "codim_definition": "5 - affine dimension of restricted solution set (not 9 - dimension)",
        "partial_configurations": 0,
        "completable_configurations": 0,
        "noncompletable_configurations": 0,
        "affine_solution_sets": 0,
        "affine_mismatches": 0,
        "cycle_constraint_mismatches": 0,
        "codimension_mismatches": 0,
        "solution_set_mismatches_against_potentials": 0,
        "total_mismatches": 0,
        "ambient_9_codimension_mismatches_among_completable": 0,
        "mismatch_details": [],
    }
    rows = [_count_row(k) for k in range(_N + 1)]
    mismatch_patterns = []
    rank_component_mismatches = []
    cycle_dimension_mismatches = []
    completion_count_mismatches = []
    first_codimension_witness = None
    first_cycle_witness = None
    full_array_comparisons = 0

    for mask in _FULL_ARRAYS:
        k = mask.bit_count()
        row = rows[k]
        row["observation_patterns"] += 1
        incidence_rank = rank(edge for cell, edge in enumerate(_EDGE_VECTORS) if mask & (1 << cell))
        components = _components(mask)
        if incidence_rank != 2 * _L - components:
            rank_component_mismatches.append({"observation_mask": mask,
                                              "incidence_rank": incidence_rank,
                                              "components": components})
        assignments = _submasks(mask)
        cycles = _cycle_masks(assignments)
        if cycles:
            row["cyclic_patterns"] += 1
        if len(cycles) != (1 << (k - incidence_rank)) - 1:
            cycle_dimension_mismatches.append({"observation_mask": mask,
                                              "incidence_rank": incidence_rank,
                                              "cycle_masks": cycles})

        affine_failures = []
        codim_failures = []
        cycle_failures = []
        any_failures = []
        # Exact actual profiles (count, span rank, affinity, number of cases).
        profiles: dict[tuple[int, int | None, bool], list[int]] = {}
        for values in assignments:
            row["partial_configurations"] += 1
            # Brute force, not a guessed formula: visit every full array.
            solutions = [array for array in _FULL_ARRAYS if array & mask == values]
            full_array_comparisons += len(_FULL_ARRAYS)
            exists = bool(solutions)
            row["completable_configurations"] += int(exists)
            if len(solutions) != 1 << (_N - k):
                completion_count_mismatches.append({"observation_mask": mask,
                                                    "observed_one_mask": values,
                                                    "actual_count": len(solutions),
                                                    "coordinate_formula_count": 1 << (_N - k)})
            dimension, affine = _affine_profile(solutions)
            profiles.setdefault((len(solutions), dimension, affine), []).append(values)
            row["affine_solution_sets"] += int(affine)
            bad_affine = exists and not affine
            bad_codim = exists and (dimension is None or _N - dimension != incidence_rank)
            violations = [cycle for cycle in cycles if (cycle & values).bit_count() % 2]
            satisfies_cycles = not violations
            row["cycle_satisfying_configurations"] += int(satisfies_cycles)
            # Comparing the actual completion predicate with the cycle
            # characterization (the other conjunct is ordinary consistency,
            # which brute force verifies independently for every assignment).
            bad_cycle = exists != satisfies_cycles
            if bad_affine:
                affine_failures.append(values)
                row["affine_mismatches"] += 1
            if bad_codim:
                codim_failures.append(values)
                row["codimension_mismatches"] += 1
            if bad_cycle:
                cycle_failures.append(values)
                row["cycle_constraint_mismatches"] += 1
            if bad_affine or bad_codim or bad_cycle:
                any_failures.append(values)
                row["total_mismatches"] += 1

            # Filter the already brute-forced full arrays by zero plaquettes.
            # Independently predict exact solutions using vertex potentials.
            restricted = [array for array in solutions if array in d_zero_set]
            predicted_restricted = [array for array in potential_arrays if array & mask == values]
            rexists = bool(restricted)
            rdimension, raffine = _affine_profile(restricted)
            alternative["partial_configurations"] += 1
            alternative["completable_configurations"] += int(rexists)
            alternative["noncompletable_configurations"] += int(not rexists)
            alternative["affine_solution_sets"] += int(raffine)
            rbad_affine = rexists and not raffine
            rbad_cycle = rexists != satisfies_cycles
            rbad_codim = rexists and (rdimension is None or d_zero_dimension is None
                                      or d_zero_dimension - rdimension != incidence_rank)
            rbad_set = restricted != predicted_restricted
            alternative["affine_mismatches"] += int(rbad_affine)
            alternative["cycle_constraint_mismatches"] += int(rbad_cycle)
            alternative["codimension_mismatches"] += int(rbad_codim)
            alternative["solution_set_mismatches_against_potentials"] += int(rbad_set)
            alternative["ambient_9_codimension_mismatches_among_completable"] += int(
                rexists and (rdimension is None or _N - rdimension != incidence_rank))
            if rbad_affine or rbad_cycle or rbad_codim or rbad_set:
                alternative["total_mismatches"] += 1
                alternative["mismatch_details"].append({
                    "observation_mask": mask, "observed_one_mask": values,
                    "actual_solution_masks": restricted, "predicted_solution_masks": predicted_restricted,
                    "affine": raffine, "dimension": rdimension, "incidence_rank": incidence_rank,
                    "violated_cycle_masks": violations,
                })
            if bad_codim and first_codimension_witness is None:
                first_codimension_witness = _witness(mask, values, solutions, dimension,
                                                    incidence_rank, components, cycles, violations, restricted)
            if bad_cycle and first_cycle_witness is None:
                first_cycle_witness = _witness(mask, values, solutions, dimension,
                                              incidence_rank, components, cycles, violations, restricted)

        if any_failures:
            mismatch_patterns.append({
                "observation_mask": mask,
                "observation_count": k,
                "observed_cells": [[cell // _L, cell % _L] for cell in range(_N) if mask & (1 << cell)],
                "components_including_isolates": components,
                "incidence_rank_gf2": incidence_rank,
                "cycle_space_dimension": k - incidence_rank,
                "nonempty_cycle_masks": cycles,
                "assignment_count": len(assignments),
                "actual_solution_profiles": [
                    {"completion_count": count, "span_dimension": dimension, "affine": affine,
                     "codimension_ambient_9": _N - dimension if dimension is not None else None,
                     "assignment_count": len(values),
                     "observed_one_masks": _compressed_assignments(values, assignments)}
                    for (count, dimension, affine), values in profiles.items()
                ],
                "affine_mismatch_count": len(affine_failures),
                "affine_mismatch_observed_one_masks": _compressed_assignments(affine_failures, assignments),
                "codimension_mismatch_count": len(codim_failures),
                "codimension_mismatch_observed_one_masks": _compressed_assignments(codim_failures, assignments),
                "cycle_constraint_mismatch_count": len(cycle_failures),
                "cycle_constraint_mismatch_observed_one_masks": _compressed_assignments(cycle_failures, assignments),
                "total_mismatch_count": len(any_failures),
                "total_mismatch_observed_one_masks": _compressed_assignments(any_failures, assignments),
            })

    totals = {key: sum(row[key] for row in rows) for key in rows[0] if key != "observation_count"}
    alternative["passed"] = (alternative["total_mismatches"] == 0 and alternative["universes_equal"]
                             and d_zero_dimension == 2 * _L - 1 and d_zero_affine)
    return {
        "L": _L,
        "primary_universe": "All 512 unrestricted binary 3x3 arrays; no condition on D",
        "incidence_rank_definition": "GF(2) rank of k observed-edge vectors over all 6 row/column vertices",
        "cycle_definition": "Even XOR of observations on every nonempty Eulerian observed-edge subset",
        "bit_encoding": "bit 3*i+j denotes cell (i,j); observation mask has 1 for known cells; "
                        "observed-one mask has 1 for observed cells with value 1",
        "mismatch_encoding": "Each listed observation mask groups its complete failing assignments. "
                             "The value 'all' denotes every submask v satisfying v & mask == v; "
                             "otherwise the listed observed-one masks are exact. The full completion "
                             "set is {x in [0,511] : x & mask == v}. All parity-violating cycles can "
                             "be recovered by testing odd popcount(v & cycle_mask).",
        "full_arrays": len(_FULL_ARRAYS),
        "full_array_comparisons": full_array_comparisons,
        **totals,
        "noncompletable_configurations": totals["partial_configurations"] - totals["completable_configurations"],
        "expected_mismatches": 0,
        "passed": totals["total_mismatches"] == 0,
        "by_observed_count": rows,
        "incidence_rank_vs_components_mismatches": rank_component_mismatches,
        "cycle_space_dimension_mismatches": cycle_dimension_mismatches,
        "unrestricted_completion_count_formula_mismatches": completion_count_mismatches,
        "mismatch_patterns": mismatch_patterns,
        "first_codimension_witness": first_codimension_witness,
        "first_cycle_witness": first_cycle_witness,
        "restricted_d_zero": alternative,
    }
