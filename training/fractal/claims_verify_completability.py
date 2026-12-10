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
        "fixed_d": check_fixed_d(),
    }


def _interior_d(array: int) -> int:
    """Four interior plaquettes, in row-major order, as a 4-bit field."""
    return sum(((array & corners).bit_count() % 2) << k for k, corners in enumerate(_CORNERS))


def _boundary(array: int) -> int:
    """Five boundary coordinates: X00, top diffs left-to-right, left diffs top-to-bottom."""
    result = array & 1
    for j in range(1, _L):
        result |= (((array >> j) ^ (array >> (j - 1))) & 1) << j
    for i in range(1, _L):
        result |= (((array >> (_L * i)) ^ (array >> (_L * (i - 1)))) & 1) << (_L - 1 + i)
    return result


def _from_field(d: int, boundary: int) -> int:
    """Independently reconstruct X from its five boundary bits and four D bits."""
    grid = [[0] * _L for _ in range(_L)]
    grid[0][0] = boundary & 1
    for j in range(1, _L):
        grid[0][j] = grid[0][j - 1] ^ ((boundary >> j) & 1)
    for i in range(1, _L):
        grid[i][0] = grid[i - 1][0] ^ ((boundary >> (_L - 1 + i)) & 1)
    for i in range(1, _L):
        for j in range(1, _L):
            bit = (d >> ((i - 1) * (_L - 1) + j - 1)) & 1
            grid[i][j] = bit ^ grid[i - 1][j] ^ grid[i][j - 1] ^ grid[i - 1][j - 1]
    return sum(grid[i][j] << (_L * i + j) for i in range(_L) for j in range(_L))


def _fixed_d_witness(d: int, base: int, mask: int, values: int, solutions: list[int],
                     pattern: dict, dimension: int | None) -> dict:
    relative = values ^ (base & mask)
    cycles = pattern["cycles"]
    incidence_rank, beta1 = pattern["rank"], pattern["beta1"]
    return {
        "interior_d_mask": d,
        "interior_d_grid": [[(d >> (2 * i + j)) & 1 for j in range(2)] for i in range(2)],
        "canonical_base_mask": base,
        "canonical_base_grid": _grid(511, base),
        "observation_mask": mask,
        "observation_count": mask.bit_count(),
        "observed_one_mask": values,
        "partial_grid": _grid(mask, values),
        "relative_observed_one_mask": relative,
        "relative_partial_grid": _grid(mask, relative),
        "incidence_rank_gf2": incidence_rank,
        "beta1_cycle_space_dimension": beta1,
        "cycle_masks": cycles,
        "observed_cycle_parities": [(values & cycle).bit_count() % 2 for cycle in cycles],
        "base_cycle_parities": [(base & cycle).bit_count() % 2 for cycle in cycles],
        "relative_cycle_parities": [(relative & cycle).bit_count() % 2 for cycle in cycles],
        "full_completion_count": len(solutions),
        "full_completion_masks": solutions,
        "example_full_completion": _grid(511, solutions[0]) if solutions else None,
        "completion_fiber_affine_dimension": dimension,
        "completion_fiber_codimension_in_5": 5 - dimension if dimension is not None else None,
        "completion_fiber_codimension_in_9": 9 - dimension if dimension is not None else None,
        "observation_image_dimension": pattern["image_dimension"],
        "observation_image_codimension_in_k": mask.bit_count() - pattern["image_dimension"],
        "relative_solution_masks": pattern["flat_by_values"][relative],
        "observed_one_masks_in_projected_image": sorted(v ^ (base & mask) for v in pattern["image"]),
    }


def check_fixed_d() -> dict:
    """Enumerate the fixed-D version, distinguishing fibers from edge images.

    Each D coset is independently obtained by scanning all 512 full arrays;
    then every partial configuration is matched against *all 32* members.
    Every possible boundary representative is checked against that coset.
    Redundant base-relative cases are covered by an exact finite relabeling
    audit: each of the 32 flat shifts, each observation mask, and every
    assignment is checked once, then reused for all D and boundary choices.
    """
    flat = [x for x in _FULL_ARRAYS if _interior_d(x) == 0]
    pattern_data = []
    mismatch_patterns = []
    relabeling_mismatches = []
    relabeling_pairs = 0
    shift_cycle_offset_checks = 0
    shift_cycle_offset_mismatches = []
    flat_shift_permutation_mismatches = []
    for shift in flat:
        if sorted(x ^ shift for x in flat) != flat:
            flat_shift_permutation_mismatches.append(shift)

    # Precompute all relative observation fibers and every graph cycle test.
    # All 32 possible changes of representative are audited against these
    # exact sets for every observation/assignment, including empty fibers.
    for mask in _FULL_ARRAYS:
        k = mask.bit_count()
        assignments = _submasks(mask)
        cycles = _cycle_masks(assignments)
        incidence_rank = rank(edge for cell, edge in enumerate(_EDGE_VECTORS) if mask & (1 << cell))
        beta1 = k - incidence_rank
        flat_by_values: dict[int, list[int]] = {v: [] for v in assignments}
        for x in flat:
            flat_by_values[x & mask].append(x)
        image = [v for v in assignments if flat_by_values[v]]
        image_dimension, image_affine = _affine_profile(image)
        cycle_pass = {v for v in assignments if all((v & cycle).bit_count() % 2 == 0 for cycle in cycles)}
        for shift in flat:
            shift_values = shift & mask
            # Every individual cycle RHS is invariant, not merely the
            # conjunction of cycle predicates. XOR by the flat shift changes
            # each cycle parity by its (zero) offset.
            for cycle in cycles:
                shift_cycle_offset_checks += 1
                if (shift_values & cycle).bit_count() % 2:
                    shift_cycle_offset_mismatches.append({
                        "flat_shift_mask": shift, "observation_mask": mask, "cycle_mask": cycle,
                    })
            for relative in assignments:
                relabeling_pairs += 1
                relabeled = relative ^ shift_values
                old_fiber = flat_by_values[relative]
                new_fiber = flat_by_values[relabeled]
                # New representative B'=B XOR shift: relative solution F'
                # is F XOR shift. Then B' XOR F'=B XOR F exactly.
                translated = sorted(x ^ shift for x in old_fiber)
                same_cycles = (relative in cycle_pass) == (relabeled in cycle_pass)
                if translated != new_fiber or not same_cycles:
                    relabeling_mismatches.append({
                        "flat_shift_mask": shift, "observation_mask": mask,
                        "old_relative_observed_one_mask": relative,
                        "new_relative_observed_one_mask": relabeled,
                        "old_fiber": old_fiber, "translated_old_fiber": translated,
                        "new_fiber": new_fiber, "same_cycle_predicate": same_cycles,
                    })
        # Compact, exact mismatch ledger shared by all D. Translate the
        # relative assignment list by a per-D canonical base projection.
        ledger = {
            "observation_mask": mask,
            "observed_cells": [[i // 3, i % 3] for i in range(9) if mask & (1 << i)],
            "observation_count": k,
            "incidence_rank_gf2": incidence_rank,
            "beta1_cycle_space_dimension": beta1,
            "nonempty_cycle_masks": cycles,
            "image_dimension": image_dimension,
            "image_affine": image_affine,
            "relative_completable_observed_one_masks": _compressed_assignments(image, assignments),
            "relative_completable_assignment_count": len(image),
            "fiber_beta1_mismatch_D_masks": [],
            "fiber_beta1_mismatch_case_count": 0,
            "unshifted_cycle_mismatch_D_masks": [],
            "unshifted_cycle_mismatch_case_count": 0,
        }
        pattern_data.append({
            "mask": mask, "k": k, "assignments": assignments, "cycles": cycles,
            "rank": incidence_rank, "beta1": beta1, "flat_by_values": flat_by_values,
            "image": image, "image_dimension": image_dimension, "cycle_pass": cycle_pass,
            "ledger": ledger,
        })

    per_d = []
    corrected_mismatch_details = []
    ledger_mismatch_details = []
    base_mismatch_details = []
    first_beta1_witness = None
    first_cyclic_beta1_witness = None
    first_nonzero_d_shifted_cycle_witness = None
    all_arrays_scanned = 0
    base_translation_checks = 0
    for d in range(1 << len(_CORNERS)):
        # The brute-force membership oracle does not rely on reconstruction.
        coset = [x for x in _FULL_ARRAYS if _interior_d(x) == d]
        all_arrays_scanned += len(_FULL_ARRAYS)
        bases = [_from_field(d, boundary) for boundary in range(32)]
        base = bases[0]
        shifts_seen = []
        for boundary, representative in enumerate(bases):
            shift = representative ^ base
            shifts_seen.append(shift)
            translated = sorted(representative ^ f for f in flat)
            base_translation_checks += len(flat)
            if (_boundary(representative) != boundary or _interior_d(representative) != d
                    or translated != coset or shift not in flat):
                base_mismatch_details.append({
                    "interior_d_mask": d, "boundary_mask": boundary, "base_mask": representative,
                    "decoded_boundary": _boundary(representative), "decoded_d": _interior_d(representative),
                    "xor_coset": translated, "brute_force_coset": coset, "relative_shift_mask": shift,
                })
        if sorted(bases) != coset or sorted(shifts_seen) != flat:
            base_mismatch_details.append({
                "interior_d_mask": d, "bases": bases, "brute_force_coset": coset,
                "base_shifts": shifts_seen, "expected_flat_shifts": flat,
            })

        row = {
            "interior_d_mask": d,
            "canonical_base_mask": base,
            "canonical_base_grid": _grid(511, base),
            "all_boundary_base_masks": bases,
            "full_coset_masks": coset,
            "coset_member_count": len(coset),
            "boundary_choices": len(bases),
            "partial_configurations": 0,
            "full_member_comparisons": 0,
            "completable_configurations": 0,
            "noncompletable_configurations": 0,
            "affine_solution_sets": 0,
            "completion_affine_mismatches": 0,
            "completion_count_mismatches": 0,
            "completion_fiber_incidence_rank_mismatches": 0,
            "completion_fiber_beta1_mismatches": 0,
            "completion_fiber_beta1_mismatch_patterns": 0,
            "completion_ambient_9_rank_mismatches": 0,
            "completion_ambient_9_beta1_mismatches": 0,
            "shifted_cycle_mismatches": 0,
            "unshifted_cycle_mismatches": 0,
            "unshifted_cycle_false_positives": 0,
            "unshifted_cycle_false_negatives": 0,
            "solution_set_mismatches_against_relative_flat": 0,
            "observation_image_patterns": 0,
            "observation_image_affine_mismatches": 0,
            "observation_image_incidence_rank_mismatches": 0,
            "observation_image_beta1_mismatches": 0,
            "observation_image_set_mismatches_against_relative_flat": 0,
        }
        for pattern in pattern_data:
            mask, k, assignments = pattern["mask"], pattern["k"], pattern["assignments"]
            incidence_rank, beta1 = pattern["rank"], pattern["beta1"]
            projected_base = base & mask
            image = sorted({x & mask for x in coset})
            image_dim, image_affine = _affine_profile(image)
            predicted_image = sorted(v ^ projected_base for v in pattern["image"])
            bad_image_affine = not image_affine
            bad_image_rank = image_dim != incidence_rank
            bad_image_beta1 = image_dim is None or k - image_dim != beta1
            bad_image_set = image != predicted_image
            row["observation_image_patterns"] += 1
            row["observation_image_affine_mismatches"] += int(bad_image_affine)
            row["observation_image_incidence_rank_mismatches"] += int(bad_image_rank)
            row["observation_image_beta1_mismatches"] += int(bad_image_beta1)
            row["observation_image_set_mismatches_against_relative_flat"] += int(bad_image_set)
            if bad_image_affine or bad_image_rank or bad_image_beta1 or bad_image_set:
                corrected_mismatch_details.append({
                    "interior_d_mask": d, "observation_mask": mask, "image": image,
                    "predicted_image": predicted_image, "image_dimension": image_dim,
                    "image_affine": image_affine, "incidence_rank": incidence_rank, "beta1": beta1,
                })

            beta1_mismatch_values = []
            raw_cycle_mismatch_values = []
            for values in assignments:
                row["partial_configurations"] += 1
                solutions = [x for x in coset if x & mask == values]
                row["full_member_comparisons"] += len(coset)
                relative = values ^ projected_base
                predicted_solutions = sorted(base ^ f for f in pattern["flat_by_values"][relative])
                exists = bool(solutions)
                dimension, affine = _affine_profile(solutions)
                shifted_cycle = relative in pattern["cycle_pass"]
                unshifted_cycle = values in pattern["cycle_pass"]
                bad_affine = exists and not affine
                bad_rank = exists and (dimension is None or 5 - dimension != incidence_rank)
                bad_beta1 = exists and (dimension is None or 5 - dimension != beta1)
                bad_count = len(solutions) != ((1 << (5 - incidence_rank)) if shifted_cycle else 0)
                bad_set = solutions != predicted_solutions
                bad_shifted = exists != shifted_cycle
                bad_unshifted = exists != unshifted_cycle
                row["completable_configurations"] += int(exists)
                row["noncompletable_configurations"] += int(not exists)
                row["affine_solution_sets"] += int(affine)
                row["completion_affine_mismatches"] += int(bad_affine)
                row["completion_count_mismatches"] += int(bad_count)
                row["completion_fiber_incidence_rank_mismatches"] += int(bad_rank)
                row["completion_fiber_beta1_mismatches"] += int(bad_beta1)
                row["completion_ambient_9_rank_mismatches"] += int(exists and 9 - dimension != incidence_rank)
                row["completion_ambient_9_beta1_mismatches"] += int(exists and 9 - dimension != beta1)
                row["shifted_cycle_mismatches"] += int(bad_shifted)
                row["unshifted_cycle_mismatches"] += int(bad_unshifted)
                row["unshifted_cycle_false_positives"] += int(unshifted_cycle and not exists)
                row["unshifted_cycle_false_negatives"] += int(exists and not unshifted_cycle)
                row["solution_set_mismatches_against_relative_flat"] += int(bad_set)
                if bad_affine or bad_rank or bad_count or bad_set or bad_shifted:
                    corrected_mismatch_details.append({
                        **_fixed_d_witness(d, base, mask, values, solutions, pattern, dimension),
                        "predicted_solutions": predicted_solutions,
                        "shifted_cycle": shifted_cycle, "affine": affine,
                    })
                if bad_beta1:
                    beta1_mismatch_values.append(values)
                    if first_beta1_witness is None:
                        first_beta1_witness = _fixed_d_witness(d, base, mask, values, solutions, pattern, dimension)
                    if beta1 and first_cyclic_beta1_witness is None:
                        first_cyclic_beta1_witness = _fixed_d_witness(d, base, mask, values, solutions, pattern, dimension)
                if bad_unshifted:
                    raw_cycle_mismatch_values.append(values)
                    if d and exists and not unshifted_cycle and first_nonzero_d_shifted_cycle_witness is None:
                        first_nonzero_d_shifted_cycle_witness = _fixed_d_witness(d, base, mask, values, solutions, pattern, dimension)

            # Validate that the compact ledger decodes to exactly the lists
            # collected by brute force for this D and mask (not just counts).
            ledger_beta1 = predicted_image if incidence_rank != beta1 else []
            ledger_raw = sorted(set(predicted_image) ^ set(pattern["cycle_pass"]))
            if beta1_mismatch_values != ledger_beta1 or raw_cycle_mismatch_values != ledger_raw:
                ledger_mismatch_details.append({
                    "interior_d_mask": d, "observation_mask": mask,
                    "actual_fiber_beta1_mismatch_values": beta1_mismatch_values,
                    "ledger_fiber_beta1_mismatch_values": ledger_beta1,
                    "actual_unshifted_cycle_mismatch_values": raw_cycle_mismatch_values,
                    "ledger_unshifted_cycle_mismatch_values": ledger_raw,
                })
            ledger = pattern["ledger"]
            if beta1_mismatch_values:
                row["completion_fiber_beta1_mismatch_patterns"] += 1
                ledger["fiber_beta1_mismatch_D_masks"].append(d)
                ledger["fiber_beta1_mismatch_case_count"] += len(beta1_mismatch_values)
            if raw_cycle_mismatch_values:
                ledger["unshifted_cycle_mismatch_D_masks"].append(d)
                ledger["unshifted_cycle_mismatch_case_count"] += len(raw_cycle_mismatch_values)
        per_d.append(row)

    for pattern in pattern_data:
        ledger = pattern["ledger"]
        if ledger["fiber_beta1_mismatch_case_count"] or ledger["unshifted_cycle_mismatch_case_count"]:
            mismatch_patterns.append(ledger)
    counter_keys = [key for key in per_d[0] if isinstance(per_d[0][key], int)
                    and key not in ("interior_d_mask", "canonical_base_mask")]
    totals = {key: sum(row[key] for row in per_d) for key in counter_keys}
    relabeling_ok = (not relabeling_mismatches and not flat_shift_permutation_mismatches
                     and not shift_cycle_offset_mismatches)
    base_ok = not base_mismatch_details
    representative_counts = None
    if base_ok and relabeling_ok:
        representative_counts = {
            "total": totals["partial_configurations"] * len(flat),
            "completable": totals["completable_configurations"] * len(flat),
            "noncompletable": totals["noncompletable_configurations"] * len(flat),
            "shifted_cycle_mismatches": totals["shifted_cycle_mismatches"] * len(flat),
            "completion_affine_mismatches": totals["completion_affine_mismatches"] * len(flat),
            "completion_fiber_beta1_mismatches": totals["completion_fiber_beta1_mismatches"] * len(flat),
            "completion_fiber_incidence_rank_mismatches": totals["completion_fiber_incidence_rank_mismatches"] * len(flat),
            "observation_image_pattern_cases": totals["observation_image_patterns"] * len(flat),
            "observation_image_beta1_mismatches": totals["observation_image_beta1_mismatches"] * len(flat),
            "unshifted_cycle_mismatches": totals["unshifted_cycle_mismatches"] * len(flat),
        }
    return {
        "model": "For each of the 16 fixed four-bit interior D fields, its 32-array affine coset",
        "boundary_encoding": "5 bits: X00, two row-0 XOR differences, two column-0 XOR differences",
        "D_encoding": "4 bits: D(1,1), D(1,2), D(2,1), D(2,2), in that order, LSB first",
        "fiber_codimension_definition": "5 - dimension of nonempty completion fiber, equals GF(2) incidence rank r",
        "image_codimension_definition": "k - dimension of observation image in F2^k, equals beta1 = k - r",
        "shifted_cycle_rule": "For any representative B with fixed D, require even XOR on every cycle of observed values XOR (B & observation_mask)",
        "ledger_encoding": "Grouped by observation mask. Let I be relative_completable_observed_one_masks (all = all submasks of observation_mask). "
                           "For each listed fiber_beta1_mismatch_D_masks entry, all and only mismatching observed-one masks are "
                           "v XOR (per_D canonical_base_mask & observation_mask) for v in I. For each unshifted_cycle_mismatch_D_masks "
                           "entry, the exact mismatching observed-one masks are the symmetric difference between I and that translated set. "
                           "This ledger was decoded and compared with the individually encountered brute-force mismatch lists for every D and mask. "
                           "Complete solution sets can be recovered from per_D full_coset_masks by filtering x & observation_mask == observed_one_mask.",
        "D_fields": len(per_d),
        "full_array_membership_checks": all_arrays_scanned,
        "base_xor_flat_member_checks": base_translation_checks,
        "base_coset_mismatch_details": base_mismatch_details,
        "flat_shift_permutation_mismatch_masks": flat_shift_permutation_mismatches,
        "flat_shift_cycle_offset_checks": shift_cycle_offset_checks,
        "flat_shift_cycle_offset_mismatch_details": shift_cycle_offset_mismatches,
        "relative_shift_case_pairs_directly_checked": relabeling_pairs,
        "relative_shift_case_pair_mismatch_details": relabeling_mismatches,
        "representative_case_pairs_covered_by_verified_relabeling": (
            totals["partial_configurations"] * len(flat) if base_ok and relabeling_ok else 0),
        "representative_case_counts_derived_by_verified_relabeling": representative_counts,
        "representative_case_coverage_method": "Each of 512 bases equals its canonical base XOR a verified flat shift. "
                                               "Its entire translated 32-member coset is compared to brute force. All flat shifts "
                                               "and partial cases are enumerated once with equality of translated fibers and cycle predicates; "
                                               "every individual cycle parity offset is also checked. "
                                               "The remaining representative-case pairs are covered by this exact relabeling, not additional full-array scans.",
        **totals,
        "distinct_D_case_pairs": totals["partial_configurations"],
        "corrected_characterization_passed": base_ok and relabeling_ok and not corrected_mismatch_details and not ledger_mismatch_details,
        "asserted_completion_fiber_beta1_passed": totals["completion_fiber_beta1_mismatches"] == 0,
        "corrected_mismatch_details": corrected_mismatch_details,
        "ledger_mismatch_details": ledger_mismatch_details,
        "mismatch_patterns": mismatch_patterns,
        "first_beta1_witness": first_beta1_witness,
        "first_cyclic_beta1_witness": first_cyclic_beta1_witness,
        "first_nonzero_d_shifted_cycle_witness": first_nonzero_d_shifted_cycle_witness,
        "per_D": per_d,
    }
