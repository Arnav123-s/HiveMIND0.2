"""Render the measured claims audit; the JSON retains the full exact evidence."""
from __future__ import annotations

from shlex import join


def _table(headers, rows):
    return ["| " + " | ".join(map(str, headers)) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows), ""]


def _verdict(passed):
    return "PASS" if passed else "FAIL"


def _coords(coords):
    return ", ".join(f"({i},{j})" for i, j in coords) or "∅"


def _rows(rows):
    return " / ".join(rows)


def _order(result):
    lines = ["## 1. Order of P — " + _verdict(result["passed"]), "",
             "Pack the boundary and interior back into an L×L field at their natural coordinates. "
             "Use zero outside the top and left edges: P(X)[i,j] = X[i,j] ⊕ X[i−1,j] ⊕ "
             "X[i,j−1] ⊕ X[i−1,j−1]. This is the user's boundary definition at i=0 or j=0. "
             "It is an endomorphism over GF(2), not a permutation of serialized codec bits.", "",
             result["method"], "",
             f"Enumerated **{result['total_basis_vectors']:,}** basis vectors across every L=2,…,16, "
             f"{result['total_basis_power_comparisons']:,} basis/power comparisons and "
             f"{result['total_P_applications']:,} literal P applications. "
             f"Identity-claim/repo-check mismatches: **{result['mismatch_count']}**.", ""]
    lines += _table(("L", "Basis vectors", "Expected order", "Observed order", "Nonidentity basis counts (power: count)"),
                    ((L, r["basis_vectors"], r["target_order"], r["observed_order"],
                      ", ".join(f"{p['power']}: {p['nonidentity_basis_count']}" for p in r["tested_powers"]))
                     for L, r in sorted(result["by_L"].items(), key=lambda x: int(x[0]))))
    largest = result["by_L"]["16"]
    if largest["repo_crosscheck"]:
        cross = largest["repo_crosscheck"]
        lines += [f"Cross-check against the pinned `round6_part_b.transform`: "
                  f"{cross['basis_vectors_checked']} L=16 basis vectors, {cross['mismatch_count']} mismatches "
                  "after converting the dense field to boundary bits and sorted interior-one positions.", ""]
    lines += ["The nonzero counts at smaller powers are required counterexamples to premature identity, not failures. "
              "For example, at L=16 the one at (0,0) gives the following one-valued support (all other entries zero):", ""]
    lines += _table(("Power", "Input one positions", "Output one positions"),
                    ((p["power"], _coords(p["first_nonidentity_witness"]["input_ones"]),
                      _coords(p["first_nonidentity_witness"]["output_ones"]))
                     for p in largest["tested_powers"] if p["first_nonidentity_witness"]))
    lines += ["The JSON records the first witness at every nonidentity power for every L, plus all unexpected "
              "basis mismatches if any. Since the target power is the identity, the order must divide that power; "
              "excluding every smaller power of two determines the exact order, not merely an upper bound.", ""]
    discriminator = result["convention_discriminator"]
    zero, one = discriminator["zero_based"], discriminator["one_based"]
    lines += ["### Addition 1. Convention discriminator — L=4, E₁₁", "",
              discriminator["method"], "", discriminator["coordinate_note"], "",
              f"The extra checks use {discriminator['P_applications']} literal P applications. Under the brief's "
              "zero-based indexing, the input has a single one in the second row and second column. Here are the full arrays:", ""]
    for exponent in ("4", "8"):
        lines += [f"**P^{exponent} E₁₁**:", "", "```text", *zero["powers"][exponent]["output_rows"], "```", ""]
    lines += ["Both outputs are exactly **E₁₁ alone**. As zero-based arrays, E₃₄ and E₄₃ do not exist at L=4. "
              "If the competing expression was intended in one-based indexing, we also evaluated that interpretation "
              "without changing the operator:", ""]
    lines += _table(("One-based convention", "Explicit array (rows separated by /)"), (
        ("Input E₁₁", _rows(one["input_rows"])),
        ("P^4 E₁₁", _rows(one["powers"]["4"]["output_rows"])),
        ("P^8 E₁₁", _rows(one["powers"]["8"]["output_rows"])),
        ("E₁₁ + E₃₄ + E₄₃ (competing candidate)", _rows(one["candidate_rows"])),
    ))
    lines += [f"The one-based competing candidate differs from each output at zero-based positions "
              f"{_coords(one['powers']['4']['candidate_differing_cells_zero_based'])}. "
              "Thus the stated boundary convention gives identity at both exponents, not the three-cell candidate. "
              "The result follows from the operator actually used; no alternative boundary was silently imposed.", ""]
    return lines


def _squared(result):
    lines = ["## 2. P squared — " + _verdict(result["passed"]) + " (specified zero-padding)", "",
             result["span_two_rule"], "", result["method"], "", result["random_generation"] + ".", "",
             f"Total {result['total_random_arrays']} random arrays and {result['total_basis_vectors']} basis vectors; "
             f"**{result['mismatch_count']} mismatches** with the chosen rule.", ""]
    lines += _table(("L", "Seed", "Random tested", "Random mismatches", "Basis tested", "Basis mismatches",
                     "Alt rim: random mismatches", "Alt rim: basis mismatches"),
                    ((L, r["seed"], r["random_arrays"], r["random_mismatch_count"], r["basis_vectors"],
                      r["basis_mismatch_count"], r["alternative_mixed_boundary"]["random_disagreements"],
                      r["alternative_mixed_boundary"]["basis_disagreements"])
                     for L, r in sorted(result["by_L"].items(), key=lambda x: int(x[0]))))
    lines += ["**Boundary ambiguity.** " + result["ambiguity"], ""]
    witness = result["by_L"]["4"]["alternative_mixed_boundary"]["first_disagreement"]
    if witness:
        lines += ["Explicit L=4 counterexample to the mixed rim interpretation, with each array shown row by row:", "",
                  f"- X: `{_rows(witness['input_rows'])}`",
                  f"- P²(X): `{_rows(witness['P_squared_rows'])}`",
                  f"- Alternative rim: `{_rows(witness['mixed_boundary_rows'])}`",
                  f"- Differing positions: {_coords(witness['differing_cells'])}.", ""]
    lines += ["The agreement is exact on the tested bases, not merely statistical agreement on random inputs. "
              "The algebra explains the result: writing row/column shifts as Sᵣ and S꜀, P=(I+Sᵣ)(I+S꜀); "
              "the shifts commute and all cross terms cancel upon squaring over GF(2).", ""]
    return lines


def _rank_table(suite):
    return _table(("p", "q", "Count matrix", "Bound", "Max rank", "First max sample", "Mismatches / cases"),
                  ((r["p"], r["q"], "×".join(map(str, r["matrix_shape"])), r["bound"], r["max_rank"],
                    r["max_rank_sample_id"], f"{r['mismatch_count']}/{r['cases_checked']}") for r in suite["by_p_q"]))


def _clipped_table(size, suite):
    shapes = {(r["p"], r["q"]): f"{r['max_rank']}/{r['mismatch_count']}" for r in suite["by_p_q"]}
    return _table(("p \\ q", *range(1, size + 1)),
                  ((p, *(shapes.get((p, q), "—") for q in range(1, size + 1))) for p in range(1, size + 1)))


def _rank(result):
    lines = ["## 4. Rank bound — " + result["status"] + " (clarified p,q = count matrix dimensions)", "",
             "The addition confirms p,q mean the numbers of block rows and block columns, so the original "
             "rank(C)≤2+min(p,q) is vacuous. We retain the block-cell-size interpretation as a separate "
             "ambiguity audit; its failures are not failures of the clarified claim.", "",
             result["primary_definition"], "", f"Rank over {result['rank_field']}, using {result['rank_algorithm']}. "
             "Every block count is a direct integer sum; no floating-point tolerance or numerical rank estimate is used.", ""]
    for record in result["by_size"]:
        size = record["L"]
        exact, clipped, alternate = (record[key] for key in
                                     ("equal_tilings", "edge_clipped_extra_tilings", "block_grid_shape_labels"))
        lines += [f"### L={size}", "",
                  f"Seed `{record['seed']}`, {record['structured_samples']} structured arrays and "
                  f"{record['random_samples']} random binary arrays; identical sample pool for all partitions. "
                  f"All {exact['partition_shapes']} divisor pairs, {exact['cases_checked']:,} total checks, "
                  f"**{exact['mismatch_count']:,} mismatches under the block-cell-size labels**. "
                  f"All {clipped['partition_shapes']} additional edge-clipped pairs, {clipped['cases_checked']:,} checks, "
                  f"**{clipped['mismatch_count']:,} mismatches** (separate alternative).", "",
                  "Alternate labels (block dimensions in cells): maximum observed rank for every equal tiling.", ""]
        lines += _rank_table(exact)
        identity = next((r for r in exact["mismatches"] if r["sample_id"] == "identity" and r["p"] == r["q"] == 1), None)
        if identity:
            lines += [f"**Counterexample under block-cell-size labels:** X=I_{size}, p=q=1, so C=X and rank={identity['rank']} "
                      f"> {identity['bound']}. Exact count matrix (row strings): "
                      f"`{_rows([''.join(map(str, row)) for row in identity['count_matrix']])}`.", ""]
        lines += ["Extra clipped-edge cases. Each entry is **max rank / mismatch count** out of the same sample pool; "
                  "— marks a divisor pair already included in the preceding table.", ""]
        lines += _clipped_table(size, clipped)
        lines += [f"Clarified p,q = number of block rows/columns: {alternate['cases_checked']:,} relabelled "
                  f"checks, {alternate['mismatch_count']} mismatches. This bound is weaker than the dimension bound "
                  "rank(C)≤min(p,q); it is tautological regardless of the sample. Maxima for each alternative pair:", ""]
        lines += _rank_table(alternate)
    lines += ["Every tested matrix's rank (in sample order), all original arrays, and **every** rank-bound mismatch "
              "with its complete count matrix, sample ID, block dimensions, exact rank and asserted bound are in the JSON.", "",
              "Clipping variant: " + result["edge_clipped_definition"], "",
              "Clarified labels: " + result["block_shape_alternative"], "",
              "Scope not enumerated: " + result["not_enumerated"], ""]
    lines += ["### Addition 2. Substantive defect-rank bound — " + result["status"], "",
              result["clarified_definition"], "",
              "All equal and edge-clipped partitions evaluated above are reused, with the identical arrays and exact "
              "computed count-matrix ranks. For each array independently enumerate all (L−1)² interior corners and "
              "count the nonzero D entries, then compare the measured rank against min(p,q,k+2). For every tiling we "
              "also check the original vacuous 2+min(p,q) bound with the correct dimension labels.", ""]
    lines += _table(("L", "Partitions", "Matrix shapes", "Cases", "Vacuous mismatches", "Defect-bound mismatches",
                     "Tight cases", "Defect cap active", "Active and tight"),
                    ((r["L"], r["defect_rank_bound"]["block_size_pairs"], r["defect_rank_bound"]["matrix_shapes"],
                      r["defect_rank_bound"]["cases_checked"], r["defect_rank_bound"]["vacuous_bound_mismatch_count"],
                      r["defect_rank_bound"]["mismatch_count"], r["defect_rank_bound"]["tight_cases"],
                      r["defect_rank_bound"]["substantive_cases"], r["defect_rank_bound"]["substantive_tight_cases"])
                     for r in result["by_size"]))
    lines += ["‘Defect cap active’ counts cases with k+2 < min(p,q), rather than counting shape-only checks as evidence "
              "for the substantive bound. ‘Active and tight’ additionally means rank(C)=k+2. The JSON retains each source "
              "array's k and all defect coordinates and every individual tiling's per-sample ranks, k values, bounds and "
              "mismatch records. Because different clipped block sizes can produce the same dimensions, the tables below "
              "aggregate every such tiling by its actual (p,q); bound ranges reflect different k values, not an approximate rank.", ""]
    for r in result["by_size"]:
        lines += [f"#### L={r['L']} — maximum observed rank by actual count matrix shape", ""]
        lines += _table(("p", "q", "Tilings", "Cases", "Max rank", "Min–max bound", "Defect cap active", "Tight active", "Mismatches"),
                        ((v["p"], v["q"], len(v["block_size_pairs"]), v["cases_checked"], v["max_rank"],
                          f"{v['min_bound']}–{v['max_bound']}", v["substantive_cases"], v["substantive_tight_cases"],
                          v["mismatch_count"]) for v in r["defect_rank_bound"]["by_p_q"]))
    w = result["tight_example_L3"]
    lines += ["#### Required L=3 one-defect witness", "",
              f"Input and singleton-block count matrix C (p=q={w['p']}, each block 1×1):", "", "```text",
              *w["rows"], "```", "",
              f"Defect positions (zero-based): {_coords(w['defect_positions'])}; k={w['k']}. "
              f"All other interior plaquettes are zero. Exact rational rank **{w['rank']}**, determinant {w['determinant']}, "
              f"bound min({w['p']},{w['q']},{w['k']}+2)={w['bound']}; tight: {w['tight']}. "
              "The asserted rank exactly 3 is verified, including a nonzero determinant certificate.", "",
              "**Why the defect bound is substantive.** This argument explains, rather than replaces, the exact enumeration. "
              "Let S[i,j]=(−1)^X[i,j]. If row i contains no nonzero interior plaquettes, then the XOR difference "
              "between rows i and i−1 is constant across columns, making S[i,:]=±S[i−1,:]. Thus the sign matrix rank "
              "is at most one plus the number of defect-bearing rows, at most k+1. Since X=(J−S)/2 for the all-ones "
              "matrix J, rank(X)≤k+2. Block sums can be written as C=A X Bᵀ with row/column grouping indicator matrices; "
              "rank(C)≤min(p,q,rank(X)). This algebra applies even to nonuniform row and column groupings, but the numerical "
              "enumeration above is limited to the stated aligned equal and clipped partitions.", ""]
    return lines


def _partial_rows(grid):
    return _rows(["".join("?" if v is None else str(v) for v in row) for row in grid])


def _completability(result):
    restricted = result["restricted_d_zero"]
    lines = ["## 3. Deciding test — " + _verdict(result["passed"]) + " for all 512 full arrays", "",
             f"**Universe:** {result['primary_universe']}. For every observation mask (512 subsets) and every "
             f"assignment of its observed bits, the program visited every one of the {result['full_arrays']} full arrays, "
             f"checking `(full & observation_mask) == observed_one_mask`. This is {result['partial_configurations']:,} "
             f"partial configurations and **{result['full_array_comparisons']:,}** matching comparisons, not a sampling run.", "",
             "For each actual nonempty solution set, translate by one completion, calculate the GF(2) rank of all "
             "translated arrays, and check cardinality equals 2^rank; this proves that the set equals its affine span. "
             "Assess codimension in the nine-dimensional raw array space. Independently rank the observed-edge incidence "
             "vectors in GF(2)^6 and enumerate all nonempty observed edge subsets of even degree at every vertex "
             "(all cycle-space elements, including six-cycles, not just observed 2×2 squares). Compare actual existence "
             "with even XOR around each of these subsets. Incidence rank r=6−c is also cross-checked by connected components c, "
             "including all isolated vertices. No separate definition of β is supplied: the concrete rank claim is what is tested. "
             "If β denotes the component count, β−1 would be the dimension of the nonempty solution space *within* the additive model, "
             "not its codimension.", "",
             f"**Expected:** {result['expected_mismatches']} mismatches. **Actual union of mismatching partial configurations: "
             f"{result['total_mismatches']:,} of {result['partial_configurations']:,}.**", ""]
    lines += _table(("Assertion", "Count"), (
        ("Unrestricted completable cases", f"{result['completable_configurations']:,}"),
        ("Unrestricted noncompletable cases", f"{result['noncompletable_configurations']:,}"),
        ("Affine (nonempty) solution sets", f"{result['affine_solution_sets']:,}"),
        ("Affine mismatches", result["affine_mismatches"]),
        ("Incidence-codimension mismatches", f"{result['codimension_mismatches']:,}"),
        ("Assignments satisfying every observed cycle constraint", f"{result['cycle_satisfying_configurations']:,}"),
        ("Cycle-completability equivalence mismatches", f"{result['cycle_constraint_mismatches']:,}"),
        ("Union of mismatches (not sum; predicates overlap)", f"{result['total_mismatches']:,}"),
        ("Observation patterns with cycles", f"{result['cyclic_patterns']}/{result['observation_patterns']}"),
        ("Incidence rank vs components cross-check mismatches", len(result["incidence_rank_vs_components_mismatches"])),
        ("Cycle-space dimension cross-check mismatches", len(result["cycle_space_dimension_mismatches"])),
        ("Completion-count formula cross-check mismatches", len(result["unrestricted_completion_count_formula_mismatches"])),
    ))
    lines += ["Breakdown by number k of observed cells:", ""]
    lines += _table(("k", "Patterns", "Cyclic patterns", "Assignments", "Completable", "Cycle-satisfying", "Affine mismatches",
                     "Codim mismatches", "Cycle mismatches", "Any mismatch"),
                    ((r["observation_count"], r["observation_patterns"], r["cyclic_patterns"], r["partial_configurations"],
                      r["completable_configurations"], r["cycle_satisfying_configurations"], r["affine_mismatches"],
                      r["codimension_mismatches"], r["cycle_constraint_mismatches"], r["total_mismatches"])
                     for r in result["by_observed_count"]))
    for title, key in (("Codimension counterexample (cycle parity even)", "first_codimension_witness"),
                       ("Completability counterexample (cycle parity odd)", "first_cycle_witness")):
        w = result[key]
        if w:
            lines += [f"### {title}", "",
                      f"Partial (rows separated by `/`, `?` unobserved): `{_partial_rows(w['partial_grid'])}`. "
                      f"Observation mask {w['observation_mask']}, observed-one mask {w['observed_one_mask']}, graph rank "
                      f"{w['incidence_rank_gf2']}, component count {w['components_including_isolates']}, cycle masks "
                      f"`{w['cycle_masks']}`, violated masks `{w['violated_cycle_masks']}`.", "",
                      f"Brute force found {w['full_completion_count']} unrestricted solutions, including "
                      f"`{_partial_rows(w['example_full_completion'])}`. Actual affine dimension {w['affine_dimension']}, "
                      f"codimension **{w['actual_codimension_ambient_9']}** versus claim **{w['predicted_incidence_codimension']}**. "
                      f"Complete list of full-array masks: `{w['full_completion_masks']}`. "
                      f"Under the *different* D=0 restriction there are {w['restricted_d_zero_completion_count']} completions.", ""]
    lines += ["Every raw observation fixes one independent bit; the actual dimension is 9−k regardless of graph cycles. "
              "All assignments extend (unobserved bits are free), even those with odd cycle parity. On any cyclic graph, "
              "incidence rank r<k, so all assignments on it falsify the claimed codimension. Thus all cycle-predicate "
              "mismatches are also codimension mismatches; adding these counts would double-count.", "",
              f"**Complete mismatch ledger:** `checks.3_completability.mismatch_patterns` in the JSON contains "
              f"{len(result['mismatch_patterns'])} records. {result['bit_encoding']}. {result['mismatch_encoding']} "
              "Each record also records the actual solution cardinality, affine dimension, codimension, connected components, "
              "predicted incidence rank, and all parity-subset masks. The shorthand is lossless, not a sample of failures.", "",
              "### Separate restricted model (D=0) — " + _verdict(restricted["passed"]), "",
              "Do not substitute this for the requested 512-array test. The repository's `parity.py` requires "
              "X[i,j]=u[i] XOR v[j]. Directly filter all 512 arrays on the four interior plaquettes; independently enumerate "
              f"{restricted['vertex_potential_assignments_examined']} assignments of six row/column potentials, quotienting "
              f"the global simultaneous flip. Both methods give the same {restricted['full_arrays']} arrays "
              f"(equality: {restricted['universes_equal']}), an affine space of dimension {restricted['ambient_dimension']}.", "",
              f"Re-evaluating all {restricted['partial_configurations']:,} partial configurations gives "
              f"{restricted['completable_configurations']:,} completable or affine subsets and "
              f"{restricted['noncompletable_configurations']:,} noncompletable cases. Codimension measured **inside dimension "
              f"{restricted['ambient_dimension']}** is the incidence rank. Using ambient dimension 9 instead gives "
              f"{restricted['ambient_9_codimension_mismatches_among_completable']:,} codimension mismatches even here.", ""]
    lines += _table(("Restricted audit", "Mismatches"), (
        ("Affine solution-set property", restricted["affine_mismatches"]),
        ("Incidence codimension in dimension 5", restricted["codimension_mismatches"]),
        ("Cycle constraints iff completable", restricted["cycle_constraint_mismatches"]),
        ("Exact solution sets vs independently enumerated potentials", restricted["solution_set_mismatches_against_potentials"]),
        ("Union", restricted["total_mismatches"]),
    ))
    lines += ["The distinction is structural: if D is unconstrained, arbitrary values are legal. If a fixed nonzero D "
              "were supplied (not tested), subtracting a particular solution would give a translate of the D=0 space; "
              "cycle constraints would have offsets, not necessarily zero parity.", ""]
    return lines


def _touch(result):
    lines = ["## 5. Touch count — " + _verdict(result["passed"]) + " (raw query claim qualified)", "",
             result["method"], "",
             "In the dense P field a flip of X[r,c] toggles only the in-bounds coordinates in "
             "{r,r+1}×{c,c+1}; count the first row/column as boundary (the shared anchor counted once), "
             "all others as interior. For each unit-cell change, compare actual P output with these expected coords "
             "and the existing codec's boundary and interior supports. The XOR difference is independent of the "
             "starting array, so testing a unit vector for every site covers every possible starting grid.", ""]
    lines += _table(("L", "Unit flips", "Existing codec cross-checks", "Max interior", "Max boundary", "Max total", "Mismatches"),
                    ((r["L"], r["cells_checked"], r["existing_codec_cells_checked"], r["maximum_interior"],
                      r["maximum_boundary"], r["maximum_total"], r["mismatch_count"]) for r in result["touch"]))
    lines += ["Four interior changes occur for any r,c in 1,…,L−2. Three boundary changes occur only at (0,0), "
              "where just one interior entry changes. Maximum **four total** occurs for r,c≤L−2. The separate maxima "
              "4 and 3 cannot be added; they occur at different cells. Here are the full joint touch-count histograms:", ""]
    lines += _table(("L", "Interior touches", "Boundary touches", "Total touches", "Number of cells"),
                    ((r["L"], h["interior"], h["boundary"], h["total"], h["cells"])
                     for r in result["touch"] for h in r["histogram"]))
    lines += ["The JSON retains per-cell counts, all maximizing coordinates, and any discrepancies. "
              "These are *logical* coordinates of (boundary,D); number of changes to a serialized "
              "variable-length Rice/enumerative record or physical switch/read operations is not asserted.", "",
              "### Raw row and column consistency (conditional existence of a worst case)", "",
              result["raw_model"], "", result["raw_certificate"], ""]
    lines += _table(("L", "Placements", "Gauge assignments", "Learner replays", "Compatible", "Rejected", "Ambiguous prefixes / tested",
                     "Max other-cell reads", "Cross size incl. candidate", "Mismatches"),
                    ((r["L"], r["placements_checked"], r["gauge_assignments_checked"], r["learner_replays"],
                      r["compatible_placements"], r["incompatible_placements"],
                      f"{r['ambiguous_proper_prefix_pairs']}/{r['query_prefix_pairs_checked']}",
                      r["maximum_other_cross_cell_reads"], r["full_row_column_union_including_known_candidate"], r["mismatch_count"])
                     for r in result["raw"]))
    for r in result["raw"]:
        w = r["worst_case_witness"]
        if w:
            lines += [f"L={r['L']} worst-case table (`.` = no accepted commitment): `{_rows(w['raw_table_rows'])}`. "
                      f"Candidate `{w['candidate']}` rejected after {w['queries']} reads at {_coords(w['query_positions'])}; "
                      f"consistent gauge assignments: `{w['consistent_gauge_assignments']}`.", ""]
    lines += ["With the off-cross interior all accepted zeros, all non-target potentials can be gauged to zero. "
              "Both arms containing an accepted zero forces the proposed (0,0)=1 to contradict a cycle; "
              "if either arm is empty, the candidate can be consistent. The adversary leaves both outcomes possible "
              "until the last query of each arm. The proposed cell is known, so the scan reads 2L−2 *other* cells, "
              "covering the row/column union of 2L−1 cells including the candidate.", "",
              result["qualification"] + " Moreover general parity consistency may need off-cross information; this is "
              "not a claim that the cross alone is sufficient for every raw input.", ""]
    return lines


def _verification(result):
    r = result["reproducibility"]
    lines = ["## Reproducibility and test execution", "",
             "Run from the repository root:", "", "```sh",
             "python -m training.fractal.claims_verify --record-tests", "```", "",
             r["comparison"], "",
             f"- First SHA-256: `{r['first_sha256']}`",
             f"- Second SHA-256: `{r['second_sha256']}`",
             f"- All measurement fields equal: **{r['all_measurement_fields_equal']}**.", "",
             "The canonical digest uses sorted keys, compact JSON separators and UTF-8 encoding for the complete measurement "
             "object before adding `reproducibility` and `verification`; timings and test log text are not measurement results.", ""]
    if not result["verification"]:
        return lines + ["No external test execution recorded; rerun with `--record-tests`.", ""]
    for entry in result["verification"]:
        lines += [f"### {entry['scope']}", "", "```sh", join(entry["command"]), "```", "",
                  f"Exit code: **{entry['exit_code']}**.", ""]
        for key in ("stdout", "stderr"):
            if entry[key]:
                lines += [f"{key}:", "", "```text", entry[key].rstrip(), "```", ""]
            else:
                lines += [f"{key}: (empty)", ""]
    if any(entry["scope"] == "full_suite" and entry["exit_code"] for entry in result["verification"]):
        lines += ["A full-project pass is **not** claimed. The pinned base was also checked before the new test modules "
                  "were added: collection fails on the same absent `grow.yml` workflow and `work-order-cases.json` fixture. "
                  "They are not tracked at the requested base and were left untouched. The exact output above identifies the "
                  "full-suite failures; the dedicated new and fractal suite results are recorded separately.", ""]
    return lines


def render_report(result):
    checks = result["checks"]
    order, square, complete, rank, touch = (checks[key] for key in (
        "1_order", "2_squared", "3_completability", "4_rank_bound", "5_touch_count"))
    equal_failures = sum(r["equal_tilings"]["mismatch_count"] for r in rank["by_size"])
    defect_mismatches = sum(r["defect_rank_bound"]["mismatch_count"] for r in rank["by_size"])
    defect_cases = sum(r["defect_rank_bound"]["cases_checked"] for r in rank["by_size"])
    lines = ["# Fractal claims verification", "",
             f"Base: `{result['base_branch']}` at `{result['base_commit']}`. Branch: `{result['branch']}`.", "",
             "Independent offline claims audit; no generation-path wiring, codec changes, approximations, or learned judges. "
             "Results are exact computations for the specified inputs and interpretations. A mathematically false claim is "
             "reported as FAIL even when the tests validating the audit itself pass.", ""]
    lines += _table(("Check", "Verdict", "Evidence"), (
        ("1. Order + addition", _verdict(order["passed"]), f"{order['mismatch_count']} contradictions; exhaustive basis; P⁴E₁₁=P⁸E₁₁=E₁₁ at L=4"),
        ("2. P²", _verdict(square["passed"]) + " under zero-padding", f"{square['mismatch_count']} mismatches"),
        ("3. Completability", _verdict(complete["passed"]) + " unrestricted", f"{complete['total_mismatches']:,} of {complete['partial_configurations']:,} mismatch cases"),
        ("4. Rank + addition", rank["status"] + " for matrix dimensions", f"{defect_mismatches:,}/{defect_cases:,} substantive mismatches; original vacuous; {equal_failures:,} equal-tiling failures under alternate labels"),
        ("5. Touch", _verdict(touch["passed"]) + " with raw-model qualification", f"{touch['mismatch_count']} mismatches; max 4 total logical touches"),
    ))
    lines += ["Full machine-readable results, including all mismatch records and reconstructible inputs, are in "
              "[`fractal_claims_verify.json`](fractal_claims_verify.json). All coordinates are zero-based.", ""]
    lines += _order(order) + _squared(square) + _completability(complete) + _rank(rank) + _touch(touch)
    lines += _verification(result)
    lines += ["## Disclaimer", "",
              "**Assumptions.** Use binary unrestricted arrays unless a separate restricted universe is explicitly labeled; "
              "GF(2) XOR/rank for plaquettes and graph incidence, ordinary rational (equivalently real) rank for integer "
              "block counts. P places each logical field bit back at its natural coordinate. The span-2 extension uses "
              "zero padding, equal block tilings are anchored at (0,0), and the raw query experiment assumes a promised "
              "row-XOR-column commitment model with no auxiliary index. Random inputs are seeded and the exact sample pools "
              "are reproducible; rank results do not exhaust all 2^(L²) arrays.", "",
              "**Alternatives rejected and why.** Periodic boundaries or retaining the lag-one boundary for the span-2 map "
              "change the operator; the latter is explicitly disproved by recorded witnesses. Replacing the 512 full arrays "
              "by only the 32 D=0 arrays would change the deciding test, so the constrained model is a separate audit rather "
              "than a rescue of the literal claim. Calling p,q the numbers of block rows/columns gives a true but trivial "
              "dimension bound; using them as block cell dimensions matches the prior repository counting convention. "
              "The clarified substantive bound uses matrix dimensions and the original array’s defect count. "
              "Clipped edges are reported separately; arbitrary nonuniform cuts and overlapping windows are not equal-size "
              "partitions. Logical plaquette locality does not establish a bound on compressed-record mutation or real hardware "
              "latency. The raw cross-read lower bound does not apply to indexed commitments, or to unconstrained arrays.", "",
              "**What could be wrong.** The intended object may include hidden constraints (e.g. fixed or zero D), a different "
              "serialization/shift convention, specific structured array families, an alternate definition of β, or a distinct "
              "meaning of partition. Finite enumerations prove the exact stated finite cases; code or convention errors are "
              "possible despite independent oracles, algebraic cross-checks and the cold-process repeat. The rank sample maxima "
              "are not by themselves universal maxima, and the conditional touch witness is not a general complexity theorem. "
              "The full-project test suite has separate pinned-base collection limitations.", "",
              "**What evidence would change the verdict.** Provide a precise restriction on allowed full arrays and the "
              "ambient space for codimension, an explicit β definition and cycle equations, a different span-2 boundary rule, "
              "or changes to the intended count matrix/family. A restriction like D=0 already changes the "
              "completability result to zero mismatches in this audit. If instead p,q denote block-cell dimensions, a "
              "universal bound must account for the p=q=1 identity counterexamples. For raw correction complexity, specify the stored data structure "
              "and allowed operations. New evidence should be checked by another exact enumeration rather than by tuning the "
              "test to a desired result.", ""]
    return "\n".join(lines)
