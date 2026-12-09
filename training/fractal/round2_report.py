"""Markdown rendering for the measured round-2 result dictionary."""
from __future__ import annotations


def verdict(value: bool) -> str:
    return "PASS" if value else "MISS"


def render_depth(b: dict) -> list[str]:
    b1 = b["B1"]
    b2 = b["B2"]
    readings = b["readings"]
    lines = [
        "## Part B — depth diagnostic",
        "",
        "No matching 32×32 depth experiment or generator/budget parameters were "
        "found in the pinned round-1 code or report. The requested fallback was used. "
        "Each seed streams 32 patterns, each the union of 1–3 rectangles. Heights "
        "and widths are independently uniform in 2..16 at 32×32, 2..32 for the "
        "scaled 64×64 arm and 2..16 for the fixed-pixel arm; origins are uniform "
        "among fitting placements. The tightest reference is **10 bits per pattern** "
        "at 32×32 and 40 at 64×64 (area scaling).",
        "",
        f"B1 seeds: {b1[0]['seeds']}; B2 seeds: {b2['scaled']['seeds']}. The same "
        "seeded stream is reused at each B1 budget fraction.",
        "",
        "Unlike Part A, this is empirical exact-count accuracy, not guaranteed "
        "recoverability. Each scale receives equal weight, then each pattern and "
        "seed receive equal weight. At or above the retained scale both arms sum exact "
        "counts; below it both predict the uniform share of the retained ancestor "
        "count, rounded half up. An empty record predicts zero. This zero-bit option "
        "is necessary because at 32×32 even a single total needs more than 10 bits. "
        "The pyramid coarsens the finest retained level first (oldest arrival on ties), "
        "including the pending arrival; it drops the root only if necessary. "
        "The flat oracle uses the actual per-pattern hit profiles at all levels, including "
        "the empty level, and optimizes their integer-weighted sum by exact "
        "multiple-choice knapsack. Its selected packed states are independently re-scored.",
        "",
        "| Condition | L | Rectangle sides | Seeds | Budget (bits) | Pyramid (%) | Flat oracle (%) | Pyramid − flat (points) | Exact margin |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, row in [
        *[(f"B1 ×{r['budget_fraction']:.2f}", r) for r in b1],
        ("B2 scaled", b2["scaled"]),
        ("B2 fixed-pixel", b2["fixed_pixel"]),
    ]:
        n, d = row["delta_points_fraction"]
        lines.append(
            f"| {label} | {row['size']} | {row['rectangle_side_min']}..{row['rectangle_side_max']} | "
            f"{len(row['seeds'])} | {row['budget_bits']} | {row['mean_pyramid_percent']} | "
            f"{row['mean_flat_oracle_percent']} | {row['mean_delta_points']} | {n}/{d} |"
        )
    lines.extend([
        "",
        "Fixed readings (not retuned):",
        "",
        f"- **B1:** margin below +0.8 points at either side budget: "
        f"**{readings['B1_side_budget_below_0_8']}**; above +1.2 at all three: "
        f"**{readings['B1_all_budgets_above_1_2']}**. "
        f"Reading: {readings['B1_interpretation']}. The cited earlier +1.6 is not "
        "independently verified; the comparison against the stronger mixed-level oracle "
        "does not establish why an unavailable earlier result occurred.",
        f"- **B2:** scaled ≥ +2.0 and fixed-pixel < +2.0: "
        f"**{readings['B2_scaled_at_least_2_and_fixed_below_2']}**. "
        + ("The specified perimeter-to-area reading is met."
           if readings["B2_scaled_at_least_2_and_fixed_below_2"]
           else "The specified perimeter-to-area reading is not confirmed."),
        "",
        "There is a structural control on this result: the flat array at a given "
        "retained resolution contains the same finest counts and can reconstruct all "
        "coarser counts. It costs no more than the pyramid at any level in this cost "
        "model. Thus the offline optimal flat allocation can reproduce any pyramid "
        "allocation and predictions within budget; a strictly positive pyramid margin "
        "would signal an inconsistency in the experiment rather than evidence for the "
        "mechanism under this oracle.",
        "",
        "| L | Pyramid costs, finest to empty (bits) | Flat costs, finest to empty (bits) |",
        "|---:|---|---|",
        f"| 32 | {b1[0]['pyramid_level_costs']} | {b1[0]['flat_level_costs']} |",
        f"| 64 | {b2['scaled']['pyramid_level_costs']} | {b2['scaled']['flat_level_costs']} |",
        "",
        "All per-seed hit counts, integer score numerators/denominators, budgets, "
        "levels and occupancy histories are in the JSON.",
        "",
    ])
    return lines


def render_verification(runs: list[dict]) -> list[str]:
    lines = ["## Test verification", ""]
    if not runs:
        return lines + [
            "Test subprocesses were not requested in this measurement invocation. "
            "Run with `--record-tests` to capture stdout, stderr and exit status.", "",
        ]
    for run in runs:
        command = " ".join(run["command"])
        lines.extend([f"- `{command}` — exit **{run['exit_code']}**"])
        combined = run["stdout"] + "\n" + run["stderr"]
        # The JSON retains the complete verbatim outputs; summarize the final
        # result lines without synthesizing test counts.
        useful = [line for line in combined.splitlines()
                  if line.startswith(("Ran ", "OK", "FAILED", "ERROR ", "E   FileNotFoundError"))
                  or (" passed" in line and (" in " in line or line.startswith("=")))
                  or "errors during collection" in line]
        if useful:
            lines.extend(["", "  ```text", *["  " + line for line in useful[-12:]], "  ```"])
    lines.extend([
        "",
        "Verbatim stdout/stderr and exit codes are stored in the JSON. The pinned "
        "round-1 branch's full suite already failed collection for "
        "`.github/workflows/grow.yml` (three test modules) and "
        "`training/reports/retained-skills/work-order-cases.json` (one module); "
        "those absent paths were not created or changed for this isolated experiment.",
        "",
    ])
    return lines


def render_sieve(a: dict) -> list[str]:
    cfg = a["configuration"]
    cert = a["certification"]
    read = a["reads"]
    m = a["machines"]
    p = a["pass_lines"]
    lines = [
        "## Part A — sieve-routed factored pyramid",
        "",
        f"Grid 16×16, 32 patterns, seed {cfg['stream_seed']}, budget "
        f"**{cfg['budget_bits']} bits**. The seeded shuffle interleaves 16 uniform "
        "parity-family samples (31 uniform free bits) and 16 clumped samples. "
        "Each clumped grid is a union of 1–3 rectangles, individually uniform "
        "over all nonempty axis-aligned rectangles. Every adjacent 2×2 even-parity "
        "constraint is tested; those constraints imply all rectangular XOR checks. "
        "The parity witness fixes the gauge r₀=0.",
        "",
        "Payload counts are fixed-width packed integers. The requested 2D costs "
        "are the root count and three child counts per internal node, plus one "
        "reserved bit (the bare count fields would cost one bit less). In a "
        "factored pyramid, fields on the row tree containing r₀ require one "
        "fewer bit each. Flat stores one count per block at its finest retained "
        "resolution; for side s the cost is (16/s)² × bit_length(s²).",
        "",
        "| Payload (bits), excluding mode tag | s=1 | s=2 | s=4 | s=8 | s=16 |",
        "|---|---:|---:|---:|---:|---:|",
        "| Factored parity | 57 | 42 | 27 | 16 | 9 |",
        "| 2D pyramid | 427 | 235 | 91 | 31 | 10 |",
        "| Flat counts | " + " | ".join(map(str, cfg["flat_state_costs"])) + " |",
        "",
        "Each pattern in each machine is charged a further one-bit mode tag. "
        "Records are indexed by arrival and framed by allocated bit length; "
        "the level is inferred from that length. The shared routed/pure forgetting "
        "rule minimizes the exact loss in whole-scale score divided by bits freed "
        "(rational comparison), ties by oldest arrival, including the pending "
        "arrival. Room is made before admitting it. The mixed-level flat oracle "
        "maximizes the total whole-scale score exactly by dynamic programming, "
        "breaking equal scores by minimum bits and then lexicographically by "
        "arrival-order levels.",
        "",
        "An exact scale has **every** aligned block count uniquely determined. "
        "At finer-than-retained scales, even a coarsened state can force counts "
        "when the retained sums imply a unique result: subcounts are bounded by "
        "remaining capacity, and the factored rectangle expression is bounded "
        "at the four row/column count extrema. Such guaranteed counts are included; "
        "guesses and merely lucky matches are not. All returned exact counts "
        "are compared with direct source-grid sums.",
        "",
        "| Machine | Overall exact scales / 160 | Overall (%) | Clumped exact scales / 80 | Clumped (%) | Final bits | Peak bits |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    machine_names = [("routed", "Sieve-routed"), ("optimal_flat", "Optimal Flat"),
                     ("pure_2d", "Pure 2D Pyramid")]
    for key, name in machine_names:
        row = m[key]
        lines.append(
            f"| {name} | {row['exact_pattern_scales']}/{row['total_pattern_scales']} | "
            f"{row['overall_percent']} | {row['clumped_exact_pattern_scales']}/{row['clumped_total_pattern_scales']} | "
            f"{row['clumped_percent']} | {row['total_bits']} | {row['peak_resident_bits']} |"
        )
    lines += [
        "",
        "### Final bit allocation",
        "",
        "Counts below are the number of stored patterns at each finest retained "
        "block size (not the number of exact scales). Bits include tags.",
        "",
        "| Machine | Stream family | Stored mode(s) | s=1 | s=2 | s=4 | s=8 | s=16 | Bits |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, name in machine_names:
        for family in ("parity", "clumped"):
            rows = [r for r in m[key]["allocation"] if r["family"] == family]
            counts = [sum(row["block_size"] == side for row in rows) for side in cfg["scales"]]
            modes = ", ".join(sorted({r["mode"] for r in rows}))
            lines.append(f"| {name} | {family} | {modes} | "
                         + " | ".join(map(str, counts))
                         + f" | {sum(r['bits'] for r in rows)} |")
    lines += [
        "",
        "### Certification and query reads",
        "",
        f"Fresh negative seed: {cert['negative_seed']}; "
        f"{cert['negatives_by_family']['clumped']} clumped and "
        f"{cert['negatives_by_family']['uniform']} uniformly random true negatives. "
        "An independent anchor identity selects true non-parity samples; "
        f"genuine parity candidates excluded before the sieve: "
        f"{cert['rejected_genuine_parity_candidates']}. "
        f"False accepts: **{cert['false_accepts']}/{cert['negative_count']}**. "
        f"Stream certifications: {cert['parity_stream_accepts']} parity and "
        f"{cert['clumped_stream_accepts']} clumped samples. "
        f"Bit-exact round trips: **{cert['round_trip_exact']}/{cert['round_trip_candidates']} "
        f"({cert['round_trip_percent']}%)**.",
        "",
        "Each independent cold query is charged the widths of stored count fields "
        "actually accessed, plus the mode tag. Directly stored children need not "
        "read their parent; an omitted child requires its parent and stored siblings. "
        "Derived arithmetic is free. No shared cache across queries. The main "
        "average includes all individually exact aligned queries, including exact "
        "blocks at otherwise non-exact scales; the complete-scale-only subtotal "
        "is also measured.",
        "",
        "| Block side | Individually exact queries | Bits read | Queries in complete exact scales | Their bits read |",
        "|---:|---:|---:|---:|---:|",
    ]
    for side in cfg["scales"]:
        row = read["by_scale"][str(side)]
        lines.append(f"| {side} | {row['queries']} | {row['bits_read']} | "
                     f"{row['complete_scale_queries']} | {row['complete_scale_bits_read']} |")
    lines += [
        "",
        f"- Main mean: **{read['bits_read']}/{read['query_count']} = "
        f"{read['mean_bits_per_query']} bits/query**.",
        f"- Complete-scale-only mean: {read['complete_scale_bits_read']}/"
        f"{read['complete_scale_query_count']} = {read['complete_scale_mean_bits_per_query']} bits/query.",
        "",
        "### Fixed pass lines",
        "",
        f"1. **{verdict(p['routed_overall_at_least_78_percent'])}** — routed "
        f"{m['routed']['overall_percent']}% ≥ 78.0%.",
        f"2. **{verdict(p['clumped_margin_at_least_3_points'])}** — routed minus pure "
        f"clumped score {a['clumped_margin_points']} points; required ≥ 3.0.",
        f"3. **{verdict(p['zero_false_accepts_and_exact_round_trip'])}** — "
        f"{cert['false_accepts']}/{cert['negative_count']} false accepts, "
        f"{cert['round_trip_percent']}% bit-exact round trips; required 0/10,000 and 100%.",
        f"4. **{verdict(p['mean_read_at_most_13_bits'])}** — "
        f"{read['mean_bits_per_query']} bits/query; required ≤ 13.0.",
        "",
        "The JSON retains the stream order, allocations by pattern, coarsening "
        "decisions, and occupancy after each admission.",
        "",
    ]
    return lines


def render_learner(c: dict) -> list[str]:
    sizes, commits, rects = c["state_sizes"], c["commitments"], c["rectangles"]
    flat, factored = sizes["flat"], sizes["factored"]
    lines = [
        "## Part C — factored commitment learner",
        "",
        "Round 1 stores a parity-potential union-find, without a separate witness "
        "vector. Both new implementations represent the same logical union-find "
        "state with canonical smallest-vertex root labels and a witness whose roots "
        "are zero. A vertex's parity potential is recoverable from its witness "
        "bit XOR its root's bit. Merging components flips the witness for one "
        "component when necessary, and relabels that component; rejecting never "
        "mutates the state. The flat version holds the 31 gauge-fixed generator "
        "bits; the factored version holds only the two full 1D pyramids, not a "
        "retained flat copy. Both are checked against the unchanged round-1 learner.",
        "",
        "| Measured check | Result | Fixed criterion | Verdict |",
        "|---|---:|---|---|",
        f"| Flat vs factored commitment decisions | "
        f"{commits['flat_factored_decisions_matching']}/{commits['commitments']} "
        f"({commits['decisions_match_percent']}%) | identical, ≥100,000 | "
        f"{verdict(commits['passed'])} |",
        f"| Factored rectangle counts vs direct sums | "
        f"{rects['factored_counts_matching']}/{rects['rectangles']} "
        f"({rects['factored_counts_match_percent']}%) | exact, ≥10,000 | "
        f"{verdict(rects['passed'])} |",
        "",
        f"Commitment seed {commits['seed']}; accepted flat/factored/round-1: "
        f"{commits['accepted_flat']}/{commits['accepted_factored']}/{commits['accepted_round1']}. "
        f"Decision mismatches vs round 1: {commits['flat_round1_decision_mismatches']} flat, "
        f"{commits['factored_round1_decision_mismatches']} factored. "
        f"Canonical-state checks: {commits['canonical_state_checks']}; forced-cell "
        f"checks: {commits['forced_cell_checks']}; canonical/forced mismatches: "
        f"{commits['flat_canonical_state_mismatches'] + commits['factored_canonical_state_mismatches']}/"
        f"{commits['flat_forced_cell_mismatches'] + commits['factored_forced_cell_mismatches']}. "
        "Rejection-mutation counts: "
        f"{commits['flat_rejection_mutations']} flat, {commits['factored_rejection_mutations']} factored.",
        "",
        f"Rectangle seed {rects['seed']}; {rects['committed_states']} random committed "
        f"states ({rects['distinct_canonical_states']} distinct; "
        f"{rects['partly_connected_states']} partly connected and "
        f"{rects['fully_connected_states']} fully connected), "
        f"{rects['rectangles_per_state']} random rectangles per state. "
        f"An additional {rects['commitments']} commitments across these states also "
        f"produced {rects['decision_disagreements']} decision disagreements. "
        "The direct oracle expands the witness from round-1 canonical parity "
        "potentials, then sums the cells in each rectangle. For a partially "
        "connected commitment state these are counts of the chosen witness, "
        "not necessarily counts forced by every compatible grid.",
        "",
        "### True fixed-width persistent state",
        "",
        "| Field | Flat (bits) | Factored (bits) |",
        "|---|---:|---:|",
        f"| Generator witness | {flat['generator_bits']} | {factored['generator_bits']} |",
        f"| Commitment structure: canonical packed root labels | {flat['commitment_structure_bits']} | {factored['commitment_structure_bits']} |",
        f"| Mutable glue/metadata | {flat['glue_bits']} | {factored['glue_bits']} |",
        f"| **Total** | **{flat['total_persistent_bits']}** | **{factored['total_persistent_bits']}** |",
        "",
        "For 32 labeled variables, root(v) ≤ v; root 0 is implicit and the "
        "per-vertex fields have widths bit_length(v), totaling 129 bits. "
        "No union sizes or separate potential array is stored. Each learner has "
        "one fixed-width packed integer; L, layout and permanent full resolution "
        "are shared constants. Scratch during a commit or query is not persistent. "
        "The flat total is the equivalent witness-based implementation, not a "
        "Python heap measurement of the old round-1 forest.",
        "",
        f"**{verdict(c['claim_met'])} — 131-bit claim:** measured factored total "
        f"**{factored['total_persistent_bits']} bits**, "
        f"{sizes['factored_minus_claim_bits']} above {sizes['claim_bits']}. "
        "The bit charge is for the implemented representation, not a proof that "
        "all joint encodings require this many bits.",
        "",
        "For context, there are "
        f"{sizes['distinct_connectivity_partitions']} possible connectivity "
        "partitions with all nonsingleton components spanning both axes. "
        "A separate fixed-width code for arbitrary connectivity would alone require "
        f"{sizes['independent_fixed_width_connectivity_lower_bound_bits']} bits, "
        "giving a separate-code total of "
        f"{sizes['factored_plus_independent_connectivity_lower_bound_bits']} "
        "with the 57-bit pyramid. All these partitions are reachable by zero-valued "
        "spanning-tree commitments with the same canonical all-zero witness, and "
        "distinct partitions can differ in future acceptance decisions. Thus the "
        "separate structure cannot be encoded in fewer bits even conditional on "
        "that witness. This is not a lower bound on all *joint* "
        "encodings of witness and commitments.",
        "",
    ]
    return lines


def render_report(result: dict) -> str:
    a, b, c = result["part_a"], result["part_b"], result["part_c"]
    lines = [
        "# Fractal round 2 — exact switch machines",
        "",
        f"**A: {verdict(all(a['pass_lines'].values()))}.** "
        f"**B: {b['readings']['B1_interpretation']}; "
        + ("B2 criterion met" if b["readings"]["B2_scaled_at_least_2_and_fixed_below_2"]
           else "B2 mechanism not confirmed") + ".** "
        f"**C: correctness {verdict(c['checks_passed'])}; "
        f"131-bit claim {verdict(c['claim_met'])}.**",
        "",
        f"Branch: `codex/fractal-round2` from round-1 commit `{result['round1_base']}`. "
        "No generation-path changes. Pure Python standard library.",
        "",
        "Reproduce from repository root:",
        "",
        "```sh",
        "python -m training.fractal.round2 --record-tests",
        "```",
        "",
        "Remove `--record-tests` for measurements only; add `--strict` for a "
        "nonzero exit when an A line or C check/claim misses. All experiments "
        "run regardless of earlier misses. Full results and test logs: "
        "[fractal_round2.json](fractal_round2.json).",
        "",
        f"Python: {result['python'].splitlines()[0]}; platform: {result['platform']}. "
        f"Measurement wall time: {result['runtime_seconds']} s.",
        "",
    ]
    lines.extend(render_sieve(a))
    lines.extend(render_depth(b))
    lines.extend(render_learner(c))
    lines.extend(render_verification(result.get("verification", [])))
    lines.extend([
        "## Disclaimer",
        "",
        "- **Assumptions:** Seeds, stream sizes, tie-breaks and generator distributions "
        "were fixed before measuring. The bit budgets are logical fixed-width count "
        "payloads, including the specified mode tags in A and the reserved 2D bit. "
        "Record identity and allocated bit length are supplied by indexed storage "
        "slots; the experiments do not charge a separate self-delimiting directory "
        "or Python object/allocator overhead. The input and independent evaluator are "
        "external; transient encoding/query scratch is not persistent state. Part A "
        "uses exact identifiability from the retained counts, without assuming the "
        "clumped source prior. Part B has no matching earlier parameters and uses "
        "the prescribed fallback with the shared count predictor and zero-state option. "
        "Part C counts a canonical witness of the accepted commitments.",
        "- **Alternatives rejected and why:** A uniform-level flat baseline would "
        "handicap the comparator; the mixed-level exact oracle replaces it. "
        "Counting guessed fine-scale values as exact in A would violate the "
        "recoverability contract. Excluding extreme-count forced queries would "
        "ignore information actually present. No separate flat witness, redundant "
        "union-find potentials or component-size array is retained in C. "
        "Retuning seeds, budgets, tie-breaks or pass lines after seeing a miss "
        "would invalidate the diagnosis.",
        "- **What could be wrong:** Small seeded ensembles are not universal "
        "performance guarantees. The B margins depend on the specified fallback, "
        "the decoder and offline allocation privilege; uniform density may yield "
        "fewer exact hits than predicting zero, so greater retained budget need not "
        "improve the streaming arm's measured accuracy. The historical +1.6 could "
        "have used a different budget, representation, score or baseline. Exact "
        "payload bit counts are not physical RAM, and a practical storage directory "
        "would cost additional bits. Query read measurements abstract bit-addressed "
        "storage, not Python integer/CPU memory traffic. C's state layout is an "
        "implemented upper bound, not an optimal joint code.",
        "- **Evidence that would change the approach:** Independent decoding or "
        "accounting failures, the original depth-run generator/budget/decoder and "
        "raw measurements, an online flat comparator with matched information, "
        "additional predeclared streams, or a concrete audited commitment encoding "
        "meeting 131 bits would warrant a new experiment. None of these would "
        "justify moving the fixed pass lines of this run.",
        "",
    ])
    return "\n".join(lines)
