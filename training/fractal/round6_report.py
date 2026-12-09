"""Render the round-6 measurement as a human-readable audit trail."""
from __future__ import annotations


def _list(values):
    return ", ".join(map(str, values))


def _pass(value):
    return "PASS" if value else "MISS"


def _part_b(b):
    lines = [
        "## Part B — mixed-XOR plaquette representation", "",
        f"**{b['verdict']}** under the fixed lines; no thresholds were adjusted.", "",
        "For a binary 16×16 array, the transform is 31 boundary bits followed by 225 interior "
        "plaquettes. The inverse starts with X₀₀, cumulatively XORs the row-0 and column-0 differences, "
        "then reconstructs each interior bit as Dᵢⱼ XOR Xᵢ₋₁,ⱼ XOR Xᵢ,ⱼ₋₁ XOR Xᵢ₋₁,ⱼ₋₁. "
        "All terms on the right are already known during row-major decoding. Every choice of the "
        "256 transform bits produces one grid, and reapplying the transform gives those same bits: "
        "a bijection, not a lossy predictor. The measurements also encode/decode and compare each source.", "",
        "### Bit charges and allocation rules", "",
        "- Flat plaquette code: two mode bits + 31 boundary bits = **33 bits** when |D|=0.",
        "- Low-curvature code: two mode bits + one boundary flag + 31 boundary bits iff nonzero + "
        "three Rice-parameter bits + the Rice gap lengths. Rice gaps count zeros preceding each next one, "
        "starting from position 0; the parameter k minimizes the actual sum of unary quotient plus "
        "terminator plus k remainder bits over k=0…7. No count, uncharged sentinel, or raw grid is read "
        "by the decoder. The encoded slot's known length delimits the sequence, as in round 2.",
        "- Scale numbering: 0=total, 1=8×8 blocks, 2=4×4, 3=2×2, 4=raw. "
        "Prefixes distinguish the one-bit fallback mode (`0`) and the two-bit exact modes (`10`, `11`). "
        "The fallback level is identified by its distinct charged frame length. Fallbacks retain a "
        "single complete dyadic count array; summing it recovers the coarser scales.", "",
        "| Fallback point | Charged bits | Complete scales |", "|---|---:|---|",
    ]
    for option in b["fallback_options"]:
        lines.append(f"| {option['option']} | {option['bits']} | {_list(option['retained_scales'])} |")
    lines += ["", f"One multiple-choice knapsack over all 32 records per stream, budget {b['budget_bits']:,} bits; "
              "exact scale score comes first, minimum total bits at equal score. Every pattern must be retained at one point. "
              "No partial-level recovery gets a score. The DP picks only exact plaquette options on both "
              "fixtures; no fallback was needed, and no fallback candidate could recover extra complete levels.", "",
              f"The standard stream is the round-2 stream. Overlay seed: `{b['overlay_seed']}`. "
              f"Rectangle sampling: {b['overlay_rectangle_policy'].rstrip('.')}. Each replacement is a fresh random parity grid XOR "
              "a solid rectangle, with original clumped samples and arrival positions unchanged.", "",
              "| Metric | Standard | Overlay |", "|---|---:|---:|"]
    s, o = b["standard"], b["overlay"]
    for key, label in (
        ("exact_pattern_scales", "Total exact scales / 160"),
        ("clumped_exact_pattern_scales", "Clumped exact scales / 80"),
        ("mean_D_clumped", "Mean clumped |D|"),
        ("total_bits", "Final charged bits"),
        ("unused_bits", "Unused budget bits"),
        ("round_trip_exact", "Bit-exact plaquette round trips / 32"),
    ):
        lines.append(f"| {label.replace('|', '&#124;')} | {s[key]} | {o[key]} |")
    lines += ["", f"Clumped |D| totals {sum(s['clumped_D_values'])} plaquettes over 16 grids; "
              "clumped |D|, in stream order: " + _list(s["clumped_D_values"]) + ".", "",
              "| Fixed criterion | Observed | Met? |", "|---|---:|---|"]
    for label, observed, predicate in (
        ("STRONG: standard ≥ 148", s["exact_pattern_scales"], s["exact_pattern_scales"] >= 148),
        ("STRONG: mean clumped &#124;D&#124; ≤ 28", s["mean_D_clumped"], s["mean_D_clumped"] <= 28),
        ("STRONG: overlay ≥ 140", o["exact_pattern_scales"], o["exact_pattern_scales"] >= 140),
        ("KILL: standard ≤ 138", s["exact_pattern_scales"], s["exact_pattern_scales"] <= 138),
        ("KILL: mean clumped &#124;D&#124; ≥ 40", s["mean_D_clumped"], s["mean_D_clumped"] >= 40),
    ):
        lines.append(f"| {label} | {observed} | {'yes' if predicate else 'no'} |")
    lines += ["", "### Per-pattern choices", "",
              "Both streams have the same clumped indices. Index is zero-based arrival position; "
              "the full JSON records the options, reconstruction/encoding details and overlay rectangles.", ""]
    for name, stream in (("Standard", s), ("Overlay", o)):
        lines += [f"#### {name}", "", "| Index | Family | Chosen option | Bits | &#124;D&#124; | Rice k | Exact scales |",
                  "|---:|---|---|---:|---:|---:|---|"]
        for a in stream["allocation"]:
            scales = a["exact_scales"]
            if isinstance(scales, (list, tuple)):
                scales = _list(scales)
            k = a["rice_parameter"]
            lines.append(f"| {a['index']} | {a['family']} | {a['option']} | {a['bits']} | "
                         f"{a['D_ones']} | {'—' if k is None else k} | {scales} |")
        lines.append("")
    return lines


def _part_c(c):
    s, f, g = c["saturated_quadrant_2"], c["affine_family"], c["greedy_failure"]
    alt = c["alternative_aggregate_count_reads"]
    lines = [
        "## Part C — three literal-fixture verifications", "",
        f"**{_pass(c['passed'])}** using the explicit collapse/read interpretation below.", "",
        "| Fixed check | Required | Actual | Result |", "|---|---|---|---|",
        f"| Saturated quadrant 2 successful reads | 1,140/1,140 | {s['optimal_successful_reads']:,}/{s['attempted_reads_total']:,} | {_pass(s['passed'])} |",
        f"| Affine array membership | 32/65,536 | {f['recognized_arrays']}/{f['possible_arrays']:,} | {_pass(f['passed'])} |",
        f"| Greedy failure: greedy / optimum | 0 / 99 | {g['greedy_successful_reads']} / {g['optimal_successful_reads']} | {_pass(g['passed'])} |",
        "", "### C1: literal weights and saturated quadrant", "",
        "Reuse the round-5 checkerboard with bottom-left quadrant (index 2, row-major) all ones, "
        "and the same count-frontier cost and one-collapse-per-epoch rule. The 64 unit cell reads and "
        "four 2×2 count blocks in each of the four quadrants give exactly 64 + 4(32+2+3+4) = 228 "
        "attempts per epoch. All other read weights are zero; there is no normalization or padding. "
        f"The five post-collapse budget caps are {_list(s['budgets'])} bits. Enumeration found "
        f"{s['budget_feasible_orders']} feasible orders, {s['optimal_orders']} optimal; all complete quadrant "
        f"{_list(s['optimal_completed_quadrants'])}. The read oracle uses only the frontier counts, "
        "whose sharp bounds coincide for every subquery of a saturated terminal.", "",
        "| Epoch | Collapsed block (row, col; side) | Resident bits | Successful reads |", "|---:|---|---:|---:|"]
    for i, (node, bits, reads) in enumerate(zip(s["example_optimal_order"], s["example_epoch_bits"],
                                               s["example_epoch_successful_reads"]), 1):
        block = "no collapse" if node is None else f"({node['row']}, {node['col']}; {1 << node['level']})"
        lines.append(f"| {i} | {block} | {bits} | {reads} |")
    lines += ["", "### C2: exhaustive affine membership", "",
              "Use z as the four binary coordinate bits (two for row, two for column), not as two scalar "
              "coordinates or freely chosen row/column generators. For each of the 2¹⁶ arrays, x(0) forces b "
              "and x(eₖ) XOR b forces each coefficient aₖ. Check x(z) against all sixteen cells; "
              f"{f['recognized_arrays']} arrays pass. Independent XOR enumeration of the four coordinate "
              f"planes and the constant bit gives {f['distinct_generated_affine_arrays']} distinct arrays "
              f"and the exact same family: {f['matches_generated_family']}.", "",
              "### C3: greedy counterexample", "",
              "The weights `(99,0), (0,100), (0,100), (0,100)` belong to A/B/C/D respectively. "
              "A block's weighted read is a representative **cell-detail** read inside that 2×2 block; "
              "the underlying grid is a mixed checkerboard, so after collapse its 2×2 count cannot "
              "determine the cell. A deadline at the first epoch requires at least one collapse, and "
              "the second forces the root collapse. With the round-5 frontier charge, full expansion is "
              f"{g['fully_expanded_bits']} bits, and the caps are {_list(g['budgets'])} bits. More than one "
              f"collapse is legal at a deadline; there are {g['all_reachable_frontiers']} reachable frontiers "
              f"and {g['feasible_epoch_1_frontiers']} feasible first-epoch frontiers. DP searches them all.", "",
              "Greedy cumulative loss before taking its first action is A=99, B=C=D=100, so it "
              "collapses A. It ignores that every block must lose detail by epoch 2 anyway. The optimal "
              "schedule preserves A until after epoch 1, then collapses to the root. Both lose every "
              "epoch-2 fine-detail read (root count 8 of 16, each queried cell’s sharp count range [0,1]), "
              "but only the optimal schedule preserves the 99 first-epoch reads.", "",
              "| Schedule | Epoch | Collapses | Bits | Successful reads |", "|---|---:|---|---:|---:|"]
    for name, schedule in (("Greedy", g["greedy_schedule"]), ("Optimal", g["optimal_schedule"])):
        for e, row in enumerate(schedule, 1):
            lines.append(f"| {name} | {e} | {_list(row['collapse_order'])} | {row['bits']} | {row['successful_reads']} |")
    lines += ["", "The fine-detail interpretation and a first-epoch collapse deadline are essential, not implicit "
              "in aggregate count queries. As an explicit sensitivity check, keeping the same weights and caps but "
              f"reading the 2×2 aggregate counts instead gives greedy / optimal = {alt['greedy_successful_reads']} / "
              f"{alt['optimal_successful_reads']}; the first-level collapse preserves the block aggregate. "
              "With no first-epoch deadline, postponing all collapses would also preserve A. These alternatives are "
              "not substituted for the stated greedy-failure case.", ""]
    return lines


_A_LABELS = {
    "auditor_static": "Auditor static (literal 32-bit parity)",
    "auditor_static_uniform_header": "Same static, 3-bit mode for all",
    "auditor_static_additional_header": "Same static, 32 + extra 3 on parity",
    "auditor_codec_repo_tag_static": "Same static, compact parity + repo tags",
    "repo_static": "Same static, actual repo representations",
    "auditor_clumped": "Auditor flat, clumped-only DP (2,048)",
    "repo_clumped": "Repo flat, clumped-only DP (2,048)",
    "auditor_clumped_packed": "Auditor packed, clumped-only DP (2,048)",
    "repo_clumped_packed_hypothetical": "Repo tags + packed (hypothetical), clumped DP (2,048)",
    "repo_clumped_actual_parity_remainder": "Repo flat, clumped DP with actual parity remainder",
    "auditor_mixed": "Auditor mixed offline DP",
    "auditor_mixed_packed": "Auditor mixed offline DP, packed",
    "auditor_uniform_header": "Auditor mixed DP, 3-bit mode for all",
    "auditor_uniform_header_packed": "Auditor mixed DP, 3-bit mode for all + packed",
    "auditor_additional_header": "Auditor mixed DP, 32 + extra 3 on parity",
    "auditor_additional_header_packed": "Auditor mixed DP, 32 + extra 3 on parity + packed",
    "auditor_codec_repo_tag_mixed": "Compact parity + repo tags DP",
    "auditor_codec_repo_tag_mixed_packed": "Compact parity + repo tags + packed DP",
    "repo_mixed": "Actual repo mixed offline DP",
    "repo_mixed_packed_hypothetical": "Actual repo parity + hypothetical packed flat DP",
    "repo_flat": "Actual repo all-flat DP (round-2 oracle)",
    "auditor_flat": "Auditor all-flat DP",
    "auditor_flat_packed": "Auditor all-flat DP, packed",
    "repo_routed_greedy": "Replay repo routed greedy (flat fallback)",
}


def _part_a(a):
    c, models, bridge = a["configuration"], a["models"], a["score_bridge"]
    static, repo_static = models["auditor_static"], models["repo_static"]
    mixed, flat = models["repo_mixed"], models["repo_flat"]
    packed = models["auditor_mixed_packed"]
    lines = [
        "## Part A — allocation dispute", "",
        f"**{_pass(a['passed'])}:** the auditor's 136/160 is reproducible with the compact parity "
        f"representation, but the same allocation costs {repo_static['bits']:,} bits in the actual "
        f"round-2 representations. The repo's mixed offline optimum is {mixed['score']}/160; "
        f"the historical all-flat optimum is {flat['score']}/160. There are {bridge['unexplained_scales']} "
        "unexplained scales in the bridge. The dispute is not evidence of a better allocation in the unchanged machine.", "",
        f"Use `round2_sieve.generate_stream({c['stream_seed']})` without regenerating or sorting the patterns. "
        "Scales in this report are numbered coarse to fine (0 = entire 16×16 total, 4 = raw pixels); "
        "the repo uses the reverse level numbering. Each scores one only when every aligned count is "
        "recoverable. Every candidate level's recoverable count is checked against the original grid, "
        f"and no flat candidate gained an extra complete scale from forced finer counts "
        f"(extra scales: flat {c['flat_extra_scales_over_nominal']}, packed {c['base5_extra_scales_over_nominal']}).", "",
        "### The charges", "",
        "| Scale | Aligned side | Flat payload (both) | Auditor flat + 3 | Repo flat + 1 | Repo factored parity payload + 1 |", "|---:|---:|---:|---:|---:|---:|"]
    for i, (side, cost, factored) in enumerate(zip(c["scale_sides_coarse_to_fine"], c["flat_payload_costs"],
                                                   c["repo_factored_payload_costs"])):
        lines.append(f"| {i} | {side} | {cost} | {cost + c['auditor_flat_header_bits']} | "
                     f"{cost + c['repo_flat_header_bits']} | {factored + c['repo_flat_header_bits']} |")
    lines += ["",
              "- The flat representation is **one** complete count array at the selected scale, not all the "
              "preceding arrays stored cumulatively. Summing its fields supplies all coarser scales. "
              "There is no discrepancy in the unpacked flat payload widths. The original nonfactored 2-D "
              f"count pyramid costs {_list(c['repo_pyramid2d_payload_costs'])} payload bits coarse to fine; "
              "actual count verification establishes that at each level its exact scales match flat, with "
              "strictly greater bit charge. It is therefore dominated for this objective (not necessarily "
              "for query cost).",
              "- The auditor's compact parity stores 31 independent generator bits (fix the redundant row "
              "gauge to zero), plus one bit to obtain the specified **32-bit total**. Its encoder/decoder "
              "is separate from the repo's `FactoredParityPyramid`, which stores two one-dimensional "
              "count pyramids, with one known gauge bit per level. The full payload is 9+7+11+15+15 = 57 bits, "
              "plus one tag = **58 bits per parity**. The compact parity reconstructs exactly but doesn't "
              "retain the same ready-made count hierarchy; it is a change in representation, not merely a tag choice.",
              "- One-bit repo mode tags versus three-bit auditor flat headers save 2 bits per flat record: "
              "32 bits for these 16 clumped records, or 64 bits if all 32 records are flat.",
              "- Base-5 packing of 64 two-by-two counts has exact width ceil(log₂(5⁶⁴)) = 149 instead of 192, "
              "a 43-bit saving at Scale 3. The actual round-2 flat store does not do this. A distinct codec "
              "encodes and decodes all 64 base-5 digits for the packed counterfactual. Scales are unchanged at a fixed retention level.",
              "", "### Reproduce the fixed 12 Scale-2 / 4 raw allocation", "",
              f"Assign raw Scale 4 to the first four clumped arrivals (indices {_list(c['static_raw_clumped_ids'])}); "
              "the remaining twelve use Scale 2. All sixteen parity patterns pass the sieve, and all sixteen "
              "clumped ones fail it. The choice of four clumped patterns does not affect the scores on this fixture.", "",
              "| Ledger | Parity bits | Clumped bits | Payload bits | Header bits | Total bits | Exact scales (parity + clumped) | Fits 2,560? |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    for key in ("auditor_static", "auditor_static_uniform_header", "auditor_static_additional_header",
                "auditor_codec_repo_tag_static", "repo_static"):
        m = models[key]
        lines.append(f"| {_A_LABELS[key]} | {m['parity_bits']} | {m['clumped_bits']} | {m['payload_bits']} | "
                     f"{m['header_bits']} | {m['bits']} | {m['parity_score']} + {m['clumped_score']} = {m['score']} | "
                     f"{'yes' if m['feasible'] else 'NO'} |")
    lines += ["",
              "Literal auditor: 16×32 + 12×(80+3) + 4×(256+3) = **2,544 bits**, leaving 16 bits; "
              "16×5 + 12×3 + 4×5 = **136 scales** (56 clumped). Actual repo: 16×58 + 12×81 + 4×257 "
              f"= **{repo_static['bits']:,} bits**, over budget by {-repo_static['headroom_bits']} bits. "
              "The unbudgeted allocation still recovers 136 scales; it is not a valid 2,560-bit repo allocation. "
              "If only the ledger is changed, retaining the auditor compact parity codec and charging the "
              "repo one-bit tag, the 136 scales fit in 2,512 bits. The new representation is valid; it is "
              "not a point in the unchanged repo’s count-pyramid candidate set.", "",
              "The phrase ‘3-bit header per pattern’ is not consistent with 512 total parity bits if it "
              "also applies to the 31 parity generators. Charging 31+3 yields 2,576 bits (16 over); "
              "charging 32+3 yields 2,592 (32 over). Both alternatives are measured, without replacing the "
              "auditor's explicit 32-bit/512-bit parity premise.", "", "### Full-knowledge offline optima and cross-prices", "",
              "For each pattern, enumerate all five flat levels and (when permitted by the model and the sieve) "
              "the compact full parity or all five factored parity levels. Dynamic programming retains the "
              "minimum bit charge for each attainable total exact-scale score. This is exact: an allocation "
              "with the same score and greater cost cannot help any independent later choice. Choose the "
              "highest feasible score, then the minimum bits, then deterministic finer-level/arrival tie-breaks. "
              "Every pattern receives a state. This is not a streaming coarsening planner.", "",
              "The table includes the independent 2,048-bit clumped subproblem, the smaller actual-repo "
              "parity remainder, the full 2,560-bit DP (mixed and all-flat), the packed alternatives, and "
              "the unchanged routed greedy replay. Scores in the clumped-only rows are out of 80, others 160. "
              "The last columns re-encode that **same retention allocation** (not reoptimizing) under literal "
              "auditor unpacked or actual repo formats. An asterisk marks exceeding the row's budget; "
              "the score is still recoverable if those bits were available. All scores, allocation records, "
              "headers, and additional cross-prices including packed are in JSON.", "",
              "| Model | Budget | Chosen bits | Exact / possible | Clumped | Auditor unpacked bits | Actual repo bits |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    def cross(m, model):
        p = m["same_retention_cross_prices"][model]
        if not p["defined"]:
            return "undefined"
        return f"{p['bits']:,}{'' if p['feasible'] else '*'}"
    for key, m in models.items():
        if key.startswith("auditor_static") or key in {"auditor_codec_repo_tag_static", "repo_static"}:
            continue
        lines.append(f"| {_A_LABELS[key]} | {m['budget_bits']:,} | {m['bits']:,} | {m['score']}/{m['possible_scales']} | "
                     f"{m['clumped_score']}/80 | {cross(m, 'auditor_literal')} | {cross(m, 'repo_actual')} |")
    lines += ["",
              f"**Packed 138 claim:** with literal parity charges the allocation is "
              f"{packed['histogram']['clumped/base5/scale_3']} clumped at packed Scale 3 and "
              f"{packed['histogram']['clumped/flat/scale_2']} at Scale 2: "
              f"{packed['clumped_bits']:,} clumped bits + {packed['parity_bits']} parity = "
              f"**{packed['bits']:,} bits**, {packed['clumped_score']} clumped + {packed['parity_score']} parity "
              f"= **{packed['score']}/160**. Each of those ten packed states saves 43 bits (430 total) versus "
              "unpacked for that retention split. The DP gains two scales vs the auditor unpacked optimum. "
              "Adding the packed option to the actual repo parity and one-bit flat model would gain only "
              f"{models['repo_mixed_packed_hypothetical']['score'] - mixed['score']} scale in this comparison; "
              "that is not the repo's current codec.", "",
              "### Reconcile the gap without moving a pass line", "",
              f"The nominal 2,048-bit clumped-only optimum is {models['repo_clumped']['score']}/80 "
              f"in the repo accounting, at {models['repo_clumped']['bits']:,} bits. But keeping all "
              "16 full repo parity pyramids costs 928 bits, not 512, so leaves **1,632** bits. "
              f"At that cap the clumped optimum is {models['repo_clumped_actual_parity_remainder']['score']}/80 "
              f"({models['repo_clumped_actual_parity_remainder']['bits']:,} bits). The unrestricted mixed DP "
              "could coarsen the factored parity states or select flat ones, but chooses all full parity "
              "states and reaches the same 131. The measured routed greedy baseline also reaches 131: "
              "the offline oracle does not beat that replay here. The old 95 oracle never had parity options.", "",
              "| Rule change, followed by full reoptimization | Fixed-allocation bit delta | Optimum scale delta | Running score |",
              "|---|---:|---:|---:|"]
    for step in bridge["steps"]:
        lines.append(f"| {step['effect']} | {step['fixed_allocation_bits_delta']:+,} | {step['score_delta']:+} | "
                     f"{models[step['to']]['score']} |")
    lines += ["",
              "The fixed-allocation +3,184-bit figure is the penalty for replacing 16 full factored "
              "parity states by 16 full raw flat arrays (16×(256−57)), before reoptimizing the now all-flat "
              "allocation. It is not a claim that the reoptimized all-flat store costs that many extra bits.", "",
              f"The mixed gap is 136−{mixed['score']} = {bridge['auditor_to_repo_mixed_gap']} scales, and the "
              f"all-flat gap is 136−{flat['score']} = {bridge['auditor_to_repo_flat_gap']} = 5+36. "
              "Changing the literal auditor’s flat headers to repo mode tags alters cost but not this mixed optimum; "
              "the uniform three-bit header variant has one fewer scale (135 unpacked or 137 packed). "
              f"Unexplained scales: **{bridge['unexplained_scales']}**. The old all-flat score is reproduced, "
              "not contradicted, by the auditor's different permissible representation.", ""]
    return lines


def render_report(result: dict) -> str:
    a, b, c = result["part_a"], result["part_b"], result["part_c"]
    repeat = result["reproducibility"]
    lines = [
        "# Fractal Round 6 — allocation, plaquettes, and literal fixtures", "",
        f"Base: `{result['round5_base']}` (`codex/fractal-round5`); branch: `{result['branch']}`. "
        "Standalone exact-switch experiment only; no training/generation-path change.", "",
        "| Part | Verdict | Key measurement |", "|---|---|---|",
        f"| A | {_pass(a['passed'])} | {a['models']['auditor_static']['score']} auditor; "
        f"{a['models']['repo_mixed']['score']} actual mixed optimum; {a['models']['repo_flat']['score']} actual all-flat optimum |",
        f"| B | {b['verdict']} | {b['standard']['exact_pattern_scales']}/160 standard; "
        f"{b['overlay']['exact_pattern_scales']}/160 overlay; mean clumped &#124;D&#124; {b['standard']['mean_D_clumped']} |",
        f"| C | {_pass(c['passed'])} | {c['saturated_quadrant_2']['optimal_successful_reads']:,}/"
        f"{c['saturated_quadrant_2']['attempted_reads_total']:,}; "
        f"{c['affine_family']['recognized_arrays']}/{c['affine_family']['possible_arrays']:,}; "
        f"greedy {c['greedy_failure']['greedy_successful_reads']} vs optimal "
        f"{c['greedy_failure']['optimal_successful_reads']} (explicit detail/deadline fixture) |", "",
        "The requested thresholds are applied unchanged; the measurements below are not fitted to them.", "",
    ]
    lines += _part_a(a) + _part_b(b) + _part_c(c)
    lines += ["## Verification", "",
              "Regenerate from the repo root:", "", "```sh", "python -m training.fractal.round6 --record-tests", "```", "",
              f"Python {result['python']}; {result['platform']}.", "",
              f"Two fresh interpreter runs: {result['runtime_seconds']:.3f}s and "
              f"{repeat['second_runtime_seconds']:.3f}s. Non-runtime deep equality: **{repeat['non_runtime_equal']}**.", "",
              f"First SHA-256 `{repeat['first_non_runtime_sha256']}`; second SHA-256 "
              f"`{repeat['second_non_runtime_sha256']}`. The JSON retains the whole second result as well as the first. "
              "Timing and test output metadata are not inputs to the measurement hash.", ""]
    for test in result["verification"]:
        lines += [f"### {test['scope']}", "", "```sh", " ".join(test["command"]), "```", "",
                  f"Exit code: {test['exit_code']}.", "", "```text"]
        lines += test["stdout"].strip().splitlines()[-(4 if test["exit_code"] == 0 else 8):]
        if test["stderr"].strip():
            lines += test["stderr"].strip().splitlines()[-8:]
        lines += ["```", ""]
    if any(t["scope"] == "full_suite" and t["exit_code"] != 0 for t in result["verification"]):
        lines += ["Full-suite collection fails at the same missing pinned-base files as round 5: "
                  "`.github/workflows/grow.yml` and `training/reports/retained-skills/work-order-cases.json`. "
                  "The four collection errors were also reproduced before this round's new tests. "
                  "The experiment does not repair unrelated missing files or claim full-project success. "
                  "The JSON contains unedited stdout/stderr and exit codes for every test command.", ""]
    lines += [
        "## Disclaimer", "",
        "- **Assumptions.** All costs are logical payload bits including the specified tags, boundary flag and "
        "Rice parameter, not physical memory, Python heap, encoder workspace, compute, or bus traffic. "
        "Like the pinned round-2 store, all records have known indexed slot lengths and grid dimensions; "
        "an unframed concatenated stream would require separately charged lengths or self-delimiting codes. "
        "Part A prioritizes the explicit 32 parity bits (including its tag) and uses three-bit headers on "
        "flat auditor allocations; it also tests the universal and additional-header interpretations. "
        "Part B fixes seed 20261214 for the new overlays, samples endpoints uniformly conditional on area, "
        "and awards fallback complete levels only (repo-forced extra full levels are separately checked). "
        "Part C uses the inherited round-5 budgets and aligned count queries, saturates quadrant 2 to one "
        "(zero saturation is also tested), scores after collapse, and uses the explicit first-epoch and "
        "fine-detail read assumptions for the greedy counterexample as documented above.",
        "- **Alternatives rejected and why.** The 95-scale all-flat oracle cannot be used as a mixed-allocation "
        "benchmark; its candidate set excludes the sieve. We did not silently equate the 31-bit parity generator "
        "payload with the 57-bit factored count-pyramid payload, assume the repo already packs base-5 digits, "
        "or add coarse arrays redundantly. We did not change the standard stream, adjust thresholds, use "
        "oracle labels in the plaquette decoder, or score partial scales. A per-class quota or greedy knapsack "
        "would not establish the requested offline maximum. For the Rice code, a fixed-width sparse-index "
        "list or explicit D cardinality would change the requested charge; the frame length is used instead. "
        "For C3, 2×2 aggregate queries survive the first collapse, and no epoch-1 deadline permits postponing "
        "collapse: neither reproduces the stated counterexample. Those are measured/tested as alternatives, "
        "not hidden changes to the primary fixtures.",
        "- **What could be wrong.** The auditor might intend a genuinely uniform framing tax or count-query "
        "cost model rather than the explicit storage-only parity charge. The auditor's compact generator "
        "codec and plaquette codec may read/reconstruct more bits and take more switch operations to answer "
        "counts than the factored pyramid. These experiments establish existence, exactness and offline "
        "storage performance, not cheap incremental reads, online admission, hardware cost, or generalization. "
        "Solid rectangles induce sparse mixed differences; natural or random high-curvature inputs may erase "
        "the advantage. The overlay uses one specified seed and distribution, not all rectangles, all mixtures, "
        "or natural images. C3 is not determined solely by its weights and final deadline without defining "
        "the read granularity and earlier deadline; the pass is conditional on the explicit fixture. "
        "Full-project verification is blocked if the unrelated base files are absent.",
        "- **Evidence that would change this conclusion.** A different complete auditor bit ledger, a cost model "
        "charging record framing or query operations, a counterexample to the inverse or exact-count verification, "
        "a feasible better allocation under the same candidate set, or an independent reproduction disagreeing "
        "with the DP would reopen A or B. Predeclared additional budgets and independent streams (including "
        "high-curvature and non-rectangular overlays) plus a fixed online/read-cost comparison would test B beyond "
        "this fixture. A fully specified alternative C3 read/deadline trace could change its verdict. Restoring the "
        "missing base fixtures would allow full-suite verification.", "",
    ]
    return "\n".join(lines)
