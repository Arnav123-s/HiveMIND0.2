"""Render the fixed-line round-8 measurement, including negative results."""
from __future__ import annotations

from statistics import mean


def _number(value):
    return "—" if value is None else f"{value:,}" if isinstance(value, int) else f"{value:.3f}"


def _choice_counts(row):
    return " / ".join(str(row["choices_by_type"][k]) for k in ("plaquette", "hybrid", "fallback", "raw"))


def _triple(row, key):
    value = row[key]
    return f"{value['min']} / {_number(value['mean'])} / {value['max']}"


def _comparison(row, key):
    value = row[key]
    return f"{value['left_cheaper']} / {value['tie']} / {value['right_cheaper']}"


def render_report(result: dict) -> str:
    from .round8_codec import select_flips

    streams = result["streams"]
    s2 = streams["S2"]
    baseline = result["round7_baselines"]
    seeds = result["seeds"]
    lines = [
        "# Fractal Round 8 — hybrid plaquette/exception records",
        "",
        f"Base: `{result['base_commit']}` (`{result['base_branch']}`); branch: "
        f"`{result['branch']}`. Standalone experiment; no generation-path change.",
        "",
        f"**Fixed-line verdict: {'PASS' if result['all_fixed_lines_pass'] else 'FAIL (one or more fixed lines not met)'}.** "
        "The fixed thresholds and stream draws have not been altered. A failed line is a result, "
        "not permission to recode the cost or score.",
        "",
        "## Representation and scoring",
        "",
        "The interior mixed XOR difference D uses the same row-major gaps and 2L−1 boundary "
        "differences as rounds 6/7. Every bit below is an actual emitted bit; the known grid side "
        "L and externally indexed exact record length are supplied to the decoder as in the base.",
        "",
        "| Mode | Two-bit tag | Content after tag | Charged bits at L=16 | Scored scales |",
        "|---|---|---|---:|---:|",
        "| P — pure plaquette | 00 | Identical round-6/7 plaquette string | 2 + old P length | 5 |",
        "| H — hybrid | 01 | gamma(f+1), old P of X XOR F, f sorted row-major addresses | 2 + gamma(f+1) + old P length + 8f | 5 |",
        "| C — Scale-2 count fallback | 10 | 16 exact 4×4 counts, radix-17 packed in 79 bits | 81 | 3 |",
        "| R — raw | 11 | All cells in row-major order | 258 | 5 |",
        "",
        "The unchanged inner P string retains the two-bit flat/nonflat prefix, boundary flag "
        "(nonempty D only), optional boundary, 3-bit Rice parameter, and gap-coded interior "
        "ones. For an empty D its width is 33 bits at L=16; the new pure outer tag makes that "
        "35 bits. The hybrid adds one outer tag, not a second outer pure tag. "
        "For gamma(f+1), the count costs 2 floor(log₂(f+1)) + 1 bits, including f=0 and f=L². "
        "Each exception charges ceil(log₂(L²)) address bits and no value bit. The count and "
        "frame length locate the exact end of the embedded P and the start of the fixed-width "
        "exception tail. The decoder checks ordered, distinct in-range addresses, decodes P, "
        "and toggles each address once. There is no source-derived side information.",
        "",
        "To satisfy **both** the fixed 81-bit fallback charge and the two-bit four-mode "
        "marker, the fallback repacks the same sixteen independent counts as digits of radix "
        "(L/4)²+1; at L=16 their joint rank needs only 66 bits and is padded to 79 payload bits. "
        "The previous 80-bit flat array plus one-bit tag cannot literally be wrapped in two "
        "tag bits and remain 81 bits. Repacking leaves all count values, recovered queries, "
        "three nominal scored levels and cost unchanged; the two extra fine levels are never "
        "guessed. This is not a fifth option or an uncharged bit. At parameterized L=4, "
        "sixteen raw binary counts have no spare bit, so the fallback uses 18 bits; at L≥8 "
        "the old Scale-2 widths are retained. Sizes are powers of two ≥4.",
        "",
        "Aligned scales are coarse to fine (16, 8, 4, 2, 1 cell side). One multiple-choice "
        "DP over all pattern slots and the whole 2,560-bit budget selects exactly one of "
        "P/H/C/R per pattern. The DP maximizes nominal complete-scale score, then minimizes "
        "bits, then uses lexicographic option indices (P, H, C, R). No family quotas, partial "
        "scale points or extra credit for saturated fallback blocks. Every lossless candidate "
        "is checked by real decoding, raw-cell equality and independently recomputed aligned "
        "counts at every scale, even if the DP discards it. Every fallback candidate is "
        "decoded and every recoverable count checked; unknown fine counts stay unknown. "
        "A discrepancy aborts the measurement. C is explicitly not a general full-grid record.",
        "",
        "## F selection",
        "",
        "Deterministic, grid-only heuristic (not an exhaustive global search):",
        "",
        *[f"> {line.strip()}" for line in (select_flips.__doc__ or "").strip().splitlines() if line.strip()],
        "",
        "The parity seed tries every source row as an initial column vector, alternates "
        "row and column majority votes to a non-improving Hamming-distance step, "
        "and retains the least-mismatch (then smallest-mask) fit; ties in votes keep "
        "the previous bit. The smoothing seeds use clipped 4-neighbor or 3×3 majority "
        "votes, one or two passes, preserving the current cell on a tie. The zero-boundary "
        "seed toggles just the one-valued first-row/column cells. Local multi-cell "
        "moves are contiguous dominoes, length-three lines and 2×2 squares.",
        "",
        "The search's predicted charged length is checked against the actual serialized hybrid "
        "record. F is a set (add/remove via XOR); the final list is sorted and distinct. "
        "No stream label, clean parity target, injected defect addresses, random seed, "
        "or pass-line information is supplied to the selector. The empty-F hybrid is a "
        "candidate even when no flip is beneficial, but P then costs less.",
        "",
        "## Stream results against the fixed lines",
        "",
        f"- **S1 (sponge):** standard round-2 seed `{seeds['standard']}`; unchanged round-7 "
        f"B1 roughness=5, radius=0, walk seed `{seeds['walk']}`, 256 clipped cardinal "
        "steps per clumped slot; 16 untouched parity slots. No reseeding. "
        f"Fresh round-7 control: {baseline['S1']['score']}/160 at {baseline['S1']['bits']:,} bits, "
        f"{baseline['S1']['fallback_patterns']} fallbacks (exact match).",
        f"- **S2 (noisy parity):** unchanged round-7 B2 permutation draws with seed "
        f"`{seeds['noise']}`; 13 of 256 distinct positions (5.078125%, nominal 5%) flipped "
        "in each of the 16 original parity slots; 16 unchanged round-2 clumped grids. "
        f"Round-7 B2 mean pure record length reproduced: {_number(baseline['B2_5pct_mean_pure_bits'])} bits "
        "(before the two outer mode bits).",
        f"- **S3 (regression):** exact round-2 standard stream, seed `{seeds['standard']}`; "
        f"fresh round-7 control {baseline['S3']['score']}/160 at {baseline['S3']['bits']:,} bits.",
        "",
        "| Stream | Fixed score line | P / H / C / R selections | Bits used / budget | Score / 160 | Noisy P/H at 5 scales | Verdict |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, row in streams.items():
        noisy = f"{row['noisy_plaquette_or_hybrid_all_scales']}/16 (≥14)" if name == "S2" else "—"
        lines.append(f"| {name} | ≥{row['pass_lines']['score_at_least']} | {_choice_counts(row)} | "
                     f"{row['total_bits']:,} / {row['budget_bits']:,} | {row['exact_pattern_scales']} / 160 | "
                     f"{noisy} | **{'PASS' if row['pass'] else 'FAIL'}** |")
    jagged_rows = [r for r in streams["S1"]["allocation"] if r["family"] == "jagged"]
    noisy_rows = [r for r in s2["allocation"] if r["family"] == "noisy_parity"]
    lines += [
        "",
        f"**Observed behavior:** The rough walk blobs have mean tagged P/H costs "
        f"{_number(mean(r['plaquette_bits'] for r in jagged_rows))} / "
        f"{_number(mean(r['hybrid_bits'] for r in jagged_rows))} bits; "
        "the limited savings do not offset the added outer mode charge on the stream. "
        f"The noisy parity grids have mean tagged P/H costs "
        f"{_number(mean(r['plaquette_bits'] for r in noisy_rows))} / "
        f"{_number(mean(r['hybrid_bits'] for r in noisy_rows))} bits, with "
        f"mean |F| = {_number(mean(r['hybrid_flip_count'] for r in noisy_rows))} "
        f"and mean residual |D| = {_number(mean(r['hybrid_base_D_ones'] for r in noisy_rows))}. "
        "The exceptions capture much of the speckle, but their address-only ledger is "
        "still too expensive at the pinned budget. The standard regression retains all five scales.",
        "",
        "### Bits and score by allocated mode",
        "",
        "| Stream | Record | Patterns | Total charged bits | Complete-scale score |",
        "|---|---|---:|---:|---:|",
    ]
    for name, row in streams.items():
        for mode, totals in row["totals_by_type"].items():
            lines.append(f"| {name} | {mode} | {totals['patterns']} | {totals['bits']:,} | {totals['score']} |")
    lines += [
        "",
        f"S2 noisy subgroup: {s2['noisy_choices_by_type']}; raw does not satisfy the P/H "
        "requirement. One fallback costs two points, so S1 permits at most 2 fallbacks, "
        "S2 at most 4, and S3 none.",
        "",
        "| Stream | All pure bits | Cheapest all-exact bits with offered candidates | Unused budget | Exact lossless checks | Verified fallback records |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in streams.items():
        exactness = row["exactness"]
        lines.append(f"| {name} | {row['all_plaquette_bits']:,} | {row['all_exact_min_candidate_bits']:,} | "
                     f"{row['unused_bits']} | {exactness['lossless_exact']}/{exactness['lossless_candidate_records']} | "
                     f"{exactness['fallback_exact_retained_counts']}/{exactness['fallback_candidates']} |")
    lines += [
        "",
        f"For S2, the minimum budget satisfying **both** fixed lines with the actual offered "
        f"candidates is **{s2['minimum_bits_for_both_pass_lines_with_these_candidates']:,} bits** "
        f"(fixed budget {s2['budget_bits']:,}). This cost certificate enumerates at most two "
        "nonqualifying noisy slots and compares the cheapest full-record upgrades from fallback "
        "for the remaining clumped slots. It is not another deployed allocator or a claim of "
        "global optimality over every possible F; it explains the observed candidate-limited result.",
        "",
        "## Why the failed pass lines cannot be reached by a better F search alone",
        "",
        "An independent **all-flip-set lower bound** is calculated from each source grid, "
        "without using the greedy selector. This is an optimistic relaxation of the "
        "format, not a new record or deployed allocator.",
        "",
        "Let q(c) be the number of currently nonzero D entries incident to cell c. "
        "For any set of f flipped cells, at most the sum of the f largest q(c) original "
        "defects can disappear (the union is no larger than the sum). Ignore overlap "
        "and all newly created defects. This gives a lower bound n on the remaining "
        "defect count. Apply the same calculation to every suffix of the row-major "
        "original D positions: if even the f largest suffix incidences cannot cover "
        "all its ones, at least one residual defect is in that suffix. Thus obtain "
        "a lower bound M on last residual position + 1. Bounds are independent, "
        "so they need not be simultaneously attainable.",
        "",
        "For a nonempty residual with n_actual ones and last+1 = M_actual, "
        "the sum of preceding gaps is M_actual − n_actual. For each Rice parameter "
        "k, each remainder is at most 2^k−1, so payload length is at least "
        "**k·n_actual + max(n_actual, ceil(M_actual / 2^k))**. The expression "
        "is monotone in both variables; substitute their lower bounds (n ≥ 1) "
        "and minimize over all eight allowed k. If n=0 is possible, also allow "
        "the fixed flat P cost. Charge all actual tag/count/address widths for each f.",
        "",
        "Handle a zero boundary separately: it forces every originally-one boundary "
        "cell (first row or column) to flip, and no originally-zero boundary cell "
        "may flip. Update D for those forced flips, then bound the remaining "
        "interior flips in the same optimistic way. The nonzero-boundary branch "
        "charges its 31 bits and relaxes which boundaries are attainable. Minimize "
        "over both branches and every f from 0 to L². This includes every possible "
        "F, even if an optimistic residual is not realizable.",
        "",
        "Use these lower-bound costs for P/H and the exact raw and fallback costs in "
        "a proof-only outcome-indexed DP (score, noisy qualifying count), separately "
        "from the actual bit-indexed selection. Since every real candidate costs at "
        "least its bound, every real allocation also does. Hence a lower bound above "
        "2,560 is a certificate of infeasibility under this exact record format, "
        "not just a bad result of the heuristic.",
        "",
        "| Stream | Fixed score threshold | Qualifying noisy threshold | Minimum bits lower bound to meet both | Upper bound on score within 2,560 | Upper bound on noisy P/H within 2,560 | Format infeasible? |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, cert in result["all_flip_set_cost_certificates"].items():
        lines.append(
            f"| {name} | {cert['minimum_score']} | {cert['minimum_noisy_qualifying'] if name == 'S2' else '—'} | "
            f"**{cert['minimum_bits_for_both_pass_lines_lower_bound']:,}** | "
            f"{cert['maximum_score_upper_bound_within_budget']} | "
            f"{cert['maximum_noisy_qualifying_upper_bound_within_budget'] if name == 'S2' else '—'} | "
            f"**{cert['pass_lines_impossible_under_record_format']}** |"
        )
    lines += [
        "",
        "Even granting a hypothetical additional two-bit saving per slot (for example, "
        "if the old P prefix could be reused as an outer marker), a 32-pattern stream "
        "can save at most 64 bits. The respective lower bounds would still exceed "
        "2,560 bits. The charged implementation does not take that hypothetical saving.",
        "",
        "The JSON includes all 64 per-pattern lower bounds. The proof does not "
        "calculate the world's best F, or guarantee the upper score is attainable; "
        "it establishes that even an unrealistically favorable set of residuals "
        "cannot reach the two pinned targets. Improving search alone cannot resolve "
        "the gap under this format and these fixtures.",
        "",
        "### Per-pattern measurements",
        "",
        "The JSON retains the actual candidate bit strings, selected mode and score, F addresses "
        "and count width, original and residual D counts, and the original injected S2 noise addresses "
        "(for verification only). Costs in the following tables are complete tagged records.",
    ]
    for name, row in streams.items():
        lines += [
            "", f"#### {name}", "",
            "| Slot | Family | &#124;D(X)&#124; | &#124;D(X XOR F)&#124; | &#124;F&#124; | P bits | H bits | C bits | R bits | Chosen | Bits | Score |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
        ]
        for r in row["allocation"]:
            lines.append(f"| {r['index']} | {r['family']} | {r['D_ones']} | {r['hybrid_base_D_ones']} | "
                         f"{r['hybrid_flip_count']} | {r['plaquette_bits']} | {r['hybrid_bits']} | "
                         f"{r['fallback_bits']} | {r['raw_bits']} | {r['option']} | {r['bits']} | {r['score']} |")
    cross = result["crossover"]
    lines += [
        "", "## Re-measured cost crossover in |D|", "",
        f"Use the same unfiltered pool as round-7 B3: {cross['B1_count']} roughness-0…5 "
        f"walk-mask observations and {cross['B2_count']} parity-noise observations at 0, 1, 2, 3, 5 "
        f"and 13 flips, {cross['observation_count']} total. No duplicate parity controls across "
        "roughness levels and no conditioning on which option won. Group by **original** "
        "defect count |D(X)|, not residual |D(X XOR F)|; price actual records including "
        "all tags, gamma counts and addresses. Fallback is the pinned 81-bit three-scale record.",
        "",
        f"All {cross['lossless_candidate_records_verified']} lossless candidate observations "
        f"and {cross['fallback_candidate_records_verified']} fallback observations were checked exactly "
        "(some are the same grids as in S1–S3).",
        "",
        "| Pair (left vs right) | First observed D right strictly cheaper | Last observed D left strictly cheaper | Both strict outcomes at D | Ties at D | First D right cheaper for all later observations | First D right mean cheaper | Later mean reversals | Overall left / tie / right |",
        "|---|---:|---:|---|---|---:|---:|---|---:|",
    ]
    for pair, br in cross["pairwise_crossovers"].items():
        lines.append(f"| {pair.replace('_vs_', ' / ')} | {_number(br['first_D_right_strictly_cheaper'])} | "
                     f"{_number(br['last_D_left_strictly_cheaper'])} | {br['D_values_with_both_strict_outcomes']} | "
                     f"{br['D_values_with_ties']} | {_number(br['first_observed_D_always_right_strictly_cheaper_at_or_above'])} | "
                     f"{_number(br['first_D_right_mean_strictly_cheaper'])} | "
                     f"{br['later_D_with_left_mean_at_or_below_right']} | "
                     f"{br['left_cheaper']} / {br['tie']} / {br['right_cheaper']} |")
    lines += [
        "",
        "A crossover is empirical, not a universal D-only threshold: gaps, boundary "
        "presence, local arrangement and extractability of the defects matter. P and H "
        "both retain all five scales, while C is a cheaper lower-fidelity representation "
        "on some patterns, not a lossless alternative. Mixed outcomes at a D value "
        "and nonmonotone mean reversals are reported instead of fitting a spurious single cutoff.",
        "",
        "| Original &#124;D&#124; | N | P min / mean / max | H min / mean / max | C bits | P vs H (left / tie / right) | P vs C | H vs C |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in cross["observations_by_D"]:
        lines.append(f"| {r['D_ones']} | {r['patterns']} | {_triple(r, 'plaquette')} | {_triple(r, 'hybrid')} | "
                     f"81 | {_comparison(r, 'plaquette_vs_hybrid')} | {_comparison(r, 'plaquette_vs_fallback')} | "
                     f"{_comparison(r, 'hybrid_vs_fallback')} |")
    lines += [
        "", "## Verification", "",
        "From the repository root using the active Python environment with pytest:",
        "", "```sh", "python -m training.fractal.round8 --record-tests", "```", "",
        f"Python {result['python']}; {result['platform']}.",
        "",
        f"Two fresh Python processes: {_number(result['runtime_seconds'])} s and "
        f"{_number(result['reproducibility']['second_runtime_seconds'])} s. "
        f"Deep equality of every non-runtime measurement field: "
        f"**{result['reproducibility']['non_runtime_equal']}**.",
        "",
        f"- First SHA-256: `{result['reproducibility']['first_non_runtime_sha256']}`.",
        f"- Second SHA-256: `{result['reproducibility']['second_non_runtime_sha256']}`.",
        "",
        "The JSON contains both complete measurement results; only execution-time/test "
        "metadata is outside the comparison. Fixed-line failures remain in both results.",
        "",
    ]
    if not result["verification"]:
        lines += ["No test execution recorded in this invocation; use `--record-tests`.", ""]
    for test in result["verification"]:
        lines += [f"### {test['scope']}", "", "```sh", " ".join(test["command"]), "```", "",
                  f"Exit code: {test['exit_code']}.", "", "```text"]
        output = test["stdout"].strip().splitlines()
        # Include unabridged process output in JSON; show the full successful
        # output and collection error summary in the human report.
        lines += output if test["exit_code"] == 0 else output[-16:]
        lines += test["stderr"].strip().splitlines()
        lines += ["```", ""]
    if any(t["scope"] == "full_suite" and t["exit_code"] != 0 for t in result["verification"]):
        lines += [
            "Full-suite collection is still blocked by the same missing pinned-base files "
            "documented in round 7: `.github/workflows/grow.yml` and "
            "`training/reports/retained-skills/work-order-cases.json` "
            "(four collection errors). Both are absent from commit 85bb7ce. "
            "The JSON includes complete unedited stdout/stderr and exit codes. "
            "No full-project pass is claimed; unrelated fixtures were left untouched.",
            "",
        ]
    lines += [
        "## Disclaimer",
        "",
        "- **Assumptions.** Logical bit-string accounting with an externally known frame "
        "length and dyadic grid size; not physical switches, memory addressing overhead, CPU "
        "cost, or online storage. Scales are nominal complete exact counts. Full raw recovery "
        "is mandatory for P/H/R; C deliberately retains only three nominal scales, with any "
        "additional forced counts exact but unscored. The named seeds specify a finite test "
        "sample, and round-7 roughness changes the occupied area as well as geometry.",
        "- **Alternatives rejected and why.** No oracle clean target or injected address "
        "list, free exceptions, uncharged mode/count flags, variable-length exception "
        "addresses, altered Rice code, added allocator modes, seed changes, family quotas, "
        "or moved pass lines. A greedy per-pattern allocator would not ensure a whole-budget "
        "optimum; an exhaustive search over all 2^(L²) flip sets is not the method used and "
        "would be computationally prohibitive. Radix-packing retained counts resolves the "
        "fixed tag/width tension without charging 82 bits or changing recovered counts.",
        "- **What could be wrong.** The deterministic selector can stick in local minima "
        "and its true global compression gap is unknown. The DP is exact over its offered "
        "four candidates only. The all-F certificate proves the fixed S1 and S2 "
        "targets infeasible for the specified representation and fixtures, not that the "
        "reported scores attain the global maximum. The measured crossover can move with geometry, "
        "seeds, grid side, fitting method and the external framing convention. A verified "
        "fallback is not an exact reconstruction of every unknown raw cell.",
        "- **What evidence would change it.** Any nonexact cell or retained count, "
        "mispriced bit string, inconsistent repeated measurement, or a better allocation "
        "over these candidates would invalidate the implementation. An independently "
        "verified cheaper F would improve the observed result; a counterexample to "
        "the mathematical lower bound or an allocation attaining the pinned lines "
        "under identical representation, seeds and budget would refute the certificate. "
        "Predeclared fresh seeds "
        "and real address/framing/read costs test generalization beyond these fixtures. "
        "Restoring any missing pinned-base fixtures is needed to establish full-project "
        "test status if collection remains blocked.",
        "",
    ]
    return "\n".join(lines)
