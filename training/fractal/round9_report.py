"""Render Round 9: the measured format frontier before the pass-line verdicts."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from shlex import join

MODES = ("plaquette", "hybrid", "fallback0", "fallback1", "fallback2", "fallback3", "raw")
SHORT = {name: abbreviation for name, abbreviation in zip(MODES, ("P", "H", "C0", "C1", "C2", "C3", "R"))}


def _number(value):
    if value is None:
        return "—"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _triple(row, key):
    value = row[key]
    if value["min"] == value["max"]:
        return _number(value["min"])
    return f"{_number(value['min'])} / {_number(value['mean'])} / {_number(value['max'])}"


def _counts(row):
    return " / ".join(str(row["choices_by_type"].get(k, 0)) for k in MODES)


def _rate(score, total=160):
    return f"{score}/{total}"


def render_report(result: dict) -> str:
    streams = result["streams"]
    seeds = result["seeds"]
    lines = [
        "# Fractal Round 9 — exact entropy-priced hybrid and count ladder",
        "",
        f"Base: `{result['base_commit']}` (`{result['base_branch']}`); branch: "
        f"`{result['branch']}`. Standalone 16×16 experiment; no generation-path change.",
        "",
        "Round 8's certificate put its old S1/S2 fixed targets beyond 2,560 bits "
        "(at least 2,637 and 2,790 bits, respectively). This round changes the encoding "
        "and restores cheaper count options; it does not reseed or change the grids.",
        "",
        "## Stage 1 — new format",
        "",
        "All lengths are emitted, decodable logical bits, including every selected mode "
        "and count field. As in rounds 6–8, the indexed frame supplies the record length "
        "and the decoder knows the grid dimensions. The five aligned count levels are "
        "numbered 0–4, coarse to fine (16, 8, 4, 2, and 1 cell block sides).",
        "",
        "| Candidate | Marker | Payload after marker | Exact charge at side 16 | Nominal exact scales |",
        "|---|---|---|---:|---:|",
        "| P | 00 | Unmodified round-6 plaquette encoding | 2 + old P length | 5 |",
        "| H | 01 | gamma(f+1), hybrid base, rank of sorted f-cell exception set | 2 + gamma length + base length + E(256,f) | 5 |",
        "| C0 | 1, 10-bit frame | Exact total count, 9 bits | 10 | 1 |",
        "| C1 | 10 | Four block counts, radix 65, padded to 27 bits | 29 | 2 |",
        "| C2 | 10 | Sixteen block counts, radix 17, padded to 79 bits | 81 | 3 |",
        "| C3 | 10 | Sixty-four block counts, radix 5, packed in 149 bits | 151 | 4 |",
        "| R | 11 | 256 row-major binary cells | 258 | 5 |",
        "",
        "**Exact entropy charge.** For any universe of N positions and sorted set "
        "of m distinct positions, E(N,m) = (C(N,m) − 1).bit_length(), exactly "
        "ceil(log₂ C(N,m)) using integer arithmetic (zero bits when m=0 or N). "
        "For sorted zero-based positions p₁ < … < pₘ, the colex rank "
        "sumᵢ C(pᵢ,i) in [0, C(N,m)) is written in exactly E(N,m) bits and "
        "unranked by the decoder. The hybrid's exception list therefore costs "
        "E(256,f) bits total, not 8f (for example, f=13 costs 72 rather than 104 "
        "list bits); f is encoded separately as Elias gamma(f+1), "
        "length 2 floor(log₂(f+1)) + 1. This count and the external frame identify "
        "the exception rank at the end of the record. Unused rank values are invalid.",
        "",
        "**Hybrid base.** The old grid transform gives 31 first-row/first-column "
        "boundary-difference bits and the 225 row-major interior mixed-XOR differences. "
        "The base grid is X XOR F. Its flat (D empty) form remains the 2-bit flat "
        "prefix plus 31 boundary bits = 33 bits, with no position payload and no need "
        "for a position codec selector. For a nonempty D, its exact price is",
        "",
        "`2 + 1 + (31 if boundary nonzero else 0) + 1 + min(3 + R(D), 8 + E(225, d))`,",
        "",
        "where d is the base's interior defect count and R(D) is the minimum Rice "
        "gap payload length over k=0,…,7. The first 2 bits select the nonflat prefix; "
        "the next bit indicates boundary presence. The following codec selector costs "
        "one bit. Rice carries its 3-bit k; enumerative coding carries the 8-bit "
        "integer d before the rank of the d positions. The cardinality is necessary "
        "to invert the rank (rank width alone cannot disambiguate d and 225−d). "
        "The encoder chooses the cheaper **complete decodable** position representation "
        "including its own parameter/count field, not a fictitious bare-entropy bill. "
        "The pure P candidate is not entropy-modified.",
        "",
        "**Count and raw framing.** Scale 0 needs 257 possible counts, which cannot "
        "fit into 8 payload bits under a two-bit tag. Restore its established one-bit "
        "count marker in an externally framed 10-bit record. This is disjoint from "
        "P/H (leading 0), and R cannot be length 10. The remaining three count records "
        "share the round-8 two-bit `10` marker and are distinguished by the exact "
        "frame length; their least-significant-first radix digits recover the block "
        "counts and hence the coarser sums. C1 needs 25 rank bits and C2 needs 66 "
        "rank bits; their charged payloads are padded to 27 and 79 bits to preserve "
        "the requested total costs. C3 needs exactly (5⁶⁴−1).bit_length() = 149 "
        "payload bits; plus two-bit tag this is **151 bits**. The raw charge also "
        "includes its two-bit marker.",
        "",
        "Lossless records are checked against the source cells and all aligned counts. "
        "Each count record is decoded and checked at its nominal levels, as well as "
        "every finer count that is forced by the stored counts. Unknown finer counts "
        "are not guessed. Saturated count blocks can sometimes establish more than "
        "the nominal levels; this gives no extra score, keeping the established "
        "retention metric. No incorrect known count is permitted.",
        "",
        "### How candidates and allocations are constructed",
        "",
        "The hybrid selector is a grid-only deterministic multi-start search, not "
        "given the stream label, clean source, injected noise addresses, or target "
        "score. It uses the round-8 parity, boundary, and local smoothing seeds, "
        "tests singleton moves and, on stalls, adjacent dominoes, three-cell "
        "lines and 2×2 squares. Complement flip masks are priced too. "
        "The 25% and 50% discounted exception-payload paths help cross local "
        "barriers. For nonflat grids it also prices shifted block-majority and "
        "connected-component seeds, descends from up to four additional seeds, "
        "tries up to three passes of rectangle and one-in/one-out exchange moves, "
        "and uses a width-six, depth-four singleton beam with true-cost descent "
        "from promising finalists. Final candidate comparisons use the actual "
        "serialized charge, never the temporary search discount. "
        "The chosen hybrid and its serialized bit string "
        "are verified independently of whether that candidate is allocated.",
        "",
        "One whole-budget multiple-choice DP considers all seven candidates for every "
        "pattern. It maximizes the total number of nominal retained scales; ties "
        "favor more full-retention noisy patterns, then fewer bits, then the fixed "
        "candidate order P, H, C0, C1, C2, C3, R. The secondary noisy criterion "
        "cannot displace a higher primary score. The certificate independently "
        "reverses the DP: it minimizes cost for each reachable (score, noisy-full count) "
        "outcome rather than maximizing score at each bit cost. Full-retention cost "
        "is also calculated directly as the sum of the cheapest five-scale records "
        "in each slot. All stated optima here are exact over the generated "
        "decodable record menu, not an unproven exhaustive minimization over 2^256 flip sets.",
        "",
        "### Fixed fixtures",
        "",
        f"- **S1 (sponge):** round-8 fixtures: standard stream seed `{seeds['standard']}`, "
        f"16 unchanged parity slots and 16 roughness-5, radius-0 walk blobs (walk "
        f"seed `{seeds['walk']}`, 256 clipped cardinal steps).",
        f"- **S2 (noisy parity):** unchanged noise permutations, seed `{seeds['noise']}`; "
        "16 noisy parity grids (13 distinct flipped cells each, 13/256 = 5.078125%) "
        "and 16 smooth clumped grids. Original slot order is preserved.",
        f"- **S3 (standard regression):** the unchanged round-2 standard stream, "
        f"seed `{seeds['standard']}`: 16 parity and 16 clumped grids.",
        "",
        "### Feasibility numbers before verdicts",
        "",
        "| Stream | Minimum bits for all 32 patterns at all five scales (160/160) | Best achievable score at 2,560 bits | Maximum noisy full at that optimum |",
        "|---|---:|---:|---:|",
    ]
    for name, row in streams.items():
        cert = row["certificate"]
        lines.append(
            f"| {name} | **{_number(row['all_exact_min_candidate_bits'])}** | "
            f"**{_rate(cert['optimum_score'], row['total_pattern_scales'])}** | "
            f"{str(cert['max_noisy_full_at_optimum']) + '/16' if name == 'S2' else '—'} |"
        )
    lines += [
        "",
        "These full-retention sums do not constrain the stream allocation to full "
        "records; the optimum column is computed over the restored count ladder as "
        "well. The two calculations answer different questions.",
        "",
        "### Independent minimum-cost certificates",
        "",
        "| Stream | Independent full-retention cost | Minimum bits for Stage-2 target | Minimum bits for score/noisy optimum | Minimum bits for any higher score |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in streams.items():
        cert = row["certificate"]
        lines.append(
            f"| {name} | {_number(cert['minimum_full_bits'])} | "
            f"{_number(cert['minimum_pass_bits'])} | "
            f"{_number(cert['minimum_bits_at_score_and_noisy_optimum'])} | "
            f"{_number(cert['minimum_next_score_bits'])} |"
        )
    lines += [
        "",
        "A target certificate above the budget proves that no allocation of the "
        "offered exact records can reach the target. The S1 numerical target is "
        "150 points and the S2 target is 12 five-scale noisy patterns at the "
        "score optimum. The first table's maximum-noisy-at-optimum value "
        "determines whether both conditions are simultaneously achievable. "
        "A dash in the last column means no mathematically higher score exists; "
        "otherwise the minimum cost for a higher score must exceed 2,560 bits. "
        "A menu-limited result by itself is not an all-flip-set lower bound.",
        "",
    ]
    if result.get("all_flip_set_cost_certificates"):
        lines.extend(_all_flip_set_section(result["all_flip_set_cost_certificates"]))
    lines += [
        "## Stage 2 — verdicts",
        "",
        "S3 requires the original 160/160 line. S1 must attain its Stage-1 "
        "score optimum and that optimum must be at least 150/160. S2 must attain "
        "its Stage-1 score optimum and retain all five scales of at least 12 of "
        "the 16 noisy patterns. Raw is a full-retention option too. If the Stage-1 "
        "menu optimum is below a line, report the optimum and the format/menu "
        "certificate rather than lowering the line or reclassifying partial records.",
        "",
        "| Stream | P / H / C0 / C1 / C2 / C3 / R selections | Bits used / budget | Score | Noisy full | Verdict |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name, row in streams.items():
        noisy = f"{row['noisy_full']}/16" if name == "S2" else "—"
        lines.append(
            f"| {name} | {_counts(row)} | {row['total_bits']:,}/{row['budget_bits']:,} | "
            f"{_rate(row['exact_pattern_scales'], row['total_pattern_scales'])} | "
            f"{noisy} | **{row['verdict']}** |"
        )
    lines += ["", "**Result interpretation.**"]
    for name, row in streams.items():
        cert = row["certificate"]
        extra = ""
        if name == "S2":
            extra = (
                f" Full noisy retention: {row['noisy_full']}/16 "
                f"(maximum {cert['max_noisy_full_at_optimum']}/16 at the score optimum)."
            )
        lines.append(
            f"- {name}: **{row['verdict']}**; score {_rate(row['exact_pattern_scales'])}, "
            f"certified optimum {_rate(cert['optimum_score'])}. Minimum numerical-target "
            f"certificate: {_number(cert['minimum_pass_bits'])} bits.{extra}"
        )
        if row["verdict"] == "FORMAT-BOUND":
            relaxed = result.get("all_flip_set_cost_certificates", {}).get(name)
            if relaxed is not None and relaxed["pass_line_impossible_under_format"]:
                lines.append(
                    f"  The all-F lower bound of "
                    f"{_number(relaxed['minimum_pass_bits_lower_bound'])} bits also rules out "
                    "the target under the wire format, independently of the F search."
                )
            else:
                lines.append(
                    "  FORMAT-BOUND here means the deterministic round-9 candidate menu "
                    "cannot meet the line; a global impossibility over unvisited flip "
                    "sets is not established."
                )
    lines += [
        "",
        "### Bits and score by allocated type",
        "",
        "| Stream | Record | Patterns | Charged bits | Retained-scale score |",
        "|---|---|---:|---:|---:|",
    ]
    for name, row in streams.items():
        for mode in MODES:
            totals = row["totals_by_type"][mode]
            lines.append(
                f"| {name} | {SHORT[mode]} ({mode}) | {totals['patterns']} | "
                f"{totals['bits']:,} | {totals['score']} |"
            )
    lines += [
        "",
        "### Itemized hybrid bit ledger",
        "",
        "All H candidates are priced before allocation, not just the selected "
        "ones. The candidate rows below aggregate all 32 generated hybrid records "
        "per stream; the allocated rows aggregate only selected H records. Header "
        "bits include outer tag, base prefix, boundary flag and position selector. "
        "F count is gamma(f+1); D metadata is the Rice parameter or the "
        "enumerative cardinality. The payload columns are the actual list bits "
        "and the totals contain no hypothetical savings.",
        "",
        "| Stream | Hybrid scope | Records | Flat / Rice / enumerative bases | Header | Boundary | F count | F rank | D metadata | D payload | Total |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in streams.items():
        for scope, records in (("candidates", row["allocation"]),
                               ("allocated", [r for r in row["allocation"] if r["option"] == "hybrid"])):
            ledgers = [r["hybrid_ledger"] for r in records]
            codecs = Counter(entry["defect_mode"] for entry in ledgers)

            def bits(*fields):
                return sum(sum(entry[field] for field in fields) for entry in ledgers)

            header = bits("mode_tag_bits", "base_prefix_bits", "boundary_flag_bits", "defect_selector_bits")
            boundary = bits("boundary_bits")
            f_count = bits("flip_count_bits")
            f_rank = bits("exception_payload_bits")
            d_meta = bits("defect_count_bits", "rice_parameter_bits")
            d_payload = bits("defect_payload_bits")
            total = bits("total_bits")
            if total != header + boundary + f_count + f_rank + d_meta + d_payload:
                raise AssertionError("hybrid ledger components do not sum to the encoded charge")
            lines.append(
                f"| {name} | {scope} | {len(ledgers)} | "
                f"{codecs['flat']} / {codecs['rice']} / {codecs['enumerative']} | "
                f"{header:,} | {boundary:,} | {f_count:,} | {f_rank:,} | "
                f"{d_meta:,} | {d_payload:,} | {total:,} |"
            )
    lines += [
        "",
        "| Stream | Unused budget | Lossless candidates exactly decoded | Count candidates verified |",
        "|---|---:|---:|---:|",
    ]
    for name, row in streams.items():
        exactness = row["exactness"]
        lines.append(
            f"| {name} | {row['unused_bits']} | {exactness['lossless_exact']}/{exactness['lossless_candidate_records']} | "
            f"{exactness['fallback_exact_retained_counts']}/{exactness['fallback_candidates']} |"
        )
    lines += [
        "",
        "The JSON provides the source-slot index, family, source and residual defect "
        "counts, exception positions, complete candidate bit strings and their exact "
        "lengths, selected type, and scored scales for every stream.",
        "",
        "### Per-pattern measurements",
    ]
    for name, row in streams.items():
        lines += [
            "", f"#### {name}", "",
            "| Slot | Family | D count | Residual D count | F count | P | H | C0 | C1 | C2 | C3 | R | Choice | Bits | Score |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
        ]
        for r in row["allocation"]:
            costs = " | ".join(_number(r["candidates"][mode]["bits"]) for mode in MODES)
            lines.append(
                f"| {r['index']} | {r['family']} | {r['D_ones']} | {r['hybrid_base_D_ones']} | "
                f"{r['hybrid_flip_count']} | {costs} | {SHORT[r['option']]} | {r['bits']} | {r['score']} |"
            )
    lines.extend(_crossover_section(result["crossover"]))
    lines.extend(_verification_section(result))
    lines += [
        "## Disclaimer",
        "",
        "- **Assumptions.** The slot index, external frame length and dyadic 16×16 "
        "grid dimensions are known, as in round 8; this is logical bit accounting, "
        "not physical switch count, memory-address overhead or deployed runtime. "
        "The full-retention P/H/R modes must reconstruct every cell. C0–C3 retain "
        "one through four nominal complete scales, respectively, and exact inferred "
        "counts only; unspecified fine cells are not required or claimed to be recovered. "
        "The fixture and crossover draws cover a finite sample; walk roughness changes "
        "area as well as geometry.",
        "- **Alternatives rejected and why.** Flat 8-bit exception addresses waste "
        "the sorted-set structure; free entropy prices without actual invertible "
        "ranks and cardinalities are not a wire format. A single 2-bit count marker "
        "at a total cost of 10 bits cannot identify 257 Scale-0 outcomes, so we "
        "retain the legacy one-bit tag in a 10-bit frame. Raw counts padded to "
        "independent fixed fields would overcharge the packed count ladder. We did "
        "not give the selector oracle clean targets or injected positions, reseed "
        "the fixtures, silently change nominal scoring or thresholds, or use a "
        "greedy per-slot allocator; none would establish the requested optimum "
        "at the fixed whole-stream budget.",
        "- **What could be wrong.** Exact DP optimality is over the offered menu of "
        "round-9 records. The hybrid search is not an exhaustive optimizer over all "
        "2^256 flip sets, so the menu minimum may exceed the global best bit cost "
        "of the abstract hybrid family. An all-flip-set relaxation, where supplied, "
        "is a lower bound rather than proof that each selected F is globally optimal. "
        "The crossover is empirical and can move with different geometry, seeds, "
        "grid side, selector or framing assumptions. Count records are not "
        "general-purpose lossless raw reconstructions.",
        "- **What evidence would change it.** Any wrong decoded cell or retained "
        "count, mismatched charge and serialized length, incomplete framing "
        "distinction, invalid computed rank, reproducibility discrepancy, better "
        "allocation on the same menu, or independently verified cheaper F would "
        "challenge the respective claim. A counterexample to an all-F lower bound "
        "would refute that certificate. A proven global hybrid optimizer could "
        "replace the menu-limited minimum; new predeclared streams and measured "
        "physical read/framing costs would test generalization. If unrelated full-suite "
        "collection is blocked, restoring the missing pinned-base fixtures is necessary "
        "to establish the full-project test status.",
        "",
    ]
    return "\n".join(lines)


def _all_flip_set_section(certificates):
    # A relaxation, unlike the outcome DP above, must be labeled as a bound.
    lines = [
        "### Supplemental all-flip-set bound",
        "",
        "The following optimistic bounds account for even the flip sets not visited "
        "by the actual selector. They are not wire prices of offered records. "
        "For each possible exception cardinality, cell/plaquette incidence bounds "
        "optimistically limit both the defects removed and the defects created. "
        "The lower and upper residual cardinalities bound the entropy rank width "
        "and the last-position bound gives a Rice payload lower bound. "
        "Complementing all cells preserves the mixed-XOR differences; boundary-zero "
        "cases account for the forced boundary flips. The stronger joint frontier "
        "uses an exact row-derivative min-plus DP: for each at-most exception count "
        "and cutoff row, minimize residual defect count with every later defect "
        "forced to zero. A 2^15-state Hamming-cube transform evaluates adjacent "
        "row transitions, and zero-boundary cases fix the first row and column "
        "under either exception polarity. This ties the lower residual count to "
        "the possible final defect row; incidence also bounds the upper count "
        "and the final position. The resulting Rice/enum lower bound may still "
        "allow unrealizable within-row defect geometry. It prices every count "
        "and selector field, then feeds lower bounds (not actual record costs) "
        "into the independent outcome DP. It establishes global impossibility if the "
        "relaxed minimum target cost already exceeds the fixed budget; otherwise "
        "it does not prove global attainability or optimality.",
        "",
        "| Stream | Full-retention cost lower bound | Numerical target cost lower bound | Score upper bound at budget | Noisy full upper bound at any score | Global target impossible? |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name, cert in certificates.items():
        lines.append(
            f"| {name} | {_number(cert['minimum_full_bits_lower_bound'])} | "
            f"{_number(cert['minimum_pass_bits_lower_bound'])} | "
            f"{_number(cert['maximum_score_upper_bound'])} | "
            f"{_number(cert['maximum_noisy_full_upper_bound_any_score']) if name == 'S2' else '—'} | "
            f"{cert['pass_line_impossible_under_format']} |"
        )
    return lines + [""]


def _crossover_section(cross):
    lines = [
        "", "## Re-measured record-type crossover", "",
        f"Use the same unfiltered round-7/8 pool: {cross['B1_count']} roughness "
        f"observations and {cross['B2_count']} parity-noise observations "
        f"({cross['observation_count']} total). Group by ORIGINAL plaquette count "
        "D(X), not its residual after removing exceptions. Every cost is a full "
        "framed record including all tags and required counts.",
        "",
        f"Verified {cross['lossless_candidate_records_verified']} lossless and "
        f"{cross['fallback_candidate_records_verified']} fallback record observations "
        "(some overlap the stream fixtures).",
        "",
        "The crossover table shows pairwise empirical cost comparisons, not "
        "fidelity equivalence: the fallback points always retain fewer nominal "
        "scales than a lossless record. A cheaper record need not be the better "
        "whole-budget allocation. Mixed outcomes/ties and nonmonotone mean reversals "
        "are preserved, rather than fitting a universal D-only threshold.",
        "",
        "| Pair (left / right) | First D right strictly cheaper | Last D left strictly cheaper | D with both strict outcomes | D with ties | First D after which right always cheaper | First D right mean cheaper | Later mean reversals | Overall left / tie / right |",
        "|---|---:|---:|---|---|---:|---:|---|---:|",
    ]
    for pair, values in cross["pairwise_crossovers"].items():
        left, right = pair.split("_vs_")
        lines.append(
            f"| {SHORT[left]} / {SHORT[right]} | "
            f"{_number(values['first_D_right_strictly_cheaper'])} | "
            f"{_number(values['last_D_left_strictly_cheaper'])} | "
            f"{values['D_values_with_both_strict_outcomes']} | "
            f"{values['D_values_with_ties']} | "
            f"{_number(values['first_observed_D_always_right_strictly_cheaper_at_or_above'])} | "
            f"{_number(values['first_D_right_mean_strictly_cheaper'])} | "
            f"{values['later_D_with_left_mean_at_or_below_right']} | "
            f"{values['left_cheaper']} / {values['tie']} / {values['right_cheaper']} |"
        )
    lines += [
        "",
        "The following observed D groups have min / mean / max charged cost; "
        "a single number means all observations have the same cost.",
        "",
        "| Original D count | N | P | H | C0 | C1 | C2 | C3 | R |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in cross["observations_by_D"]:
        costs = " | ".join(_triple(row, mode) for mode in MODES)
        lines.append(f"| {row['D_ones']} | {row['patterns']} | {costs} |")
    return lines + [""]


def _verification_section(result):
    lines = [
        "## Verification",
        "",
        "From the repository root:",
        "",
        "```sh",
        "python -m training.fractal.round9 --record-tests",
        "```",
        "",
    ]
    if "reproducibility" in result:
        reproduction = result["reproducibility"]
        lines += [
            f"Python {result.get('python', '—')}; {result.get('platform', '—')}.",
            "",
            f"Two fresh Python processes: {_number(result.get('runtime_seconds'))} s and "
            f"{_number(reproduction['second_runtime_seconds'])} s. "
            f"Deep equality of every non-runtime measurement field: "
            f"**{reproduction['non_runtime_equal']}**.",
            "",
            f"- First SHA-256: `{reproduction['first_non_runtime_sha256']}`.",
            f"- Second SHA-256: `{reproduction['second_non_runtime_sha256']}`.",
            "",
            "The JSON retains both complete measurement results; runtime and "
            "external test execution metadata are not included in this comparison.",
            "",
        ]
    else:
        lines += ["No second-process execution recorded.", ""]
    if not result.get("verification"):
        lines += ["No test execution recorded in this invocation; use `--record-tests`.", ""]
    for test in result.get("verification", ()):
        command = list(test["command"])
        root = Path(__file__).resolve().parents[2]
        if Path(command[0]).is_absolute() and Path(command[0]).is_relative_to(root):
            command[0] = str(Path(command[0]).relative_to(root))
        lines += [
            f"### {test['scope']}", "", "```sh", join(command), "```", "",
            f"Exit code: {test['exit_code']}.", "",
        ]
        for key in ("stdout", "stderr"):
            if test[key].strip():
                lines += [f"{key}:", "", "```text", test[key].rstrip(), "```", ""]
    for test in result.get("verification", ()):
        if test["scope"] != "full_suite" or test["exit_code"] == 0:
            continue
        output = test["stdout"] + test["stderr"]
        if ("FileNotFoundError" in output and "Interrupted:" in output):
            lines += [
                "Full-suite collection was blocked by missing files. See the exact "
                "file paths and collection errors in the process output above; no "
                "full-project pass is claimed. Unrelated pinned-base fixtures were "
                "left untouched.",
                "",
            ]
        else:
            lines += [
                "The full suite did not pass; see the actual output above. No "
                "full-project pass is claimed. Unrelated pinned-base fixtures "
                "were left untouched.",
                "",
            ]
    return lines
