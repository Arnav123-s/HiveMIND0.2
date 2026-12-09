"""Render the exact-switch edge measurements; all numbers come from the JSON."""
from __future__ import annotations


def _frac(n, d):
    return f"{n:,}/{d:,}"


def _number(value):
    return f"{value:,.6f}".rstrip("0").rstrip(".")


def _rate(rate):
    return _number(100 * rate) + "%"


def _part_a(a):
    base = a["baseline_16"]
    lines = [
        "## Part A — Does the margin survive scale?", "",
        f"Standard seed: `{a['stream_seed']}`. {a['generator']['arrival_order']}",
        "", f"- **Parity:** {a['generator']['parity']}",
        f"- **Clumped:** {a['generator']['clumped']}",
        f"- **Budget:** {a['generator']['budget']}", "",
        "The 16×16 control exactly reproduces every inherited round-6 standard measurement, "
        "including the stream, each candidate, allocation, and charges. No generator draws "
        "or representation parameters are tuned to fit the larger budgets.", "",
        "| Size | Number of scales | Exact pattern-scales / possible | Used / budget (bits) | Unused bits | Budget used | Mean clumped &#124;D&#124; | Plaquette candidates exactly decoded |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| 16×16 (control) | 5 | {_frac(base['round6_exact_pattern_scales'], base['round6_total_pattern_scales'])} | "
        f"{_frac(base['round6_total_bits'], base['budget_bits'])} | {base['unused_bits']:,} | "
        f"{_rate(base['fraction_used'])} | {_number(base['round6_mean_D_clumped'])} | "
        f"{_frac(base['round6_round_trip_exact'], base['round6_round_trip_candidates'])} |",
    ]
    for size, data in a["sizes"].items():
        lines.append(
            f"| {size}×{size} | {data['scale_count']} | "
            f"{_frac(data['exact_pattern_scales'], data['total_pattern_scales'])} | "
            f"{_frac(data['total_bits'], data['budget_bits'])} | {data['unused_bits']:,} | "
            f"{_rate(data['fraction_used'])} | {_number(data['mean_D_clumped'])} | "
            f"{_frac(data['round_trip_exact'], data['round_trip_candidates'])} |"
        )
    lines += [""]
    if all(d["all_plaquette_fit"] for d in a["sizes"].values()):
        lines += ["**Finding:** on the unchanged rectangle-union stream, the full-resolution "
                  "plaquette allocation fits at both larger sizes; the fraction of the area-scaled "
                  "budget spent falls. The margin grows rather than disappears. There is no "
                  "preassigned score line. Fixed rectangle count means the number of corners does "
                  "not grow in proportion to area; this is not yet a claim about scale-dependent "
                  "texture or natural images.", ""]
    else:
        lines += ["**Finding:** at least one larger all-plaquette allocation exceeds its budget; "
                  "the whole-budget allocations above show the resulting storage margin or deficit. "
                  "There is no preassigned score line.", ""]
    for size, data in a["sizes"].items():
        sides = ", ".join(map(str, data["scale_sides_coarse_to_fine"]))
        lines += [
            f"### {size}×{size} per-pattern options", "",
            f"Aligned block sides (coarse to fine): {sides} pixels; "
            f"**{len(data['scale_sides_coarse_to_fine'])} scales**. "
            f"All plaquette records together cost {data['plaquette_only_bits']:,} bits.",
            "", "Candidates: P = full plaquette; F0/F1/F2 = complete-level fallback (respectively "
            "1/2/3 nominal exact scales). Chosen bits include tags. "
            "The JSON additionally records boundary flag, Rice parameter, exact scale "
            "indices for every option, and any saturated-count extra complete scales.", "",
            "| Index | Family | &#124;D&#124; | P bits | F0 bits | F1 bits | F2 bits | DP choice | Chosen bits | Exact scales |",
            "|---:|---|---:|---:|---:|---:|---:|---|---:|---:|",
        ]
        for row in data["allocation"]:
            fallback = [p["bits"] for p in row["fallback_candidates"]]
            lines.append(
                f"| {row['index']} | {row['family']} | {row['D_ones']} | {row['plaquette_bits']} | "
                f"{fallback[0]} | {fallback[1]} | {fallback[2]} | {row['option']} | "
                f"{row['bits']} | {len(row['exact_scales'])} |"
            )
        lines.append("")
    return lines


def _part_b(b):
    b1, b2, b3 = b["b1"], b["b2"], b["b3"]
    lines = [
        "## Part B — Adversarial geometry and noise", "",
        "### B1: rough random-walk blobs (16×16)", "",
        f"Walk seed: `{b1['seed']}`; standard stream seed: `{b1['standard_stream_seed']}`. "
        f"{b1['generator']}", "",
        "The budget is 2,560 bits for all 32 slots, and the same whole-budget DP considers "
        "all four round-6 options per pattern at every roughness. Mean |D| and occupancy are over "
        "the 16 walk-blob patterns only; exact scales are over both families (160 possible).", "",
        "| Roughness | Brush radius | Mean occupied area | Mean enclosed holes | Mean blob &#124;D&#124; | Exact scales / total | Bits used / budget | All-plaquette bits | Fallback selections | Plaquette exact / candidates |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for level in b1["roughness_levels"]:
        total_plaquette = sum(p["plaquette_bits"] for p in level["allocation"])
        fallback_count = sum(p["option"].startswith("fallback") for p in level["allocation"])
        lines.append(
            f"| {level['roughness']} | {level['brush_radius']} | {_rate(level['mean_occupancy'])} | "
            f"{_number(level['mean_holes'])} | {_number(level['mean_D_clumped'])} | "
            f"{_frac(level['exact_pattern_scales'], level['total_pattern_scales'])} | "
            f"{_frac(level['total_bits'], level['budget_bits'])} | {total_plaquette:,} | {fallback_count} | "
            f"{_frac(level['round_trip_exact'], level['round_trip_candidates'])} |"
        )
    lines += ["", "The brush shrinkage uses identical paths at each level, rather than "
              "independently choosing favorable blobs. Occupancy and hole counts are reported because "
              "roughness is not isolated from filled area. A score reduction denotes exact but "
              "coarser retained counts, not an incorrectly reconstructed plaquette.", "",
              "### B2: uniform random flips on parity grids (16×16)", "",
              f"Flip seed: `{b2['seed']}`. {b2['flip_policy']}", "",
              f"Scale-2 fallback cost is **{b2['fallback_scale_2_bits']} bits**, including its tag "
              "(16 aligned 4×4 counts at five bits each, plus one tag); it is a three-scale point. "
              "The actual serialized plaquette costs include their flag, optional boundary, Rice "
              "parameter and gaps; no entropy estimate or rounding of code length is used.", "",
              "| Nominal rate | Flips / 256 cells | Actual rate | Mean &#124;D&#124; | Mean P bits | P min–max | P cheaper / tie / F2 cheaper | Exact plaquette decodes |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    noise_levels = sorted(b2["levels"] + b2["auxiliary_levels"], key=lambda x: x["flips_per_pattern"])
    for level in noise_levels:
        nominal = level["nominal_flip_rate"]
        lines.append(
            f"| {_rate(nominal) if nominal is not None else 'Auxiliary'} | {level['flips_per_pattern']} | "
            f"{_rate(level['measured_flip_rate'])} | {_number(level['mean_D'])} | "
            f"{_number(level['mean_plaquette_bits'])} | {level['min_plaquette_bits']}–{level['max_plaquette_bits']} | "
            f"{level['plaquette_cheaper_count']} / {level['tie_count']} / {level['fallback_cheaper_count']} | "
            f"{_frac(level['round_trip_exact'], level['round_trip_candidates'])} |"
        )
    first = b2["first_measured_mean_crossover"]
    individual = b2["first_measured_individual_crossover"]
    all_patterns = b2["first_measured_all_patterns_crossover"]
    if first is not None:
        lines += ["", f"**Measured crossover (mean true bit cost):** first at "
                  f"{first['flips_per_pattern']}/256 flips = **{_rate(first['measured_flip_rate'])}** "
                  f"({('nominal ' + _rate(first['nominal_flip_rate'])) if first['nominal_flip_rate'] is not None else 'auxiliary level'}); "
                  f"mean |D| = {_number(first['mean_D'])}, mean record {_number(first['mean_plaquette_bits'])} bits "
                  f"> {b2['fallback_scale_2_bits']} bits. "
                  "A strictly cheaper fallback means P costs more than F2 (ties do not qualify)."]
    else:
        lines += ["", "**Measured mean crossover:** none at the sampled noise rates."]
    if individual is not None:
        lines.append(
            f"First cheaper individual F2 at {individual['flips_per_pattern']}/256 = "
            f"{_rate(individual['measured_flip_rate'])} ({individual['fallback_cheaper_count']} patterns)."
        )
    if all_patterns is not None:
        lines.append(
            f"First level with F2 cheaper for every pattern: {all_patterns['flips_per_pattern']}/256 "
            f"= {_rate(all_patterns['measured_flip_rate'])}."
        )
    lines += ["", "#### True per-pattern bit costs and defects", "",
              "Cells contain **|D| / plaquette record bits**; every F2 candidate costs 81 bits. "
              "Arrival indices are those of the original stream. JSON includes also the actual "
              "flipped cell positions, boundary presence and each comparison.", ""]
    lines.append("| Parity slot | " + " | ".join(
        f"{level['flips_per_pattern']} flips" for level in noise_levels
    ) + " |")
    lines.append("|---:|" + "---:|" * len(noise_levels))
    for rows in zip(*(level["patterns"] for level in noise_levels)):
        if any(row["index"] != rows[0]["index"] for row in rows):
            raise AssertionError("noise levels are not paired by original slot")
        lines.append(f"| {rows[0]['index']} | " + " | ".join(
            f"{row['D_ones']} / {row['plaquette_bits']}" for row in rows
        ) + " |")
    lines += ["", "### B3: empirical defect-cost crossover", "",
              f"Pool {b3['combined_observations']} actual plaquette candidates: "
              f"{b3['jagged_observations']} walk-blob candidates and "
              f"{b3['noise_observations_including_control']} noise candidates (including one "
              "unperturbed parity control level). Do not duplicate B1's repeated parity controls "
              "or filter observations by which record the DP selected.", "",
              f"Scale-2 first becomes cheaper for some observed record at **|D| = "
              f"{b3['fallback_cheaper_D_min']}**; the last observed |D| with a strictly cheaper "
              f"plaquette is **{b3['cheaper_D_max']}**. Both outcomes occur at |D| = "
              f"{', '.join(map(str, b3['overlap_D_values']))}. "
              f"All observed |D| ≥ **{b3['first_observed_D_always_strictly_more_expensive_at_or_above']}** "
              "have P strictly more expensive than F2.", ""]
    cross = b3["mean_cost_crossover"]
    if cross:
        later = cross["subsequent_D_with_mean_at_or_below_81"]
        lines += [
            f"The grouped empirical mean first exceeds 81 bits at |D| = "
            f"**{cross['first_D_with_mean_above_81']}** "
            f"({_number(cross['mean_plaquette_bits'])} bits). "
            + (f"Later mean reversals: {later}." if later else "No later observed mean reversals."), ""
        ]
    lines += ["**Interpretation:** " + b3["interpretation"], "",
              "At 16×16 the three nominal fallback costs are "
              + ", ".join(f"{k.replace('_', ' ')} = {v} bits" for k, v in b3["fallback_points"].items())
              + ".", ""]
    full = b3["fully_recoverable_fallback_observations"]
    if full:
        lines += [f"The measurements include {len(full)} verified saturated-count exceptions "
                  "where a fallback can recover the raw grid too. Their actual costs are listed below; "
                  "they are not an increasing-|D| crossover or extra scored levels.", "",
                  "| Source | Level | Slot | &#124;D&#124; | Plaquette bits | Full-recoverable fallback | Bits |",
                  "|---|---|---:|---:|---:|---|---:|"]
        for x in full:
            level = f"roughness {x['roughness']}" if x["source"] == "b1" else f"{x['flips_per_pattern']} flips"
            option = x.get("cheapest_full_fallback_option", x.get("verified_full_fallback_option"))
            bits = x.get("cheapest_full_fallback_bits", x.get("verified_full_fallback_bits"))
            lines.append(f"| {x['source']} | {level} | {x['index']} | {x['D_ones']} | "
                         f"{x['plaquette_bits']} | {option} | {bits} |")
        lines += [""]
    else:
        lines += ["No offered fallback recovered all raw cells in this sample.", ""]
    lines += ["### Cost curve by observed defect count", "",
              "| &#124;D&#124; | Observations | Min P bits | Mean P bits | Max P bits | P cheaper / tie / F2 cheaper |",
              "|---:|---:|---:|---:|---:|---:|"]
    for x in b3["observations_by_D"]:
        lines.append(f"| {x['D_ones']} | {x['patterns']} | {x['min_plaquette_bits']} | "
                     f"{_number(x['mean_plaquette_bits'])} | {x['max_plaquette_bits']} | "
                     f"{x['plaquette_cheaper_count']} / {x['tie_count']} / {x['fallback_cheaper_count']} |")
    lines += ["", "**Part B measurement complete:** all six roughnesses, all three requested "
              "noise rates plus the discrete controls, and the numerical crossover bracket are "
              "measured. No inexact reconstruction is counted as a result.", ""]
    return lines


def _part_c(c):
    lines = [
        "## Part C — 32×32 parity seam", "",
        f"Seed `{c['seed']}`; {c['patterns']} paired patterns. {c['generator']}", "",
        "A plaquette coordinate (i,j) uses its lower-right grid cell, with zero-based "
        "grid indices. The seam band therefore has i=16 (between grid rows 15 and 16). "
        "Within each half the row generator cancels, so every off-seam D is zero. At the seam, "
        "D(16,j) = (c_top[j] XOR c_top[j−1]) XOR (c_bottom[j] XOR c_bottom[j−1]); "
        "a change solely in row generators or a global complement of the column vector is invisible. "
        "This identity is independently checked per pattern. With independent uniform column "
        "generators the expected seam count is 31/2 = 15.5.", "",
        f"**Measured:** {c['D_on_seam']} of {c['D_total']} defects on row {c['seam_row']} "
        f"({_rate(c['seam_fraction']) if c['seam_fraction'] is not None else 'undefined fraction'}); "
        f"{c['D_off_seam']} off seam. Mean |D| = {_number(c['mean_D'])}. "
        f"All {_frac(c['round_trip_exact'], c['round_trip_candidates'])} seam grids and "
        f"{_frac(c['single_rule_round_trip_exact'], c['single_rule_round_trip_candidates'])} "
        "paired single-rule grids reconstructed exactly at raw resolution and every aligned scale.", "",
        f"Mean stored cost: **{_number(c['mean_plaquette_bits'])} bits** (seam) versus "
        f"**{_number(c['mean_single_rule_bits'])} bits** (matched single rule); "
        f"totals {c['total_plaquette_bits']:,} vs {c['total_single_rule_bits']:,} bits. "
        "All costs are literal encoded record lengths under the unchanged round-6 format.", "",
        "### Distribution by plaquette row", "",
        "| Lower-right cell row i | Total &#124;D&#124; (all patterns) | Mean per pattern |",
        "|---:|---:|---:|",
    ]
    for i, total, mean in zip(c["D_row_indices"], c["D_row_totals"], c["D_row_means"]):
        lines.append(f"| {i} | {total} | {_number(mean)} |")
    lines += ["", "### Matched costs", "",
              "| Pair | Seam &#124;D&#124; | Seam bits | Single-rule &#124;D&#124; | Single-rule bits |",
              "|---:|---:|---:|---:|---:|"]
    for row in c["allocation"]:
        lines.append(f"| {row['index']} | {row['D_ones']} | {row['plaquette_bits']} | "
                     f"{row['single_rule_D_ones']} | {row['single_rule_bits']} |")
    lines += ["", "The JSON retains every per-pattern distribution across all 31 D rows. "
              "No zero-defect seam is rejected by the generator.", ""]
    return lines


def _verification(result):
    repeat = result["reproducibility"]
    lines = ["## Verification", "",
             "Regenerate from the repository root with pytest installed in the active Python environment:", "", "```sh",
             "python -m training.fractal.round7 --record-tests", "```", "",
             f"Python {result['python']}; {result['platform']}.", "",
             f"Two fresh interpreter runs: {result['runtime_seconds']:.3f}s and "
             f"{repeat['second_runtime_seconds']:.3f}s. Deep equality of **every non-runtime "
             f"measurement field: {repeat['non_runtime_equal']}**.", "",
             f"First canonical SHA-256: `{repeat['first_non_runtime_sha256']}`.", "",
             f"Second canonical SHA-256: `{repeat['second_non_runtime_sha256']}`.", "",
             "The JSON stores both whole measurement outputs; timing and test output metadata "
             "are excluded from the comparison. The build raises before reporting a nonexact "
             "candidate or a deterministic mismatch.", ""]
    if not result["verification"]:
        lines += ["No test commands recorded in this invocation; use `--record-tests`.", ""]
    for test in result["verification"]:
        lines += [f"### {test['scope']}", "", "```sh",
                  " ".join(test["command"]), "```", "",
                  f"Exit code: {test['exit_code']}.", "", "```text"]
        output = test["stdout"].strip().splitlines()
        lines += output if test["exit_code"] == 0 else output[-12:]
        if test["stderr"].strip():
            lines += test["stderr"].strip().splitlines()
        lines += ["```", ""]
    if any(t["scope"] == "full_suite" and t["exit_code"] != 0 for t in result["verification"]):
        lines += ["At the exact base (before adding round-7 tests), full-suite collection "
                  "already fails in `test_gate_split.py`, `test_hours.py`, `test_slice_deadline.py` "
                  "and `test_talk_saved.py`: the pinned base lacks `.github/workflows/grow.yml` "
                  "and `training/reports/retained-skills/work-order-cases.json`. This is the same "
                  "known blocker recorded in round 6. The JSON includes unedited stdout/stderr "
                  "and exit status. No full-project pass is claimed and no unrelated fixtures were changed.", ""]
    return lines


def render_report(result: dict) -> str:
    lines = [
        "# Fractal Round 7 — scale, noise, roughness and seams", "",
        f"Base: `{result['round6_base']}` (`{result['base_branch']}`); branch: "
        f"`{result['branch']}`. Standalone measurement; no generation-path change.", "",
        "## Fixed representation and scoring", "",
        "At side N the transform stores the 2N−1 boundary bits (X₀₀, then first-row and first-column "
        "XOR differences) and row-major interior ones of the mixed XOR difference D. Reconstruction "
        "integrates the boundary and uses X(i,j) = X(i−1,j) XOR X(i,j−1) XOR X(i−1,j−1) XOR D(i,j).", "",
        "- D empty: prefix `10` and all 2N−1 boundary bits (2N+1 bits total).",
        "- D nonempty: prefix `11`, one nonzero-boundary flag, optional full boundary, "
        "3-bit Rice parameter k (0…7, minimize true gap length and choose smaller k on ties), "
        "and Rice words for the gaps before each D one. A word costs floor(gap/2ᵏ)+1+k bits. "
        "The gap starts from previous position −1; no trailing zeros or end marker.",
        "- Fallback: prefix `0` plus one flat packed count array, at coarse-first scales 0, 1 or 2. "
        "Its charged width is 1 + (2ˢ)² × bit_length((N/2ˢ)²). Scales are numbered 0 (whole grid) "
        "to log₂(N) (raw cells). A scored scale requires every aligned count to be exactly recoverable.",
        "- The indexed slot supplies the exact logical record length and N externally, just as in round 6. "
        "For the fallback, length identifies its level; count fields sum to all coarser levels. "
        "Finer unknowns are never guessed: forced exact counts from saturated blocks are checked but, "
        "as in round 6, extra complete scales beyond the nominated fallback point are not scored.",
        "- The actual round-6 whole-budget multiple-choice DP chooses one record per pattern, "
        "maximizing total nominal exact scales; ties minimize used bits, then lexicographic option "
        "indices (plaquette, F0, F1, F2). No class quotas or greedy choices.", "",
        "**Exactness is a build invariant**, not a metric to trade for compression: every plaquette "
        "candidate (selected or not) is decoded from its genuine bit string, compared cell by cell, "
        "and independently checked at every aligned scale. Every identifiable fallback count is also "
        "checked against the source, and ambiguous finer counts remain absent rather than inexact. "
        "A mismatch aborts the build.", "",
    ]
    lines += _part_a(result["part_a"])
    lines += _part_b(result["part_b"])
    lines += _part_c(result["part_c"])
    lines += _verification(result)
    lines += [
        "## Disclaimer", "",
        "- **Assumptions.** This is logical payload bit accounting, not physical switches, Python "
        "heap, bus traffic, online admission, read cost, or encoder/decoder compute. Indexed records have "
        "externally known lengths and grid dimensions. Scale counts follow round-6 nominal fallback "
        "scoring; full raw recovery is required for plaquette records but not for a deliberately coarser "
        "fallback. The seeded generators and integer rounding policies define finite samples; "
        "the roughness brush changes occupancy as well as edge geometry.", "",
        "- **Alternatives rejected and why.** No resized 16×16 pixels, extra Rice-parameter bits, "
        "unaccounted headers, additional full/raw fallback points, greedy budget allocator, "
        "or partial-scale credit: each would change the comparison to round 6. We did not interpolate "
        "a continuous noise crossover from three nominal rates, treat D-count alone as the bit cost, "
        "or call an 81-bit scale-2 aggregate record lossless raw storage. We did not condition the "
        "seam fixture on detecting a defect; row-only rule changes can be invisible.", "",
        "- **What could be wrong.** Fixed rectangle count and independent random parity generators do "
        "not represent all larger or naturally textured grids. The radius/occupancy coupling confounds "
        "roughness with coverage; the noise sample is finite, and Rice lengths depend on positions "
        "and boundary presence, not only |D|. The seam's localization is for the stated horizontal "
        "piecewise-parity model, not arbitrary edges. External record framing is not free on every "
        "physical implementation. This offline optimum does not establish runtime or generalization.",
        "", "- **What evidence would change it.** Any nonexact reconstructed cell or retained "
        "count, an independent reproduction with different non-runtime results, a lower-cost feasible "
        "allocation under the same options, or evidence of a changed round-6 ledger would invalidate "
        "the build or its comparison. Predeclared additional seeds, occupancy-matched random walks, "
        "denser larger-scale patterns, correlated noise, other seam orientations, and charged framing "
        "or hardware read/compute cost would test the edges beyond these fixtures. Restoring the "
        "missing pinned-base test fixtures would permit full-project verification.", "",
    ]
    return "\n".join(lines)
