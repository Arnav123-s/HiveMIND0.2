"""Render the measured round-4 data without hard-coding any outcomes."""
from __future__ import annotations


def number(value, digits=3):
    if value is None:
        return "—"
    if value == int(value):
        return str(int(value))
    return f"{value:.{digits}f}"


def crossing(value):
    return f">{value['cap']} (not reached)" if value["k_star"] is None else str(value["k_star"])


def render_report(result: dict) -> str:
    setup = result["setup"]
    passes = result["pass_lines"]
    rec = result["recursion"]
    repeat = result["reproducibility"]

    def verdict(key):
        return "PASS" if passes[key] else "MISS"

    lines = [
        "# Fractal round 4 — exact price of deviations", "",
        f"Base: `{result['round3_base']}` (`codex/fractal-round3`); branch `{result['branch']}`. "
        "Isolated measurement; no changes to the generation/training path.", "",
        f"**(a) {verdict('rule_only')} — rule-only cost. (b) {verdict('addressed_cost')} — "
        f"exact addressed cost. (c) {verdict('reconstruction_exact')} — exact reconstruction.**", "",
        "Reproduce from the repository root (two fresh measurement runs are automatic):", "",
        "```sh", "python -m training.fractal.round4 --record-tests", "```", "",
        "Machine-readable per-trial results, crossover probes, both measurement runs and test logs: "
        "[fractal_round4.json](fractal_round4.json).", "",
        f"Environment: Python {result['python']}; {result['platform']}.", "",
        "## Setup and accounting", "",
        f"For each L, draw {setup['trial_count_per_point']} independent seeded trajectories "
        "(one base grid and one uniformly shuffled permutation of all N cells per seed). "
        "The existing gauge-fixed generator sampler `round2_sieve.parity_grid` fixes r₀=0 and draws the "
        "remaining 2L−1 bits uniformly. The existing exact adjacent-square parity sieve "
        "`round2_pyramid.parity_generators` recovers those generators for serialization. "
        "Each k uses the first k cells of that permutation: distinct, uniformly distributed k-subsets. "
        "Sharing a trajectory across k keeps base rules and exception positions paired for the cost curve; "
        "the 20 seeds at a given (L,k) are independent draws.", "",
        f"Seed formula: `{setup['seed_base']} + L*10000 + trial_index` with trial index 0…19. "
        "Primary k values are 0, 1, 2, 4, 8, 16, 32, 64, 128, dropping values above N/4. "
        "Only the crossover search uses additional integer k (still at or below N/4).", "",
        "- **Rule:** an actual bitstring containing the standing one-bit parity-mode tag, L−1 row-generator "
        "bits and L column-generator bits, using the same 31-generator witness convention as the existing "
        "flat learner. This measures the requested generator-only representation, not the round-2 "
        "count pyramid's extra aggregate count fields.",
        "- **Addressed:** zero-based row-major index in ceil(log₂ N) bits followed by one replacement value "
        "bit. Indices are unique. A stored replacement bit is charged even though these experimental "
        "deviations are flips.",
        "- **Streamed:** sort indices into row-major order; previous index initially −1. For a positive gap "
        "g, Elias gamma code is floor(log₂ g) zeroes followed by g in binary. Append one replacement value "
        "bit after each codeword. A gap+value therefore occupies 2⌊log₂ g⌋+2 bits; the payload length is "
        "measured from the encoded bitstring, not estimated by this formula. The decoder parses codewords "
        "through the exact payload boundary; no count or sentinel is charged.",
        "- **Raw:** N literal grid bits plus the same one-bit mode tag. As in round 3, compare logical "
        "payload bits, with grid size, storage slot length and the experiment arm known externally. "
        "No Python heap, byte padding or implicit copy of the original grid is charged or used by the decoder.",
        "", "## Fixed pass lines", "",
        "| L | N | Rule only (each trial, both encodings) | Addressed bits/exception (every trial) | Raw bits |",
        "|---:|---:|---:|---:|---:|",
    ]
    for size in result["sizes"]:
        zero = size["curve"][0]
        lines.append(
            f"| {size['L']} | {size['N']} | {number(zero['mean_addressed_total_bits'])} | "
            f"{size['addressed_predicted_bits_per_exception']} | {size['raw_bits']} |"
        )
    lines += [
        "", f"- (a) **{verdict('rule_only')}** — check for exactly 32 / 64 / 128 bits at k=0 in every trial "
        "of both arms, with empty exception bitstrings.",
        f"- (b) **{verdict('addressed_cost')}** — check the actual addressed payload against exactly "
        "k×9 / k×11 / k×13 bits respectively, and the charged total against rule + that payload, checked "
        "per trial (including crossover probes).",
        f"- (c) **{verdict('reconstruction_exact')}** — compare the reconstruction of all N cells from the "
        f"stored rule and exception payloads: **{result['exact_trials']:,}/{result['total_trials']:,}** "
        f"paired trials, **{result['exact_reconstructions']:,}/{result['total_reconstructions']:,}** "
        "individual decodes. Each is compared bit-for-bit with an independently flipped source grid.",
        "", f"Requested curve: {result['main_trial_count']} paired trials. Supplementary crossover search: "
        f"{result['crossover_probe_trial_count']} paired trials. The separate one-shot recursion probe is below.",
        "", "## Measured price curve", "",
        "Streamed bits per exception = sum of actual encoded exception lengths divided by (trials × k). "
        "No per-exception ratio is defined at k=0. Rule cost is included only in the total columns. "
        "The JSON retains integer numerators, individual lengths and reconstruction results; displayed means are rounded.", "",
    ]
    for size in result["sizes"]:
        lines += [
            f"### L={size['L']} (N={size['N']:,})", "",
            f"Rule: {size['rule_bits']} bits; raw: {size['raw_bits']:,} bits.", "",
            "| k | Trials | Addressed bits/exc. | Addressed total | Streamed bits/exc. (mean) | "
            "Streamed total (mean) | Streamed total (min–max) | Exact pairs |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in size["curve"]:
            lines.append(
                f"| {row['k']} | {row['trial_count']} | {number(row['addressed_bits_per_exception'])} | "
                f"{number(row['mean_addressed_total_bits'])} | {number(row['streamed_bits_per_exception'])} | "
                f"{number(row['mean_streamed_total_bits'])} | "
                f"{row['min_streamed_total_bits']}–{row['max_streamed_total_bits']} | "
                f"{row['exact_trials']}/{row['trial_count']} |"
            )
        lines.append("")
    lines += [
        "## Crossover: smallest k where rule + exceptions ≥ raw", "",
        "Addressed cost is deterministic and the exact threshold is "
        "ceil((N+1−2L)/(ceil(log₂ N)+1)). For streamed lengths, the primary threshold is the **smallest "
        "integer k at which the mean total across the 20 seeded trajectories reaches N+1**. "
        "Since positions affect the stream cost, also report the earliest and latest individual seeded "
        "crossings. Both encodings use the same sampled subsets. No interpolation between primary k "
        "points and no extrapolation above N/4: additional integer k are probed with actual encodings "
        "and verified reconstructions.", "",
        "Binary search is exact on these trajectories because adding a new index either appends "
        "a positive codeword or splits an existing gap g=a+b. The new gamma+value cost cannot decrease: "
        "⌊log₂(a+b)⌋ ≤ max(⌊log₂ a⌋,⌊log₂ b⌋)+1 ≤ ⌊log₂ a⌋+⌊log₂ b⌋+1. "
        "Therefore each trajectory, its mean, maximum and minimum are nondecreasing. "
        "The measured k−1 and k values bracket the raw line; a threshold not reached within N/4 is "
        "reported as such, not silently substituted with the largest primary k.", "",
        "| L | Raw | Addressed k* | Addressed total at k*−1 → k* | Streamed mean k* | "
        "Streamed mean total at k*−1 → k* | Earliest–latest seeded stream k* |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for size in result["sizes"]:
        a = size["crossovers"]["addressed"]
        s = size["crossovers"]["streamed"]
        def bracket(c):
            if c["k_star"] is None:
                return f"{number(c['at_cap_total_bits'])} at cap"
            return f"{number(c['preceding_total_bits'])} → {number(c['at_total_bits'])}"
        lines.append(
            f"| {size['L']} | {size['raw_bits']} | {crossing(a)} | {bracket(a)} | "
            f"{crossing(s)} | {bracket(s)} | "
            f"{crossing(s['earliest_trial_crossing'])}–{crossing(s['latest_trial_crossing'])} |"
        )
    lines += [
        "", "The variable-length stream can delay the raw-storage crossover by charging less for shorter gaps. "
        "Its sparse-tail cost need not be lower than addressing: large single gaps can require more "
        "bits than an absolute address.", "",
        "## Recursion probe: one known aligned 16×16 block at L=32", "",
        f"Seed {rec['seed']}; zero-based block origin {tuple(rec['block_origin'])}. "
        f"A separately generated 16×16 parity pattern produced **{rec['k']} flips**, with zero "
        "indicator bits outside the block. The second-level sieve tests the **exception indicator grid** "
        "not the contaminated target, once for each of four aligned blocks.", "",
        "| Block origin | Indicator ones | Exact parity certification |", "|---|---:|---|",
    ]
    for block in rec["sieve_blocks"]:
        lines.append(f"| {tuple(block['origin'])} | {block['ones']} | {'yes' if block['certified'] else 'no'} |")
    lines += [
        "", f"Structured block certified: **{'yes' if rec['sieve_certifies_structured_block'] else 'no'}**. "
        f"Whole 32×32 indicator also parity: **{'yes' if rec['whole_indicator_certified'] else 'no'}**. "
        "An all-zero block is itself parity; the three empty blocks are fixed background, not stored "
        "as separate records.", "",
        "| Exception representation | Exception bits | Base + exceptions | Saving vs this flat list |",
        "|---|---:|---:|---:|",
        f"| Structured block rule (31 generators + tag) | {rec['block_rule_bits']} | "
        f"{rec['recursive_total_bits']} | — |",
        f"| Global addressed flat list (11 bits/exception) | {rec['flat_addressed_bits']} | "
        f"{rec['flat_addressed_total_bits']} | **{rec['saving_bits']}** |",
        f"| Block-local addressed list (9 bits/exception) | {rec['flat_addressed_local_bits']} | "
        f"{rec['base_rule_bits'] + rec['flat_addressed_local_bits']} | **{rec['saving_local_bits']}** |",
        f"| Global streamed flat list (actual gamma+value) | {rec['flat_streamed_bits']} | "
        f"{rec['flat_streamed_total_bits']} | **{rec['saving_streamed_bits']}** |",
        "", f"The common L=32 base rule costs {rec['base_rule_bits']} bits. "
        "Decode the block rule into an indicator, embed at the fixed origin and XOR with a decoded "
        "base rule. Reconstruction of the indicator and full target: "
        f"**{'exact' if rec['indicator_reconstruction_exact'] and rec['reconstruction_exact'] else 'MISS'}**. "
        "Global addressed and streamed target reconstructions: "
        f"**{'exact' if rec['addressed_reconstruction_exact'] and rec['streamed_reconstruction_exact'] else 'MISS'}**. "
        f"The known block origin costs {rec['block_location_bits']} bits here; choosing one of four unknown "
        f"origins would cost {rec['location_bits_if_unknown']} more bits under a fixed-width locator. "
        "This one probe is exploratory, not a fourth pass line.", "",
        "## Reproduction and test verification", "",
        f"Second independent measurement run: **{'PASS' if repeat['non_runtime_equal'] else 'MISS'}** "
        "for deep equality of every measurement field, including individual trial lengths, crossover "
        "probes, pass indicators and all recursive results. The measurement function contains no runtime fields.", "",
        f"- First non-runtime SHA-256: `{repeat['first_non_runtime_sha256']}`",
        f"- Second non-runtime SHA-256: `{repeat['second_non_runtime_sha256']}`",
        f"- Measurement runtimes (excluded from equality): {result['runtime_seconds']:.3f}s and "
        f"{repeat['second_runtime_seconds']:.3f}s.", "",
    ]
    for run in result.get("verification", []):
        lines += [f"- `{' '.join(run['command'])}` — exit **{run['exit_code']}**", ""]
        useful = [line for line in (run["stdout"] + "\n" + run["stderr"]).splitlines()
                  if line.startswith(("Ran ", "OK", "FAILED", "ERROR ", "E   FileNotFoundError"))
                  or (" passed" in line and " in " in line) or "errors during collection" in line]
        if useful:
            lines += ["  ```text", *["  " + line for line in useful[-12:]], "  ```", ""]
    if result.get("verification"):
        lines += [
            "Verbatim subprocess stdout/stderr and exit codes are retained in the JSON. "
            "The round-3 report documents pre-existing full-suite collection blockers: missing "
            "`.github/workflows/grow.yml` and "
            "`training/reports/retained-skills/work-order-cases.json`. "
            "This experiment does not restore unrelated files.",
            "",
        ]
    lines += [
        "## Disclaimer", "",
        "- **Assumptions:** Know the original rule, dimensions, exception encoding arm and the exact logical "
        "record/payload boundaries from the surrounding store; no additional framing bits beyond the "
        "standing tag. The canonical r₀=0 gauge is free. Every flat exception pays one literal replacement "
        "value bit as requested, even though a flip could be inferred. The block location and its zero "
        "background are fixed for the recursion probe. These are logical persistent bits, not serialized "
        "byte lengths, Python object allocations, scratch state, circuit area or timing.",
        "- **Rejected alternatives:** Inferring or relearning the clean rule from corrupted data would change "
        "the measurement into a denoising problem. Omitting the value bit because flips are known violates "
        "the fixed addressed price line. Absolute positions in the streamed arm would not be gap coding. "
        "Elias gamma permits exact variable-length gaps without a trained codebook or distribution "
        "parameter. Run-length, Golomb/Rice, enumerative codes or jointly optimized rule/exception "
        "representations may be better, but would answer a different codec question. Interpolating k* "
        "between listed k or disregarding the N/4 cap would not establish the measured smallest crossing.",
        "- **What could be wrong:** The measured streamed threshold is conditional on the code, finite 20-seed "
        "sample and nested trajectories; the expectation over all uniform k-subsets need not cross at "
        "exactly the same k. A stream that must describe its own lengths, mode/codec and block tree may "
        "cost more. Actual hardware may incur access and storage overhead not captured here. Structured "
        "masks need not be parity on this fixed tiling; all-zero certificates are not evidence of compression "
        "for arbitrary mixed blocks. The recursion experiment is only one known-rule example.",
        "- **What evidence would change it:** Any payload-length or bit-for-bit counterexample, failed fresh-run "
        "reproducibility, or independent measurement disagreeing on the same seeds and accounting would "
        "invalidate the corresponding claims. More seeds (including out-of-sample structured deviations), "
        "enumerated or analytically calculated uniform-subset distributions, and alternative codecs with "
        "fully charged self-describing formats would refine the crossover and determine generalizability. "
        "A switch-level implementation with measured gate, framing and scratch costs would answer the "
        "separate physical-storage question.", "",
    ]
    return "\n".join(lines)
