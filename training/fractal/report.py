"""Render the short human-readable report from measured JSON data."""
from collections import Counter


def _range(values):
    values = [v for v in values if v is not None]
    if not values:
        return "—"
    return f"{min(values)}–{max(values)}" if min(values) != max(values) else str(values[0])


def _ratio(correct, total):
    return f"{correct}/{total} ({100.0 * correct / total!r}%)" if total else "— (0 predictions)"


def _status(value):
    return "PASS" if value else "FAIL"


def render_report(result):
    p1 = result["part1"]
    p2 = result.get("part2")
    p3 = result.get("part3")
    lines = [
        "# Fractal discovery — exact switch machines",
        "",
        f"**Part 1: {_status(p1['passed'])}.** "
        + (f"**Part 2: {_status(p2['passed'])}. Part 3: {_status(p3['passed'])}.**"
           if p2 is not None and p3 is not None
           else "**STOP:** later parts were not run."),
        "",
        "Reproduce from repository root with `python -m training.fractal.experiment`."
        " This standalone experiment uses only the Python standard library and does not change the generation path."
        " Full per-trial records and unrounded measured runtimes are in [fractal_discovery.json](fractal_discovery.json)."
        " The command exits nonzero if any fixed acceptance line misses.",
        "",
        f"Measured with Python {result['python'].split()[0]} on {result['platform']}."
        + (f" CPU: {result['cpu_model']}." if result.get("cpu_model") else "")
        + f" Total experiment wall time: {result['runtime_seconds']:.6f} s.",
        "",
        "## Part 1 — exact parity-grid commitment learner",
        "",
        "The learner maintains a parity-potential union-find over row and column variables."
        " A read-only root walk ensures contradictory corrections do not mutate the forest."
        " The exhaustive verifier traverses canonical logical states and checks every transition"
        " against an independent bitset of all feasible parity grids, including the raw"
        " forest on rejection and exact lossless logical encode/decode.",
        "",
        "| L | States | Transitions | Errors | Round trips | Wall time (s) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in p1["exhaustive"]:
        lines.append(f"| {r['L']} | {r['states']:,} | {r['transitions']:,} | {r['errors']} | "
                     f"{r['encode_decode_checks']:,} | {r['runtime_seconds']:.6f} |")
    lines += [
        "",
        "The compatible-family recurrence uses exact integers; the minimum fixed-width"
        " code length is `(F−1).bit_length()`. The canonical union-find tuple itself is"
        " not claimed to be a minimum-bit physical encoding.",
        "",
        "| L | F(L,L) | Minimum bits | Required bits | Enumeration agreement |",
        "|---:|---:|---:|---:|:---:|",
    ]
    for r in p1["counting"]:
        agree = r.get("matches_enumeration")
        lines.append(f"| {r['L']} | {r['family_count']} | {r['minimum_bits']} | "
                     f"{r['expected_minimum_bits']} | {'—' if agree is None else _status(agree)} |")
    lines += ["", "| Odd block b | Mode | Seed | States tested | Errors |",
              "|---:|---|---:|---:|---:|"]
    for r in p1["majority_anchor"]:
        lines.append(f"| {r['b']} | {r['mode']} | {r['seed'] if r['seed'] is not None else '—'} | "
                     f"{r['samples']:,} | {r['errors']} |")
    if not p1["passed"]:
        lines += ["", "### Discrepancies", "", repr(p1["discrepancies"])]
    if p2 is not None:
        lines += discovery_section(p2)
    if p3 is not None:
        lines += spotcheck_section(p3)
    if "test_verification" in result:
        lines += ["", "## Test verification", "",
                  "These are separate regression-test runs; complete verbatim logs are in the JSON."]
        for test in result["test_verification"]:
            lines += [f"`{test['command']}` — exit {test['exit_code']}", "", "```text",
                      test.get("summary_output", test["output"]).rstrip(), "```", ""]
            if test.get("note"):
                lines += [test["note"], ""]
    lines += [
        "",
        "## Disclaimer",
        "",
        "- **Assumptions:** Logical learner state identifies a family of compatible grids, not"
        " a history of duplicate/redundant corrections. Rule-90 uses the open-boundary stencil,"
        " with 46 free cells (the first row and the two boundary cells in each subsequent row)."
        " A literal topmost-leftmost anchor can have negative column offsets; the 9-bit ID"
        " uses the equivalent translated bounding-box representative. No rotations or reflections"
        " are identified. Equal family dimensions are ordered by ascending ID. Trial streams are"
        " uniform random permutations, and the target family is sampled using uniform free bits."
        " Predictions count distinct cells first forced before their own value was streamed;"
        " the at-lock snapshot is also reported. State charges are the requested ideal"
        " enumerative bit counts for fixed commitment count/rank; they exclude Python object"
        " overhead, shared library, and C's transient discovery stage.",
        "- **Alternatives rejected:** Two entirely free initial rows, periodic/zero boundaries,"
        " and dropping stencil boundary constraints would change the Rule-90 family dimension."
        " Direct integer GF(2) elimination avoids floating-point rank ambiguity, and"
        " selecting Rule-90 in advance or choosing seeds after looking at results would"
        " invalidate the discovery measurement.",
        "- **What could be wrong:** Finite seeded trials are not a proof of universal"
        " discovery or zero false-lock probability. An implementation or measurement bug"
        " could remain beyond the audited cases; the state-bit charge is not measured RSS"
        " or an implemented optimal compressed serializer. These experiments do not establish"
        " learning performance or benefits for the larger HiveMIND organism.",
        "- **Evidence that would change the approach:** Independent audit failures,"
        " different boundary conventions, additional predeclared seeds or adversarial"
        " targets exposing false locks or wrong forecasts, and comparisons against other"
        " exact family libraries would warrant a new experiment. This run's pass lines"
        " and seeds are not changed in response to any result.",
        "",
    ]
    return "\n".join(lines)


def discovery_section(p2):
    structured = p2["structured"]["trials"]
    noise = p2["noise"]["trials"]
    # Use raw rows rather than relying on rounded summary statistics.
    n = len(structured)
    cells = p2["grid_side"] ** 2
    locks = [r for r in structured if r["c_lock_time"] is not None]
    false_locks = [r for r in noise if r["c_lock_time"] is not None]
    total = lambda key, rows: sum(r[key] for r in rows)
    def values(key, rows):
        return [r[key] for r in rows]
    b_growth = p2["machine_b_state_growth_bits"]
    peak = max(b_growth)
    a_accepted = total("a_accepted", structured)
    lines = [
        "",
        "## Part 2 — discovery experiment",
        "",
        f"Grid: {p2['grid_side']}×{p2['grid_side']}; {p2['candidate_count']} distinct canonical stencils"
        f" (Rule-90 ID {p2['rule90_id']}); surplus threshold {p2['surplus_threshold']}."
        f" Seeds: structured `{p2['structured_seed']}`, noise `{p2['noise_seed']}`."
        f" Each suite contains {p2['trials_per_suite']} trials; elapsed {p2['runtime_seconds']:.6f} s.",
        "",
        "All three machines receive the same 256 corrections per trial. A is the"
        " hard-coded parity learner; B stores each correction without inference;"
        " C retains raw commitments and an alive mask until the minimum-dimension surviving"
        " stencil reaches surplus 19, then retains only its locked-family GF(2) equations."
        " No target-specific lock rule is used.",
        "",
        "| Measured metric | Structured | Noise |",
        "|---|---:|---:|",
        f"| Trials | {n} | {len(noise)} |",
        f"| C rejections per trial (min–max) | {_range(values('c_rejections', structured))} | {_range(values('c_rejections', noise))} |",
        f"| C locks | {len(locks)}/{n} | {len(false_locks)}/{len(noise)} |",
        f"| C lock step (min–max; locked only) | {_range(values('c_lock_time', locks))} | {_range(values('c_lock_time', false_locks))} |",
        f"| C rank at lock | {_range(values('c_lock_rank', locks))} | {_range(values('c_lock_rank', false_locks))} |",
        f"| C forced unseen predictions at lock (min–max) | {_range(values('c_at_lock_predictions', locks))} | {_range(values('c_at_lock_predictions', false_locks))} |",
        f"| C at-lock prediction accuracy | {_ratio(total('c_at_lock_correct', locks), total('c_at_lock_predictions', locks))} | {_ratio(total('c_at_lock_correct', false_locks), total('c_at_lock_predictions', false_locks))} |",
        f"| C distinct unseen predictions from lock onward (min–max) | {_range(values('c_forced_predictions', structured))} | {_range(values('c_forced_predictions', noise))} |",
        f"| C post-lock prediction accuracy | {_ratio(total('c_correct_predictions', structured), total('c_forced_predictions', structured))} | {_ratio(total('c_correct_predictions', noise), total('c_forced_predictions', noise))} |",
        f"| C peak post-lock persistent bits (min–max) | {_range(values('c_peak_post_lock_bits', locks))} | {_range(values('c_peak_post_lock_bits', false_locks))} |",
        "",
        "### Fixed pass lines",
        "",
        f"1. **{_status(all(r['c_rejections'] == 0 for r in structured))}** — "
        f"{sum(r['c_rejections'] == 0 for r in structured)}/{n} structured trials rejected zero corrections.",
        f"2. **{_status(all(r['c_lock_time'] is not None and r['c_lock_time'] <= 65 and r['c_forced_predictions'] >= 191 and r['c_correct_predictions'] == r['c_forced_predictions'] for r in structured))}** — "
        f"{sum(r['c_lock_time'] is not None and r['c_lock_time'] <= 65 and r['c_forced_predictions'] >= 191 and r['c_correct_predictions'] == r['c_forced_predictions'] for r in structured)}/{n}"
        " met ≥191 distinct unseen predictions, 100% accuracy, and lock by step 65.",
        f"3. **{_status(all(r['c_peak_post_lock_bits'] is not None and r['c_peak_post_lock_bits'] <= 231 for r in structured))}** — "
        f"{sum(r['c_peak_post_lock_bits'] is not None and r['c_peak_post_lock_bits'] <= 231 for r in structured)}/{n} structured trials stayed within 231 bits post-lock.",
        f"4. **{_status(len(false_locks) == 0)}** — {len(false_locks)} of {len(noise)} noise trials false-locked.",
        "",
        f"Structured lock-step histogram (step: count): {dict(sorted(Counter(values('c_lock_time', locks)).items()))}.",
        f"Locked stencil ID histogram: {dict(sorted(Counter(values('c_lock_id', locks)).items()))}.",
        "",
        "For comparison, if the prediction requirement is interpreted as an instantaneous"
        " snapshot at lock rather than distinct predictions made from lock onward,"
        f" {sum(r['c_lock_time'] is not None and r['c_lock_time'] <= 65 and r['c_at_lock_predictions'] >= 191 and r['c_at_lock_correct'] == r['c_at_lock_predictions'] for r in structured)}/{n}"
        " trials satisfy that stricter version. In the primary metric a prediction made"
        " at any point after lock is counted only once, before its correction. For correct"
        " Rule-90 locks at surplus 19 and final rank 46, the count is"
        " `(256 - lock_step) - (46 - lock_rank) = 191`:"
        " the remaining independent corrections are excluded.",
        "",
        "### Baseline contrasts (not pass/fail)",
        "",
        f"- A structured acceptance: {_ratio(a_accepted, n*cells)};"
        f" {total('a_rejections', structured):,} rejections, per-trial accepted range"
        f" {_range(values('a_accepted', structured))}.",
        f"- B accepted {total('b_accepted', structured):,}/{n*cells:,} structured and"
        f" {total('b_accepted', noise):,}/{len(noise)*cells:,} noise corrections."
        f" Fixed-count state charge `ceil(log2 C(256,k)) + k` peaks at {peak} bits"
        f" (steps {', '.join(str(i) for i,v in enumerate(b_growth) if v == peak)})"
        f" and ends at {b_growth[-1]} bits when every cell is revealed.",
        "",
        "| B committed cells | 0 | 31 | 46 | 65 | 128 | 171 | 256 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        "| B state bits | " + " | ".join(str(b_growth[k]) for k in (0, 31, 46, 65, 128, 171, 256)) + " |",
        "",
        "All 257 B growth points and all 200 individual trial records are stored in the JSON.",
    ]
    failing = [r for r in structured if (
        r["c_rejections"] != 0 or r["c_lock_time"] is None or r["c_lock_time"] > 65
        or r["c_forced_predictions"] < 191
        or r["c_correct_predictions"] != r["c_forced_predictions"]
        or r["c_peak_post_lock_bits"] is None or r["c_peak_post_lock_bits"] > 231
    )]
    if failing or false_locks:
        lines += ["", "### Exact failed-trial records", "",
                  "Unmodified records for failed structured trials and false locks are in the JSON:",
                  "", "```text"]
        for suite, rows in (("structured", failing), ("noise", false_locks)):
            for row in rows:
                lines.append(f"{suite}: {row!r}")
        lines.append("```")
    return lines


def spotcheck_section(p3):
    lines = ["", "## Part 3 — direct GF(2) rank spot-checks", "",
             "| Stencil bounding shape | Measured constraint rank | Family dimension | Formula | Required | Result |",
             "|---|---:|---:|---:|---:|---|"]
    for r in p3["stencil_families"]:
        lines.append(f"| {'×'.join(map(str,r['shape']))} | {r['rank']} | {r['dimension']} | "
                     f"{r['formula_dimension']} | {r['expected_dimension']} | {_status(r['passed'])} |")
    lines += ["", "The constraint-rank calculation also covered all supports with each"
              " exact bounding shape: " + ", ".join(
                  f"{r['supports_checked']} supports for {'×'.join(map(str, r['shape']))}"
                  f" (rank range {r['rank_min']}–{r['rank_max']})"
                  for r in p3["stencil_families"]
              ) + ".", "", "| Other check | Measured | Required | Result |", "|---|---:|---:|---|"]
    for r in p3["reed_muller"]:
        lines.append(f"| RM({r['order']},{r['variables']}) rank | {r['dimension']} | "
                     f"{r['expected_dimension']} | {_status(r['passed'])} |")
    t = p3["tensor_stack"]
    b = p3["log2_binomial"]
    lines += [f"| {t['folds']}-fold 2×2 tensor rank | {t['dimension']} | {t['expected_dimension']} | {_status(t['passed'])} |",
              f"| log₂ C({b['n']},{b['k']}) | {b['value']!r} | {b['expected']} ± {b['tolerance']} | {_status(b['passed'])} |"]
    return lines
