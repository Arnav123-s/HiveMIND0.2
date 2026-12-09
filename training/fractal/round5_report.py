"""Render the round-5 audit; keep measured results distinct from fixed targets."""
from __future__ import annotations


def fmt(value):
    if value is None:
        return "Not run"
    if isinstance(value, bool):
        return "PASS" if value else "MISS"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, list):
        return ", ".join(fmt(x) for x in value)
    return str(value)


def render_report(result: dict) -> str:
    a1, a2, b = (result[key] for key in ("a1", "a2", "b"))
    repeat = result["reproducibility"]
    lines = [
        "# Fractal round 5 — verification and read-aware planning", "",
        f"Base: `{result['round4_base']}` (`codex/fractal-round4`); branch `{result['branch']}`. "
        "Isolated exact-switch experiments; no change to the generation/training path.", "",
        f"**Part A: {fmt(result['part_a_passed'])}. A1: {fmt(a1['passed'])}; "
        f"A2: {fmt(a2['passed'])}. Part B: measured (no performance pass line).**", "",
        "Reproduce from the repository root:", "",
        "```sh", "python -m training.fractal.round5 --record-tests", "```", "",
        "The driver writes both reports even if a fixed line fails and exits nonzero on a miss. "
        "Machine-readable measurements, every fixed line (including those not run), per-pattern allocations, "
        "second run, and verbatim test stdout/stderr/exit codes: [fractal_round5.json](fractal_round5.json).", "",
        "## A1 — read-aware forgetting", "",
        "Aligned dyadic blocks, row-major quadrants (0, 1 on top; 2, 3 below). "
        "The checkerboard is used only to initialize counts. Read bounds use the retained frontier, "
        "not a checkerboard or affine rule. Each queried intersection of size k with an n-cell terminal "
        "of retained count q contributes the tight interval [max(0, q − (n − k)), min(q, k)]. "
        "Disjoint terminal intervals add; a read succeeds exactly when their sum is a singleton.", "",
        "The enumeration starts from 64 one-bit terminal counts and 21 split flags. It counts legal "
        "five-collapse permutations (each collapse replaces four terminal children with their parent), then "
        "enumerates budget-feasible schedules, allowing at most one collapse per epoch, including no-op "
        f"epochs, with budgets {a1['budgets']}. Reads are assessed after each epoch's action.", "",
        "| Fixed line | Required | Actual | Result |",
        "|---|---:|---:|---|",
    ]
    labels = {
        "fully_expanded_bits": "Fully expanded bits",
        "legal_five_collapse_orders": "Legal five-collapse orders",
        "budget_feasible_orders": "Budget-feasible orders",
        "optimal_orders": "Optimal orders",
        "optimal_completed_quadrants": "Quadrants completed by optimal orders",
        "attempted_reads_per_epoch": "Attempted reads/epoch",
        "attempted_reads_total": "Attempted reads, five epochs",
        "optimal_successful_reads": "Optimal successful reads",
    }
    for key, required in a1["required"].items():
        actual = a1["actual"][key]
        lines.append(f"| {labels.get(key, key)} | {fmt(required)} | {fmt(actual)} | "
                     f"{fmt(actual == required)} |")
    if a1["not_run_due_to_stop_rule"]:
        lines += [
            "| Saturated quadrant 2 successful reads | 1,500 | Not run | STOP |",
            "| Affine family recognizer (4×4 arrays) | 32/65,536 | Not run | STOP |",
            "| Greedy-failure case: greedy / optimal reads | 0 / 99 | Not run | STOP |",
            "",
            "**Stop rule invoked for A1.** The discrepancy is in the fixture itself under literal read "
            "multiplicities: 64 × 1 + 4 × (32 + 2 + 3 + 4) = 228, not 300. All other weights are zero. "
            "Five epochs therefore contain 1,140 attempted reads. The untouched required 1,384 successful "
            "reads would exceed this total.", "",
            f"A representative optimum has retained bit totals {a1['example_optimal_epoch_bits']}, "
            f"successful reads {a1['example_optimal_epoch_successful_reads']}, and failed reads "
            f"{a1['example_optimal_epoch_failed_reads']} (total {a1['optimal_failed_reads']}). "
            "The first four collapses each lose the four individual cell counts of a nonsaturated 2×2 "
            "block; the fifth loses the four quadrant-1 2×2 counts (weight 2 each), as well as keeping the "
            "16 cells ambiguous. Loss 4+8+12+16+(16+8)=64. "
            "The fifth collapse is forced by the 70-bit deadline, so every feasible schedule completes "
            "one quadrant; the cheapest quadrant to forget is quadrant 1, in 4! = 24 orders.", "",
            "We did not pad the stream by adding 72 unweighted reads per epoch (contrary to the zero-other-weights "
            "instruction). Even 72 guaranteed-successful reads per epoch would give 1,436, not 1,384; "
            "normalizing weights to probabilities and maximizing the expected successes of a fixed schedule "
        "over 300 draws/epoch gives "
            "1,500 − 64×300/228 ≈ 1,415.79, not 1,384. A finite sampled stream would need a sampling "
            "rule and seed or the actual attempted reads. No downstream A1 checks are counted as reproduced.", "",
        ]
    lines += [
        "## A2 — fixed-total vote tower", "",
        "Strict majority (> half; ties zero). For an n-cell block and public total T, the feasible count "
        "interval is [max(0,T−(64−n)), min(n,T)]. The root majority is fixed by T. "
        "A nonroot block sends a full 2j+1-bit count if its parent's majority can vary, one vote bit if "
        "only its own majority can vary, and no bits otherwise. Each noncell message is assembled only "
        "from four child messages and T. An independent oracle enumerates attainable counts by outside-cell "
        "capacity, and checks all feasible ordered quadruples of child counts once per level. Counts are "
        "checked where the protocol carries full counts or T alone fixes the count.", "",
        "| Fixed line | Required | Actual | Result |", "|---|---:|---:|---|",
    ]
    for key, label, required in (
        ("local_configurations_checked", "Local configurations checked", 115122),
        ("incorrect_majorities", "Incorrect majorities", 0),
        ("incorrect_counts", "Incorrect counts", 0),
        ("incorrect_widths", "Incorrect widths", 0),
        ("transition_writes", "T=8→9 bits written", 53),
        ("transition_retires", "T=8→9 bits retired", 16),
        ("naive_full_count_bits", "Naive full-count bits", 132),
        ("T_9_to_56_bits", "T in 9…56, message bits", 116),
        ("T_3_to_8_bits", "T in 3…8, message bits", 80),
        ("T_1_to_2_bits", "T in 1…2, message bits", 64),
        ("T_0_and_64_bits", "T in {0,64}, message bits", 0),
    ):
        if key.startswith("transition_"):
            actual = a2.get("transition", {}).get(key.removeprefix("transition_"))
        elif key.startswith("T_"):
            ts = {"T_9_to_56_bits": range(9, 57), "T_3_to_8_bits": range(3, 9),
                  "T_1_to_2_bits": range(1, 3), "T_0_and_64_bits": (0, 64)}[key]
            totals = a2.get("tower_message_totals")
            actual = sorted({totals[str(t)] for t in ts}) if totals is not None else None
        else:
            actual = a2.get(key)
        checked = a2["pass_lines"].get(key)
        lines.append(f"| {label} | {fmt(required)} | {fmt(actual)} | "
                     f"{fmt(checked) if checked is not None else 'STOP'} |")
    if "local_configurations_by_level" in a2:
        counts = a2["local_configurations_by_level"]
        lines += ["", "Ordered child-count configurations by parent level: " +
                  ", ".join(f"j={j}: {fmt(c)}" for j, c in counts.items()) + "."]
    if "transition" in a2:
        lines += [
            "", "T=8→9 is a one-cell 0→1 change in a row-major prefix grid. Unchanged-width messages "
            "write only changed bit positions; a changed width retires the whole old message and writes "
            "the whole new message. The public T and fixed geometry/framing are not charged.", "",
            "| Message level | Written bits | Retired bits |", "|---:|---:|---:|",
        ]
        for row in a2["transition"]["by_level"]:
            lines.append(f"| {row['level']} | {row['writes']} | {row['retires']} |")
    if "tower_message_totals" in a2:
        totals = a2["tower_message_totals"]
        lines += [
            "", "Naive: 64 cell bits + 16×3 count bits + 4×5 count bits = 132; the public root is not "
            "stored. Fixed-total compression's upper end is not fully symmetric because ties are zero: "
            f"T=57…62 uses {', '.join(map(str, sorted({totals[str(t)] for t in range(57, 63)})))} bits; "
            f"T=63 uses {totals['63']} bits. Every T is recorded in JSON.", "",
        ]

    greedy, planner, target = b["greedy"], b["planner"], b["requested_greedy"]
    g, p, gr, pr = greedy["scores"], planner["scores"], greedy["reads"], planner["reads"]
    lines += [
        "## B — routed store with uniform scale reads", "",
        f"Replay the exact round-2 stream (seed {b['configuration']['stream_seed']}) at 16×16: "
        "32 patterns (16 parity, 16 clumped), "
        "2,560-bit resident budget, one mode tag per pattern. The existing sieve, factored parity storage, "
        "flat count-array fallback (mixed retained levels across patterns), packed coarsening, admission "
        "loop, read verifier and bit accounting are shared. Only the selection policy changes.", "",
        "**Uniform-read assumption:** each pattern's five complete aligned scale-count collections "
        "(sides 1, 2, 4, 8, 16) has weight one. A scale read is successful only when ALL counts on that "
        "scale are identifiable. This objective is not the mean-read-cost metric, which is the original "
        "cold recoverable aligned count query metric, counting the actual field bits read plus its tag.", "",
        "**Planner:** exact dynamic programming over reachable retained levels of the resident patterns "
        "and pending arrival, maximizing summed exact scales under the same budget at each overflowing "
        "admission. This is an exact current-admission search, not an offline optimum over future arrivals; "
        "no coarsening is reversed and the planner sees neither original grids nor future patterns. "
        "All 32 admissions were checked against the budget; overflowing admissions were also checked against their optimal planned scores and bit totals. "
        "Each partial allocation keeps the best score at each charged bit count up to 2,560; "
        "at most 2,561 DP entries and five reachable levels per pattern make exact search small enough. "
        "Tie-breaks prefer the largest charged bit total at the maximum score (avoid needless forgetting), "
        "then coarsen older patterns first.", "",
        "| Metric | User-stated greedy | Replayed greedy (unchanged flat) | Planner | Planner − replayed greedy |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label, current_g, current_p in (
        ("exact_pattern_scales", "Exact scales / 160", g["exact_pattern_scales"], p["exact_pattern_scales"]),
        ("clumped_exact_pattern_scales", "Clumped exact scales / 80",
         g["clumped_exact_pattern_scales"], p["clumped_exact_pattern_scales"]),
        ("total_bits", "Final bits", g["total_bits"], p["total_bits"]),
        ("mean_bits_per_query", "Mean read (bits)", gr["mean_bits_per_query"], pr["mean_bits_per_query"]),
    ):
        delta = current_p - current_g
        delta_text = f"{delta:+.2f}" if isinstance(delta, float) else f"{delta:+,}"
        lines.append(f"| {label} | {fmt(target[key])} | {fmt(current_g)} | {fmt(current_p)} | {delta_text} |")
    lines += [
        "", "**Baseline discrepancy:** the original flat replay on the pinned commit scores "
        f"{g['clumped_exact_pattern_scales']}/80 clumped scales, not {target['clumped_exact_pattern_scales']}/80. "
        "The 49/80 number belongs to the *pyramid* fallback (129/160 overall) in round 3; "
        "the flat 131/160 total with 80 parity scales implies 51 clumped scales. Both baseline columns "
        "are retained; the experiment compares against the actual unmodified policy.", "",
        f"Peak resident bits: greedy {fmt(g['peak_resident_bits'])}, planner {fmt(p['peak_resident_bits'])}. "
        f"Parity exact scales: greedy {g['exact_pattern_scales'] - g['clumped_exact_pattern_scales']}/80, "
        f"planner {p['exact_pattern_scales'] - p['clumped_exact_pattern_scales']}/80. "
        f"Cold recoverable query totals (queries / bits read): greedy {fmt(gr['query_count'])} / "
        f"{fmt(gr['bits_read'])}, planner {fmt(pr['query_count'])} / {fmt(pr['bits_read'])}. "
        "Mean read is bits divided by query count; these denominators can differ with the allocation.", "",
        f"**Finding:** planner {'loses to' if p['exact_pattern_scales'] < g['exact_pattern_scales'] else 'beats' if p['exact_pattern_scales'] > g['exact_pattern_scales'] else 'ties'} "
        f"the replayed greedy policy on overall exact scales. No pass line on Part B.", "",
        "## Verification", "",
        f"Python {result['python']}; {result['platform']}. Two fresh interpreter runs: "
        f"{result['runtime_seconds']:.3f}s and {repeat['second_runtime_seconds']:.3f}s.", "",
        f"Non-runtime equality: **{fmt(repeat['non_runtime_equal'])}**. First SHA-256 "
        f"`{repeat['first_non_runtime_sha256']}`; second SHA-256 "
        f"`{repeat['second_non_runtime_sha256']}`. Deep equality is also checked; the JSON contains both runs.", "",
    ]
    for test in result["verification"]:
        # JSON retains full output verbatim. Show commands and final summary here.
        lines += [f"### {test['scope']}", "", "```sh", " ".join(test["command"]),
                  "```", f"Exit code: {test['exit_code']}.", "", "```text"]
        if test["exit_code"] == 0:
            lines += test["stdout"].strip().splitlines()[-3:]
        else:
            lines += test["stdout"].strip().splitlines()[-8:]
        lines += ["```", ""]
    if any(t["scope"] == "full_suite" and t["exit_code"] != 0 for t in result["verification"]):
        lines += [
            "The full-suite collection errors are the same missing base files documented in round 4: "
            "`.github/workflows/grow.yml` and `training/reports/retained-skills/work-order-cases.json`. "
            "They are outside the experimental scope and were not altered. No claim of full-suite success.", "",
        ]
    # Derive a concrete example of the streaming tie's cost from both measured traces.
    def greedy_admission(index):
        return (
            (index + 1) * len(b["configuration"]["scales"]) -
            sum(step["loss"] for step in g["coarsenings"] if step["arrival"] <= index),
            g["admission_bits"][index],
        )

    g18, g19 = (greedy_admission(i) for i in (17, 18))
    p18, p19 = (planner["admission_checks"][i] for i in (17, 18))
    lines += [
        "## Disclaimer", "",
        "- **Assumptions and scope.** A1 uses integer read multiplicities on aligned quadtree blocks "
        "and scores after the collapse; the explicit read weights conflict with the prescribed attempted "
        "counts. We stop A1 rather than silently modify the read stream. A2 assumes a public exact total, "
        "known geometry, strict nonrecursive *count* majority at every block, and a one-cell flip for "
        "T=8→9; changes to public T, framing, transient working memory and computation are not charged. "
        "Message counts are logical payload bits, not Python allocation or hardware write energy.",
        "- **Alternatives rejected.** Padding A1 with hidden reads or using the true checkerboard/rule at "
        "read time would violate the provided frontier-only experiment. No undeclared sampling distribution "
        "was introduced. B uses an exact multiple-choice DP for the bounded current-admission problem "
        "rather than a Lagrangian price trial (which can leave a discrete duality gap), or offline whole-stream "
        "reallocation (which would alter the streaming constraint). The baseline replay is not changed "
        "to force its clumped total to 49.",
        "- **What could be wrong.** The intended A1 reference may use weights as relative probabilities "
        "rather than multiplicities, or a distinct read trace, but its exact schedule cannot be recreated "
        "from this description. B's uniform complete-scale objective is only a surrogate for useful reads. "
        "Exact at a given admission does not mean exact at the end of an irreversible stream: a locally "
        "best allocation can spend extra bits to preserve costly scales or forget cheap parity detail, "
        "leaving fewer zero- or low-loss options when later patterns arrive. The greedy marginal "
        "loss-per-bit policy can preserve more flexibility despite being locally suboptimal in general. "
        f"For example, after arrival 18 greedy has {g18[0]} exact scales at {g18[1]} bits, whereas the "
        f"planner has {p18['exact_pattern_scales']} at {p18['charged_bits']} bits. After arrival 19 "
        f"greedy has {g19[0]} at {g19[1]}, versus planner {p19['exact_pattern_scales']} at "
        f"{p19['charged_bits']}. Thus the equal-score retention tie at arrival 18 leaves less headroom "
        "for the very next admission. "
        "Tie-breaks change trajectories, and neither policy minimizes cold query cost. This is one fixed "
        "stream and not evidence about arbitrary future workloads.",
        "- **Evidence that would change the conclusion.** A complete A1 reference read multiset for each "
        "epoch (or corrected weights, explicit sampling/rounding and seed) would permit the exact "
        "requested reproduction, including the currently unrun checks. For B, predeclared nonuniform "
        "read traces, independent additional streams/budgets, alternative deterministic tie-breaks, and "
        "a separate offline optimum or online lookahead experiment could establish whether the present "
        "gap generalizes or is a consequence of myopic coarsening. The pinned full-suite missing fixtures "
        "would need to be restored to establish full-project test success.",
        "",
    ]
    return "\n".join(lines)
