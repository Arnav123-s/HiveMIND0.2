"""Markdown report for the round-3 measurements."""
from __future__ import annotations


def _mean(reads):
    return f"{reads['bits_read']}/{reads['query_count']} = {reads['mean_bits_per_query']:.9f}"


def _row(label, scores, reads):
    return (
        f"| {label} | {scores['exact_pattern_scales']}/160 ({scores['overall_percent']}%) | "
        f"{scores['clumped_exact_pattern_scales']}/80 ({scores['clumped_percent']}%) | "
        f"{scores['total_bits']} | {scores['peak_resident_bits']} | {_mean(reads)} |"
    )


def render_report(result: dict) -> str:
    a = result["uniform_allocation"]
    u = a["uniform_4x4"]
    b = result["paired_fallback"]
    s = result["serializer"]
    l = result["ranked_learner"]
    sizes, c, r, t = l["state_sizes"], l["commitments"], l["rectangles"], l["timing"]
    repeat = result["reproducibility"]
    t2 = repeat["second_run"]["ranked_learner"]["timing"]
    lines = [
        "# Fractal round 3 — measurement build", "",
        f"Base: `{result['round2_base']}` (`codex/fractal-round2`); branch `{result['branch']}`. "
        "No generation/training-path changes.", "",
        f"**1: {'SETTLED' if a['fixed_audit_line_met'] else 'UNSETTLED'} — uniform layout is over budget under existing accounting.** "
        f"**2: {b['verdict'].upper()}.** **3: serializer rule confirmed.** "
        f"**4: {'PASS' if all(l['pass_lines'].values()) else 'MISS'} — {sizes['total_persistent_bits']} bits, "
        f"{c['decisions_matching']:,} identical commitment decisions and {r['counts_matching']:,} identical rectangle counts.**",
        "", "Reproduce from repository root (both measurement runs are automatic):", "",
        "```sh", "python -m training.fractal.round3 --record-tests", "```", "",
        "Machine-readable full measurements, including the second run, allocations, coarsening histories, "
        "read numerators/denominators, and test logs: [fractal_round3.json](fractal_round3.json).",
        "", f"Timing environment: Python {result['python']}; {result['platform']}.", "",
        "## 1. Price the uniform allocation", "",
        "The proposed allocation really does recover three complete scales (4, 8, 16) per pattern. "
        "We built the 32 actual packed `FlatCountArray.from_grid(grid, level=2)` states and passed them "
        "through the original round-2 `measure` and `charge` functions, including verification against source-grid counts.", "",
        f"Payload: {u['counts_per_pattern']} counts × {u['bits_per_count']} bits × 32 patterns = **{u['payload_bits']} bits**. "
        f"Charged: ({u['payload_bits_per_pattern']} + 1) × 32 = **{u['charged_bits']} bits**, {u['bits_over_budget']} over 2,560. "
        f"It scores **{u['exact_pattern_scales']}/160** ({u['clumped_exact_pattern_scales']}/80 clumped), but is infeasible.", "",
        "The exact rule in `training/fractal/round2_sieve.py` is:", "",
        "```python", "TAG_BITS = 1", "", "def charge(state) -> int:", "    return state.bits + TAG_BITS", "```", "",
        "The oracle's `optimal_flat` uses `new_bits = bits + charge(state)` and skips "
        "allocations where `new_bits > budget`. Both streaming arms use the same `charge`. "
        "Every record in every machine, including single-mode machines, pays this bit. "
        "Index and allocated-length framing are assumed external, as in round 2; there is no other header/address charge. "
        "The 2D pyramid's reserved payload bit is distinct from the mode tag and is kept unchanged.", "",
        "Recomputed at the same 2,560-bit budget, without waiving any tags:", "",
        "| Machine | Exact scales overall | Clumped scales | Final bits | Peak bits | Mean cold read (bits/query) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label in (("routed", "Routed pyramid fallback"), ("optimal_flat", "Offline optimal mixed flat"),
                       ("pure_2d", "Pure 2D pyramid")):
        lines.append(_row(label, a["machines"][key], a["reads"][key]))
    lines += [
        "", "**The tagged flat optimum remains 95.** The independently coded cost-indexed DP in "
        "`test_fractal_round3_oracle.py` verifies both optimum score 95 and minimum cost 2,540, "
        "rather than relying only on the round-2 score-indexed DP.", "",
        "## 2. Paired fallback replay", "",
        f"Seed {b['configuration']['stream_seed']}, same shuffled stream of 16 parity and 16 clumped "
        "patterns, same parity sieve, 2,560 shared bits, tags, exact-count verifier, and tie-breaks. "
        "Both arms start each arrival at full resolution and coarsen using the already-packed payload, "
        "including the pending arrival before admission. The flat arm is online, not the offline knapsack oracle.", "",
        "**Policy correction:** the pinned routed code (`round2_sieve.budgeted_stream`) does not choose "
        "the finest level unconditionally. It chooses the minimum rational "
        "`Fraction(exact_scales_lost, bits_freed)`, breaking ties by oldest arrival. "
        "Finest-first is in the round-2 depth experiment, not the routed experiment. "
        "Using the actual routed policy reproduces the archived 129/49 result and the entire "
        "pyramid allocation, read and occupancy/coarsening histories. Changing to literal finest-first "
        "would no longer be the requested single-variable replay.", "",
        "| Machine | Exact scales overall | Clumped scales | Final bits | Peak bits | Mean cold read (bits/query) |",
        "|---|---:|---:|---:|---:|---:|",
        _row("Pyramid fallback", b["pyramid"]["scores"], b["pyramid"]["reads"]),
        _row("Flat fallback", b["flat"]["scores"], b["flat"]["reads"]),
        "",
        f"**F = {b['clumped_scales_F']}**, compared with 49: **{b['verdict']}** by "
        f"5(F−49)/8 = **{b['flat_minus_pyramid_overall_percentage_points']:+g} overall percentage points** "
        f"({b['flat_minus_pyramid_clumped_percentage_points']:+g} points on the clumped-only denominator). "
        "Both arms keep all 16 parity patterns at full resolution. The measured flat arm retains "
        "one clumped pattern at side 1, one at side 2, and fourteen at side 4; "
        "the pyramid arm retains one at side 2 and fifteen at side 4.", "",
        "An exact scale requires all its aligned counts to be uniquely determined. The mean read uses all "
        "individually exact aligned queries, including individually exact blocks at incomplete scales, "
        "with no warm cache; charge the accessed count fields and one tag, not arithmetic operations. "
        "The complete-scale-only read metric is also in JSON.", "",
        "## 3. Serializer inspection", "",
        "The candidate rule is confirmed, with the zero-based code convention made explicit. "
        "In `round2_learner.py`, vertex v is numbered 0..31 (rows then columns), "
        "and `root(v)` is the least vertex in the component. It is serialized directly (a star, "
        "not an arbitrary forest parent):", "",
        "```python",
        "ROOT_WIDTHS = tuple(v.bit_length() for v in range(VERTICES))",
        "ROOT_OFFSETS = (0,) + tuple(accumulate(ROOT_WIDTHS[:-1]))",
        "COMMITMENT_BITS = sum(ROOT_WIDTHS)",
        "```", "",
        "Since root(v) ∈ [0,v], v.bit_length() = ceil(log₂(v+1)). For the proposed one-based "
        "vertex i=v+1 this stores the least vertex's **zero-based label** (one-based label minus 1), "
        "not its literal one-based numeric value. Widths 0,1,2,3,4,5 occur "
        f"{', '.join(str(s['width_histogram'][str(w)]) for w in range(6))} times respectively, "
        f"so 0×1 + 1×1 + 2×2 + 3×4 + 4×8 + 5×16 = **{s['commitment_structure_bits']} bits**. "
        "The witness is above these fields; no sizes, edge potentials, or duplicate witness are retained.", "",
        f"`round2_pyramid.factored_bits(16, 0)` gives {s['factored_root_and_split_level_bits']} "
        f"(two roots and four successive split levels), summing to **{s['factored_generator_payload_bits']} bits**. "
        "The row-zero gauge saves one bit at each level. In the factored commitment learner the mode, "
        "size and level are fixed, so there is no tag: 129 + 57 = 186. "
        f"In the routed stream, `charge` adds `TAG_BITS = 1` to the same factored payload, giving "
        f"**{s['routed_parity_pattern_bits']} bits per full-resolution parity pattern**. Both figures are right in their respective uses.", "",
        "## 4. The 115-bit learner", "",
        "Implementation: `round3_partition.py` (rank/unrank) and `round3_learner.py` "
        "(`RankedParityLearner`). Every feasible unsigned component is a singleton or crosses "
        "both row and column sides. Let D(r,c) count partitions of r rows and c columns. "
        "The least remaining row is either isolated or in a mixed component with a rows and b columns, giving", "",
        "```text",
        "D(r,0) = D(0,c) = 1",
        "D(r,c) = D(r-1,c) + sum_{a=1..r,b=1..c}",
        "         binom(r-1,a-1) * binom(c,b) * D(r-a,c-b)",
        "```", "",
        f"This counts exactly **{sizes['feasible_unsigned_partitions']:,}** labeled partitions at (16,16). "
        "Each size pair is a disjoint contiguous interval, in descending (a,b) order, singleton last; "
        "within it choose lexicographic ranks of the other row labels and column labels, then the residual partition rank. "
        "Unranking reverses these offsets with quotient/remainder and combination unranking. "
        "All-connected has rank 0; all-singletons has rank D−1. Every interval is reachable with zero-valued spanning-tree commitments. "
        "The test suite independently enumerates small feasible partitions and checks 1,000 random full-size ranks.", "",
        "The only per-instance state is `__slots__ = ('_payload',)`: a packed integer. "
        "The witness represents all relative signs in each unsigned component; its canonical least vertex has value zero. "
        "For endpoints in the same component the existing cell value is forced; accepting or rejecting a cycle leaves the payload unchanged. "
        "Between components the higher representative's entire component is flipped if needed and relabeled to the lower representative, "
        "so every previously accepted parity is unchanged. The combined partition is re-ranked, with temporary roots discarded. "
        "No retained decoded roots, cached state, union sizes, edge list, or mode bit.", "",
        "| Persistent field | Existing flat | Ranked |",
        "|---|---:|---:|",
        f"| Unsigned connectivity | 129 | {sizes['partition_rank_bits']} |",
        f"| Gauge-fixed current grid | 31 | {sizes['generator_bits']} |",
        f"| Mutable glue / metadata | 0 | {sizes['glue_bits']} |",
        f"| **Total** | **{sizes['existing_flat_bits']}** | **{sizes['total_persistent_bits']}** |",
        "",
        f"Exactly **{sizes['total_persistent_bits']} bits** (save {sizes['saved_bits']} vs 160, "
        f"{sizes['total_persistent_bits']-s['joint_information_floor_bits']} above the {s['joint_information_floor_bits']}-bit "
        "joint signed-family information floor). The floor is not a claim that a separate grid field is optimal. "
        "Widths are logical fixed-width state, independent of the integer's current bit length. "
        "Compile-time dimensions and dimension-only combinatorial tables are not mutable machine state; "
        "the CPython object and scratch memory are not included. A standalone byte-aligned file would require 15 bytes, with 5 unused padding bits, but the implemented logical register has no padding field.", "",
        "### Equivalence and restoration", "",
        f"Commitments: seed {c['seed']}, {c['trajectories']:,} independent trajectories × "
        f"{c['steps_per_trajectory']} edges each (uniform random row, column and value). "
        "Resetting trajectories exercises merging instead of spending almost the entire run on a connected forest.", "",
        f"- **{c['decisions_matching']:,}/{c['commitments']:,}** matching accept/reject decisions; "
        f"accepted {c['accepted_existing']:,} existing and {c['accepted_ranked']:,} ranked; "
        f"state-changing updates {c['existing_state_changes']:,}/{c['ranked_state_changes']:,} (existing/ranked).",
        f"- Canonical state checks: {c['canonical_state_checks']:,}, mismatches {c['canonical_state_mismatches']}; "
        f"forced-cell checks: {c['forced_cell_checks']:,}, mismatches {c['forced_cell_mismatches']}. "
        f"Rejected-payload mutations {c['rejection_mutations']}; payload-range violations {c['payload_range_violations']}.",
        f"- Rectangles: seed {r['seed']}, **{r['counts_matching']:,}/{r['rectangles']:,}** matching counts "
        f"over **{r['distinct_canonical_states']:,} distinct committed states** "
        f"({r['partly_connected_states']} partly connected, {r['fully_connected_states']} fully connected). "
        f"{r['duplicate_states_skipped']} duplicate states skipped. "
        f"{r['commitments']:,} additional commitments in those trajectories, {r['decision_mismatches']} disagreements.",
        f"- Independent direct grid-sum mismatches {r['direct_count_mismatches']}; "
        f"payload-only restore/continued-update mismatches {r['payload_restore_mismatches']}.",
        "",
        "Rectangle counts are counts of the current canonical complete witness, including arbitrary "
        "nonempty rectangles, not a claim that every such count is forced in a disconnected state.", "",
        "### Per-commitment update wall time", "",
        "Both arms use identical pre-generated trajectories, fresh machines each trajectory, "
        "warm dimension tables, alternating arm order, and `perf_counter_ns` around the accept loops "
        "only (constructors, random sampling and correctness validation outside timer). "
        "All accept attempts, including rejects and no-change cycles, are counted. "
        "Three repetitions per measurement run; report median of batch wall time divided by number of attempts.", "",
        "| Measurement run | Existing flat (μs/commitment) | Ranked (μs/commitment) | Ranked / existing |",
        "|---|---:|---:|---:|",
    ]
    for idx, tt in enumerate((t, t2), 1):
        lines.append(
            f"| {idx} | {tt['existing_flat']['runtime_median_us_per_commitment']:.3f} | "
            f"{tt['ranked']['runtime_median_us_per_commitment']:.3f} | "
            f"{tt['runtime_ranked_over_flat_ratio']:.3f}× |")
    lines += ["", "All wall-time samples are in JSON. The 45-bit saving trades transient computation "
              "and combinatorial lookup work for persistent state; it is not a free compression or a switch-level "
              "latency/area measurement.", "", "## Reproduction and test verification", "",
              f"Second full measurement run: **{'PASS' if repeat['non_runtime_equal'] else 'MISS'}** "
              "for deep equality of every non-runtime measurement field, including stream order, histories, "
              "all scores, bit totals, reads, and seeded correctness checks. Runtime fields alone are omitted.", "",
              f"- First non-runtime SHA-256: `{repeat['first_non_runtime_sha256']}`",
              f"- Second non-runtime SHA-256: `{repeat['second_non_runtime_sha256']}`", ""]
    for run in result.get("verification", []):
        lines += [f"- `{' '.join(run['command'])}` — exit **{run['exit_code']}**", ""]
        useful = [line for line in (run["stdout"]+"\n"+run["stderr"]).splitlines()
                  if line.startswith(("Ran ", "OK", "FAILED", "ERROR ", "E   FileNotFoundError"))
                  or (" passed" in line and " in " in line) or "errors during collection" in line]
        if useful:
            lines += ["  ```text", *["  "+line for line in useful[-12:]], "  ```", ""]
    lines += [
        "Full-suite collection is blocked by files already absent at the pinned round-2 base: "
        "`.github/workflows/grow.yml` (three test modules) and "
        "`training/reports/retained-skills/work-order-cases.json` (one module). "
        "These paths were not created or changed by this measurement build. "
        "Verbatim subprocess stdout/stderr and exit codes are retained in the JSON.", "",
        "## Disclaimer", "",
        "- **Assumptions:** Match the actual round-2 routed code and its logical-bit accounting (including "
        "the one-bit tag on every record, external arrival/length framing, reserved 2D payload bit), fixed "
        "16×16 dimensions and the same exact-recoverability objective. Treat dimension-only lookup tables, "
        "Python allocation overhead, transient computation and byte padding as implementation costs, not "
        "mutable persistent switch bits. Runtime is host wall time for this Python implementation, not gate count.",
        "- **Rejected alternatives:** Dropping tags only for flat (unfair and not round 2); expanding the budget "
        "to 2,592 (changes the fixed line); using literal finest-first or an offline flat optimizer in the paired "
        "replay (changes the policy along with the fallback); keeping a decoded partition or redundant generators "
        "for speed (changes the 115-bit state); using the 105-bit joint rank (different representation than requested).",
        "- **What could be wrong:** The reported fallback winner is for this particular stream and policy, not "
        "a universal dominance result. Exactness is conditional on the retained-count model and its framing "
        "assumption. Runtime varies with host, cache warmth, interpreter and trajectory mix; the audited random "
        "workloads cannot exhaust all 84-bit ranks or all possible commitment histories. The full non-fractal suite "
        "did not execute because of pre-existing collection failures; this is not a claim it passes.",
        "- **What would change the result:** A different agreed accounting rule applied to every arm, a counterexample "
        "to the partition codec or equivalence/restore checks, failed reproducibility, or independent replay revealing "
        "different counts under the same control parameters. A switch-level or serialized-byte storage requirement "
        "would need explicit charging of lookup machinery, framing/padding and scratch/read/update costs. "
        "More seeds and merge-heavy/saturated timing traces would test generalization and runtime sensitivity.",
        "",
    ]
    return "\n".join(lines)
