"""Round 5 Part B: exact read-aware planning in the unchanged routed store.

An admission's five scale-count reads per pattern have equal weight.
A scale is readable iff *all* aligned counts at that scale are identifiable
from the retained payload (the round-2 scoring rule). The planner can see
only current packed states and the incoming packed state, not future grids
or detail that earlier admissions forgot.
"""

from __future__ import annotations

from collections import defaultdict

from . import round2_sieve as r2


def exact_admission(states, budget: int) -> tuple[int, int, tuple[int, ...]]:
    """Return (max readable scales, charged bits, target levels).

    Enumerate only legal descendants of each supplied state by coarsening.
    Dynamic programming (multiple-choice knapsack) keeps for each achievable
    charged bit count the highest total number of exact scales and, on a tie,
    the lexicographically largest tuple of levels (coarsen older first).
    Choose the highest score under budget, then retain the most bits, then
    use the age tie-break. Keeping more bits at equal score avoids discarding
    unnecessary payload: stopping early on the chosen schedule cannot give
    a better or equally good feasible score, since it would keep more bits.

    At most budget + 1 DP entries and five choices per state make the fixed
    32-pattern, 2560-bit instance small enough for exact search. This is an
    exact optimum for the *current admission*, not an offline stream oracle.
    """
    dp = {0: (0, ())}
    for state in states:
        options = []
        while True:
            options.append((r2.charge(state), r2.exact_scale_count(state), state.level))
            if (1 << state.level) == state.size:
                break
            state = state.coarsen()

        next_dp = {}
        for bits, (score, levels) in dp.items():
            for charge, value, level in options:
                cost = bits + charge
                if cost > budget:
                    continue
                candidate = score + value, levels + (level,)
                previous = next_dp.get(cost)
                if previous is None or candidate > previous:
                    next_dp[cost] = candidate
        dp = next_dp
        if not dp:
            raise ValueError("budget too small to retain every pattern")
    return max((score, bits, levels) for bits, (score, levels) in dp.items())


def _summary(scores, reads):
    return {
        "exact_pattern_scales": scores["exact_pattern_scales"],
        "clumped_exact_pattern_scales": scores["clumped_exact_pattern_scales"],
        "total_bits": scores["total_bits"],
        "mean_bits_per_query": reads["mean_bits_per_query"],
    }


def _replay_plans(scores, checks, stream_length):
    """Check per-admission score/charge predictions against actual transitions.

    The full arrival always adds five exact scales; one-level coarsenings
    subtract the exact losses independently computed by the unchanged loop.
    Check the planned totals, and record every admission (including those
    that did not require any forgetting).
    """
    moves = defaultdict(list)
    for step in scores["coarsenings"]:
        moves[step["arrival"]].append(step)
        assert step["bits_freed"] > 0 and step["loss"] >= 0
        assert step["resident_bits_after"] <= r2.BUDGET

    exact = 0
    bits = 0
    admissions = []
    # The initial charge of every input is inferable from the retained
    # representation's mode (which the scorer records independently).
    for index, entry in enumerate(scores["allocation"]):
        assert index == entry["index"]
        if entry["mode"] == "factored":
            initial_bits = r2.charge(r2.FactoredParityPyramid(r2.L, 0, 0))
        else:
            assert entry["mode"] == "flat"
            initial_bits = r2.charge(r2.FlatCountArray(r2.L, 0, 0))
        exact += len(r2.SCALES)
        bits += initial_bits
        before_exact, before_bits = exact, bits
        for step in moves[index]:
            exact -= step["loss"]
            bits -= step["bits_freed"]
        assert bits == scores["admission_bits"][index] <= r2.BUDGET
        planned = checks.get(index)
        if planned is not None:
            assert before_bits > r2.BUDGET
            assert (before_exact, before_bits) == (
                planned["before_exact_pattern_scales"], planned["before_bits"]
            )
            assert (exact, bits) == (
                planned["planned_exact_pattern_scales"], planned["planned_bits"]
            )
        else:
            assert before_bits <= r2.BUDGET
            assert not moves[index]
        admissions.append({
            "arrival": index,
            "exact_pattern_scales": exact,
            "charged_bits": bits,
            "target_plan": planned,
        })

    assert len(admissions) == stream_length
    assert exact == scores["exact_pattern_scales"]
    assert bits == scores["total_bits"]
    return admissions


def run() -> dict:
    stream = r2.generate_stream(r2.STREAM_SEED)
    greedy_scores, greedy_reads = r2.measure(
        stream, *r2.budgeted_stream(stream, routed=True, budget=r2.BUDGET,
                                    fallback=r2.FlatCountArray)
    )

    checks = {}

    def plan_levels(states, budget):
        exact, bits, levels = exact_admission(states, budget)
        arrival = len(states) - 1
        checks[arrival] = {
            "before_exact_pattern_scales": sum(map(r2.exact_scale_count, states)),
            "before_bits": sum(map(r2.charge, states)),
            "before_levels": [state.level for state in states],
            "planned_exact_pattern_scales": exact,
            "planned_bits": bits,
            "target_levels": list(levels),
        }
        return levels

    planner_scores, planner_reads = r2.measure(
        stream, *r2.budgeted_stream(stream, routed=True, budget=r2.BUDGET,
                                    fallback=r2.FlatCountArray, plan_levels=plan_levels)
    )
    admissions = _replay_plans(planner_scores, checks, len(stream))
    requested = {
        "exact_pattern_scales": 131,
        "clumped_exact_pattern_scales": 49,
        "total_bits": 2512,
        "mean_bits_per_query": 7.55,
    }
    greedy = _summary(greedy_scores, greedy_reads)
    planner = _summary(planner_scores, planner_reads)
    matches = {
        key: (round(greedy[key], 2) == value if key == "mean_bits_per_query"
              else greedy[key] == value)
        for key, value in requested.items()
    }
    delta = {key: planner[key] - greedy[key] for key in greedy}

    return {
        "configuration": {
            "size": r2.L,
            "patterns": len(stream),
            "stream_seed": r2.STREAM_SEED,
            "stream_order": [label for label, _ in stream],
            "budget_bits": r2.BUDGET,
            "mode_tag_bits": r2.TAG_BITS,
            "scales": list(r2.SCALES),
            "sieve": "round2_pyramid.parity_generators",
            "parity_representation": "FactoredParityPyramid",
            "flat_fallback": r2.FlatCountArray.__name__,
            "read_weights": [1] * len(r2.SCALES),
            "read_weight_assumption": "Uniform: every pattern's five scale-count reads have equal weight.",
            "planner": "Exact current-admission multiple-choice knapsack dynamic programming",
            "planner_scope": "No lookahead or recovery of previously forgotten detail; only reachable coarsenings of resident plus pending state.",
            "planner_tie_break": "Maximize exact scales under the hard cap, then maximize charged bits to avoid unnecessary coarsening, then coarsen oldest first.",
            "greedy_policy": "Minimize exact scales lost per bit freed, ties by oldest arrival.",
            "read_cost_definition": "Unchanged round2_sieve.measure: mean bits over individually exact, cold aligned count queries, including one mode tag per query.",
            "accounting": "Unchanged round2_sieve.charge and streaming resident cap; temporary planning alternatives and computation remain outside logical retained payload.",
        },
        "requested_greedy": requested,
        "greedy": {"scores": greedy_scores, "reads": greedy_reads},
        "planner": {"scores": planner_scores, "reads": planner_reads,
                    "admission_checks": admissions},
        "baseline_matches": matches,
        "delta_vs_greedy": delta,
        "verdict": (
            "planner scores below greedy" if delta["exact_pattern_scales"] < 0
            else "planner scores above greedy" if delta["exact_pattern_scales"] > 0
            else "planner ties greedy"
        ),
    }
