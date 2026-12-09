"""Audit the round-2 mixed-level flat oracle at its unchanged budget.

The disputed uniform assignment is built from actual round-2 packed flat
states, scored by the round-2 verifier, and priced by the same charge()
function used by both streaming machines and the offline flat oracle.
"""

from . import round2_sieve as r2


def run() -> dict:
    stream = r2.generate_stream()
    uniform = [r2.FlatCountArray.from_grid(grid, level=2) for _, grid in stream]
    payload_bits = sum(state.bits for state in uniform)
    charged_bits = sum(map(r2.charge, uniform))
    uniform_score, uniform_reads = r2.measure(stream, uniform, charged_bits)

    # Fresh recomputation using exactly the original accounting,
    # including mode tags even for the single-mode flat and pure machines.
    routed, routed_reads = r2.measure(stream, *r2.budgeted_stream(stream, routed=True))
    pure, pure_reads = r2.measure(stream, *r2.budgeted_stream(stream, routed=False))
    optimal = r2.optimal_flat(stream)
    flat, flat_reads = r2.measure(stream, optimal, sum(map(r2.charge, optimal)))
    machines = {"routed": routed, "optimal_flat": flat, "pure_2d": pure}
    assert all(m["peak_resident_bits"] <= r2.BUDGET for m in machines.values())

    return {
        "configuration": {
            "size": r2.L,
            "patterns": len(stream),
            "scales": list(r2.SCALES),
            "stream_seed": r2.STREAM_SEED,
            "stream_order": [label for label, _ in stream],
            "budget_bits": r2.BUDGET,
            "mode_tag_bits": r2.TAG_BITS,
            "charge_rule": "training/fractal/round2_sieve.py: charge(state) = state.bits + TAG_BITS",
            "oracle_budget_rule": "new_bits = bits + charge(state); skip if new_bits > budget",
        },
        "uniform_4x4": {
            "counts_per_pattern": (r2.L // 4) ** 2,
            "bits_per_count": (4 * 4).bit_length(),
            "payload_bits_per_pattern": uniform[0].bits,
            "charged_bits_per_pattern": r2.charge(uniform[0]),
            "payload_bits": payload_bits,
            "tag_bits": charged_bits - payload_bits,
            "charged_bits": charged_bits,
            "bits_over_budget": max(0, charged_bits - r2.BUDGET),
            "fits_budget": charged_bits <= r2.BUDGET,
            "exact_pattern_scales": uniform_score["exact_pattern_scales"],
            "clumped_exact_pattern_scales": uniform_score["clumped_exact_pattern_scales"],
            "measurement": uniform_score,
            "reads": uniform_reads,
        },
        "machines": machines,
        "reads": {"routed": routed_reads, "optimal_flat": flat_reads, "pure_2d": pure_reads},
        "clumped_margin_points": routed["clumped_percent"] - pure["clumped_percent"],
        "fixed_audit_line_met": (
            flat["exact_pattern_scales"] >= 96 or charged_bits > r2.BUDGET
        ),
    }
