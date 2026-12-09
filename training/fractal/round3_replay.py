"""Round 3: change only the representation of the routed non-parity fallback."""

from .round2_sieve import (
    BUDGET,
    L,
    SCALES,
    STREAM_SEED,
    TAG_BITS,
    CountPyramid2D,
    FlatCountArray,
    budgeted_stream,
    generate_stream,
    measure,
)


def run() -> dict:
    """Replay the same stream and shared admission function with two fallbacks.

    The flat fallback is streamed, not optimized with the offline oracle.
    Both arms start each arriving pattern at full resolution and coarsen
    packed resident or incoming payloads without recovering the source grid.
    """
    stream = generate_stream(STREAM_SEED)
    pyramid, pyramid_reads = measure(
        stream, *budgeted_stream(stream, routed=True, budget=BUDGET)
    )
    flat, flat_reads = measure(
        stream, *budgeted_stream(
            stream, routed=True, budget=BUDGET, fallback=FlatCountArray
        )
    )
    baseline = pyramid["clumped_exact_pattern_scales"]
    f = flat["clumped_exact_pattern_scales"]
    return {
        "configuration": {
            "size": L,
            "stream_seed": STREAM_SEED,
            "stream_order": [label for label, _ in stream],
            "budget_bits": BUDGET,
            "mode_tag_bits": TAG_BITS,
            "scales": list(SCALES),
            "sieve": "round2_pyramid.parity_generators",
            "parity_representation": "FactoredParityPyramid",
            "pyramid_fallback": CountPyramid2D.__name__,
            "flat_fallback": FlatCountArray.__name__,
            "coarsening_policy": (
                "minimize exact whole scales lost / bits freed, using Fraction; "
                "tie by oldest arrival, including the pending arrival"
            ),
            "read_definition": (
                "round2_sieve.measure: cold independently exact aligned queries, "
                "field widths actually accessed plus one mode tag"
            ),
        },
        "pyramid": {"scores": pyramid, "reads": pyramid_reads},
        "flat": {"scores": flat, "reads": flat_reads},
        "clumped_scales_F": f,
        "clumped_delta_scales": f - baseline,
        "flat_minus_pyramid_clumped_percentage_points": 5 * (f - baseline) / 4,
        "flat_minus_pyramid_overall_percentage_points": 5 * (f - baseline) / 8,
        "verdict": "flat wins" if f > baseline else "pyramid wins" if f < baseline else "tie",
    }
