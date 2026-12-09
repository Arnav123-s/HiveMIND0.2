"""Part A: measure the unchanged round-6 store on larger standard streams."""
from __future__ import annotations

from random import Random

from . import round2_sieve as repo
from . import round6_part_b as round6
from . import round7_codec as codec


SIZES = (32, 64)
STANDARD_SEED = repo.STREAM_SEED
STANDARD_BUDGET = round6.BUDGET


def scaled_standard_stream(size: int, seed: int = STANDARD_SEED):
    """Replay round-2 label order and draw calls, passing the new grid size.

    This draws fresh rectangles and parity generators at the requested size;
    it does not upsample 16x16 pixels or fit the stream to the storage budget.
    """
    if size not in (16, *SIZES):
        raise ValueError("expected standard stream size 16, 32 or 64")
    rng = Random(seed)
    labels = ["parity"] * 16 + ["clumped"] * 16
    rng.shuffle(labels)
    return [
        (label, (repo.parity_grid if label == "parity" else repo.clumped_grid)(rng, size))
        for label in labels
    ]


def budget_for_size(size: int) -> int:
    if size not in (16, *SIZES):
        raise ValueError("expected standard stream size 16, 32 or 64")
    return STANDARD_BUDGET * (size // 16) ** 2


def _match_reference(actual, reference) -> bool:
    """Match each inherited field, permitting only additional metadata."""
    if isinstance(reference, dict):
        return isinstance(actual, dict) and all(
            key in actual and _match_reference(actual[key], value)
            for key, value in reference.items()
        )
    if isinstance(reference, (list, tuple)):
        return isinstance(actual, (list, tuple)) and len(actual) == len(reference) and all(
            _match_reference(a, r) for a, r in zip(actual, reference)
        )
    return actual == reference


def verify_baseline() -> dict:
    """Fail hard if the generalized codec changes the pinned 16x16 experiment."""
    stream = scaled_standard_stream(16)
    if stream != repo.generate_stream(STANDARD_SEED):
        raise AssertionError("scaled generator changed the 16x16 standard stream")
    expected = round6._measure(stream, STANDARD_SEED)
    actual = codec.measure_stream(stream, 16, budget_for_size(16))
    reference = {key: value for key, value in expected.items() if key != "seed"}
    if not _match_reference(actual, reference):
        raise AssertionError("generalized round-7 codec changed a round-6 measurement field")
    if (expected["exact_pattern_scales"], expected["total_bits"], expected["mean_D_clumped"]) != (
        160, 1484, 85 / 16
    ):
        raise AssertionError("pinned round-6 baseline was not reproduced")
    return {
        "stream_identical": True,
        "round6_match": True,
        "round6_exact_pattern_scales": expected["exact_pattern_scales"],
        "round6_total_pattern_scales": expected["total_pattern_scales"],
        "round6_total_bits": expected["total_bits"],
        "round6_mean_D_clumped": expected["mean_D_clumped"],
        "round6_round_trip_exact": expected["round_trip_exact"],
        "round6_round_trip_candidates": expected["round_trip_candidates"],
        "budget_bits": expected["budget_bits"],
        "unused_bits": expected["unused_bits"],
        "fraction_used": expected["total_bits"] / expected["budget_bits"],
        "compared_fields": sorted(reference),
        "comparison": "All inherited round-6 standard fields, including every allocated and candidate option, compared against a fresh pinned round-6 run.",
    }


def run_part_a() -> dict:
    baseline = verify_baseline()
    sizes = {}
    for size in SIZES:
        budget = budget_for_size(size)
        measured = codec.measure_stream(scaled_standard_stream(size), size, budget)
        scales = [size >> i for i in range(size.bit_length())]
        if measured["scale_count"] != len(scales):
            raise AssertionError("measurement does not enumerate all dyadic scales")
        if measured["total_pattern_scales"] != 32 * len(scales):
            raise AssertionError("incorrect total scale count")
        if measured["round_trip_exact"] != 32 or measured["round_trip_candidates"] != 32:
            raise AssertionError("missing or inexact plaquette verification")
        encoded_bits = sum(row["plaquette_bits"] for row in measured["allocation"])
        sizes[str(size)] = {
            **measured,
            "seed": STANDARD_SEED,
            "scale_sides_coarse_to_fine": scales,
            "fraction_used": measured["total_bits"] / budget,
            "plaquette_only_bits": encoded_bits,
            "plaquette_only_unused_bits": budget - encoded_bits,
            "all_plaquette_fit": encoded_bits <= budget,
        }
    return {
        "stream_seed": STANDARD_SEED,
        "generator": {
            "arrival_order": "Shuffle 16 parity and 16 clumped labels once using the round-2 seed; consume draws for each label in arrival order, exactly as round 6.",
            "parity": "Draw N-1 independent row generator bits (first row bit fixed to 0) and N independent column generator bits; X_ij = r_i XOR c_j.",
            "clumped": "Draw 1..3 rectangles, uniformly drawing two distinct boundary coordinates per axis from 0..N inclusive, and fill their union with ones; zeros elsewhere. This is the unchanged round-2 clumped generator, sampled directly at N, not resized pixels.",
            "budget": "2560 * (N/16)^2 = 10*N^2 bits for the entire 32-pattern stream (5/16 bit per pattern-cell).",
        },
        "baseline_16": baseline,
        "sizes": sizes,
    }
