"""Round 6A: reproduce the auditor's codecs and separate allocation from encoding.

Scale numbering in the round-6 prompt is coarse to fine (0 = 16x16,
4 = pixels); the repository's *level* numbering is the reverse.
Logical record framing is external in both comparisons, as in round 2.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .round2_pyramid import (CountPyramid2D, FactoredParityPyramid, factored_bits,
                             parity_generators, pyramid2d_bits)
from .round2_sieve import (
    BUDGET, L, SCALES, STREAM_SEED, TAG_BITS, FlatCountArray, budgeted_stream,
    direct_count, exact_scale_count, flat_cost, generate_stream, optimal_flat,
    recover_query,
)


@dataclass(frozen=True)
class RawParity:
    """The auditor's canonical 31-bit payload, not the factored count pyramid."""

    payload: int
    size = L
    level = 0
    bits = 2 * L - 1

    @classmethod
    def from_grid(cls, grid):
        generators = parity_generators(grid)
        if generators is None:
            raise ValueError("parity sieve rejected grid")
        rows, cols = generators
        return cls(sum(bit << i for i, bit in enumerate(rows[1:] + cols)))

    def to_grid(self):
        rows = (0,) + tuple((self.payload >> i) & 1 for i in range(L - 1))
        cols = tuple((self.payload >> (L - 1 + j)) & 1 for j in range(L))
        return tuple(tuple(r ^ c for c in cols) for r in rows)

    def query(self, row, col, side):
        # All aligned block sums follow from the packed generators alone.
        return direct_count(self.to_grid(), row, col, side), self.bits


@dataclass(frozen=True)
class PackedScale3:
    """64 base-5 digits (2x2 counts) in one exact 149-bit register."""

    payload: int
    size = L
    level = 1
    bits = (5 ** ((L // 2) ** 2) - 1).bit_length()

    @classmethod
    def from_grid(cls, grid):
        payload = 0
        for i in reversed(range(0, L, 2)):
            for j in reversed(range(0, L, 2)):
                payload = 5 * payload + direct_count(grid, i, j, 2)
        return cls(payload)

    def counts(self):
        value, digits = self.payload, []
        for _ in range((L // 2) ** 2):
            value, digit = divmod(value, 5)
            digits.append(digit)
        assert value == 0
        return digits

    def query(self, row, col, side):
        if side < 2:
            raise ValueError("query finer than retained counts")
        counts = self.counts()
        n = L // 2
        return sum(counts[i * n + j]
                   for i in range(row // 2, (row + side) // 2)
                   for j in range(col // 2, (col + side) // 2)), self.bits


@dataclass(frozen=True)
class Option:
    mode: str
    level: int
    payload_bits: int
    header_bits: int
    exact_sides: tuple

    @property
    def scale(self):
        return 4 - self.level

    @property
    def bits(self):
        return self.payload_bits + self.header_bits

    @property
    def score(self):
        return len(self.exact_sides)

    @property
    def nominal_score(self):
        return self.scale + 1

    def with_header(self, header_bits):
        return type(self)(self.mode, self.level, self.payload_bits,
                          header_bits, self.exact_sides)


def verified_option(mode, state, grid, header_bits=TAG_BITS):
    """No nominal-level score assumed: check every identifiable count."""
    complete = []
    for side in SCALES:
        all_exact = True
        for i in range(0, L, side):
            for j in range(0, L, side):
                value, _ = recover_query(state, i, j, side)
                if value is None:
                    all_exact = False
                else:
                    assert value == direct_count(grid, i, j, side)
        if all_exact:
            complete.append(side)
    assert len(complete) == exact_scale_count(state)
    return Option(mode, state.level, state.bits, header_bits, tuple(complete))


def candidates(stream):
    """Encode/verify every choice used by the offline comparisons."""
    rows = []
    for label, grid in stream:
        flat = tuple(verified_option("flat", FlatCountArray.from_grid(grid, level), grid)
                     for level in range(5))
        packed = verified_option("base5", PackedScale3.from_grid(grid), grid)
        # The repo also implements a nonfactored 2-D count pyramid. Its
        # retained count grid contains the same information as a flat array,
        # at strictly greater cost. Verify DOMINANCE at every actual level
        # rather than treating omission from the offline DP as an assumption.
        pyramid = CountPyramid2D.from_grid(grid)
        for point in flat:
            p = verified_option("2d", pyramid, grid)
            assert p.level == point.level and p.exact_sides == point.exact_sides
            assert p.bits > point.bits
            if pyramid.level < 4:
                pyramid = pyramid.coarsen()
        factored, raw = [], None
        sieve = parity_generators(grid)
        assert (sieve is not None) == (label == "parity")
        if sieve is not None:
            raw_state = RawParity.from_grid(grid)
            assert raw_state.to_grid() == grid
            raw = verified_option("raw_parity", raw_state, grid)
            state = FactoredParityPyramid.from_grid(grid)
            assert state.to_grid() == grid
            for level in range(5):
                factored.append(verified_option("factored", state, grid))
                if level < 4:
                    state = state.coarsen()
        rows.append({"flat": flat, "base5": packed,
                     "raw_parity": raw, "factored": tuple(factored)})
    return rows


def choice_rows(rows, *, flat_header, parity_mode=None, parity_header=1, packed=False):
    options = []
    for row in rows:
        flat = list(row["flat"])
        if packed:
            flat[1] = row["base5"]
        points = [option.with_header(flat_header) for option in flat]
        if parity_mode == "raw_parity" and row["raw_parity"] is not None:
            points.append(row["raw_parity"].with_header(parity_header))
        elif parity_mode == "factored":
            points.extend(option.with_header(parity_header) for option in row["factored"])
        options.append(tuple(sorted(points, key=lambda p: (p.level, p.mode))))
    return options


def optimal(choices, budget):
    """Exact multiple-choice DP: minimum cost for each attainable total score.

    A more expensive partial allocation at the same score can never improve
    a continuation, because later choices are additive and independent.
    Tie by earlier finer level (then mode), matching round 2 for all-flat.
    """
    dp = {0: (0, ())}
    choices = [tuple(row) for row in choices]
    for options in choices:
        next_dp = {}
        for score, (bits, path) in dp.items():
            for j, option in enumerate(options):
                new_bits = bits + option.bits
                if new_bits > budget:
                    continue
                new_score = score + option.score
                entry = new_bits, path + (j,)
                if new_score not in next_dp or entry < next_dp[new_score]:
                    next_dp[new_score] = entry
        dp = next_dp
    if not dp:
        raise ValueError("budget too small to retain every pattern")
    score = max(dp)
    bits, path = dp[score]
    selected = [row[j] for row, j in zip(choices, path)]
    assert sum(p.bits for p in selected) == bits
    assert sum(p.score for p in selected) == score
    return selected


def allocation_record(indexed_stream, selected, budget):
    allocation = []
    for (i, (label, _)), option in zip(indexed_stream, selected):
        allocation.append({
            "index": i, "family": label, "mode": option.mode,
            "scale": option.scale, "repo_level": option.level,
            "payload_bits": option.payload_bits, "header_bits": option.header_bits,
            "bits": option.bits, "exact_sides": list(option.exact_sides),
            "exact_scales": option.score, "nominal_scales": option.nominal_score,
        })
    assert len(allocation) == len(indexed_stream) == len(selected)
    cost = sum(row["bits"] for row in allocation)
    score = sum(row["exact_scales"] for row in allocation)
    return {
        "budget_bits": budget, "bits": cost, "headroom_bits": budget - cost,
        "payload_bits": sum(row["payload_bits"] for row in allocation),
        "header_bits": sum(row["header_bits"] for row in allocation),
        "feasible": cost <= budget,
        "score": score, "possible_scales": len(allocation) * 5,
        "parity_score": sum(r["exact_scales"] for r in allocation if r["family"] == "parity"),
        "clumped_score": sum(r["exact_scales"] for r in allocation if r["family"] == "clumped"),
        "parity_bits": sum(r["bits"] for r in allocation if r["family"] == "parity"),
        "clumped_bits": sum(r["bits"] for r in allocation if r["family"] == "clumped"),
        "saturation_bonus_scales": sum(r["exact_scales"] - r["nominal_scales"] for r in allocation),
        "histogram": dict(sorted(Counter(
            f"{r['family']}/{r['mode']}/scale_{r['scale']}" for r in allocation
        ).items())),
        "allocation": allocation,
    }


def static_allocation(rows, *, flat_header, parity_mode, parity_header):
    """First four clumped arrivals raw; other 12 at scale 2.

    All clumped patterns have the same whole-scale score at a given flat
    level on this stream, so which four are raw does not affect totals.
    """
    selected, clumped = [], 0
    for row in rows:
        if row["raw_parity"] is not None:
            point = row["raw_parity"] if parity_mode == "raw_parity" else row["factored"][0]
            selected.append(point.with_header(parity_header))
        else:
            selected.append(row["flat"][0 if clumped < 4 else 2].with_header(flat_header))
            clumped += 1
    assert clumped == 16
    return selected


def cross_price(record, candidate_rows):
    """Re-encode the same requested retention point under each named format.

    This is a fixed allocation, not a new DP. The repo has no base-5 mode;
    transcode to its fixed-width count array there. The auditor does not
    specify a truncated factored parity codec, so mark it undefined if any
    such level is ever selected. A separate tag-only ledger distinguishes
    pure accounting changes from changes to the representation.
    """
    budget = record["budget_bits"]
    ledger = {}
    for name, flat_header, parity_header, parity_mode, packed in (
        ("auditor_literal", 3, 1, "raw_parity", False),
        ("auditor_uniform_header", 3, 3, "raw_parity", False),
        ("auditor_packed", 3, 1, "raw_parity", True),
        ("repo_actual", TAG_BITS, TAG_BITS, "factored", False),
        ("repo_tag_same_codec", TAG_BITS, TAG_BITS, None, None),
    ):
        selected = []
        for item in record["allocation"]:
            row = candidate_rows[item["index"]]
            level, mode = item["repo_level"], item["mode"]
            if mode in ("factored", "raw_parity"):
                target = parity_mode or mode
                if target == "raw_parity" and level != 0:
                    break
                option = row["raw_parity"] if target == "raw_parity" else row["factored"][level]
                selected.append(option.with_header(parity_header))
            else:
                use_packed = level == 1 and (packed if packed is not None else mode == "base5")
                option = row["base5"] if use_packed else row["flat"][level]
                selected.append(option.with_header(flat_header))
        else:
            bits, score = sum(p.bits for p in selected), sum(p.score for p in selected)
            ledger[name] = {
                "defined": True, "bits": bits, "feasible": bits <= budget,
                "headroom_bits": budget - bits, "payload_bits": sum(p.payload_bits for p in selected),
                "header_bits": sum(p.header_bits for p in selected),
                "score": score,
                "parity_score": sum(p.score for item, p in zip(record["allocation"], selected)
                                    if item["family"] == "parity"),
                "clumped_score": sum(p.score for item, p in zip(record["allocation"], selected)
                                     if item["family"] == "clumped"),
            }
            continue
        ledger[name] = {"defined": False,
                        "reason": "auditor specifies no truncated factored parity point"}
    return ledger


def run_part_a():
    stream = generate_stream(STREAM_SEED)
    indexed = list(enumerate(stream))
    rows = candidates(stream)
    clumped_indexed = [item for item in indexed if item[1][0] == "clumped"]
    clumped_rows = [rows[i] for i, _ in clumped_indexed]
    models = {}

    def add_static(name, flat_header, parity_mode, parity_header):
        models[name] = allocation_record(indexed, static_allocation(
            rows, flat_header=flat_header, parity_mode=parity_mode,
            parity_header=parity_header), BUDGET)

    def add_dp(name, *, subset=False, budget=BUDGET, flat_header, parity_mode=None,
               parity_header=1, packed=False):
        r, idx = (clumped_rows, clumped_indexed) if subset else (rows, indexed)
        choices = choice_rows(r, flat_header=flat_header, parity_mode=parity_mode,
                              parity_header=parity_header, packed=packed)
        models[name] = allocation_record(idx, optimal(choices, budget), budget)

    # Literal 32-bit parity charge already includes its single tag; the
    # auditor's extra 3-bit header is applied to each flat clumped record.
    # A uniform 3-bit tag interpretation is measured separately.
    add_static("auditor_static", 3, "raw_parity", 1)
    add_static("auditor_static_uniform_header", 3, "raw_parity", 3)
    add_static("auditor_static_additional_header", 3, "raw_parity", 4)
    add_static("auditor_codec_repo_tag_static", 1, "raw_parity", 1)
    add_static("repo_static", TAG_BITS, "factored", TAG_BITS)

    add_dp("auditor_clumped", subset=True, budget=2048, flat_header=3)
    add_dp("repo_clumped", subset=True, budget=2048, flat_header=TAG_BITS)
    add_dp("auditor_clumped_packed", subset=True, budget=2048, flat_header=3, packed=True)
    add_dp("repo_clumped_packed_hypothetical", subset=True, budget=2048,
           flat_header=TAG_BITS, packed=True)
    add_dp("repo_clumped_actual_parity_remainder", subset=True,
           budget=BUDGET - 16 * (factored_bits(L, 0) + TAG_BITS),
           flat_header=TAG_BITS)

    add_dp("auditor_mixed", flat_header=3, parity_mode="raw_parity")
    add_dp("auditor_mixed_packed", flat_header=3, parity_mode="raw_parity", packed=True)
    add_dp("auditor_uniform_header", flat_header=3, parity_mode="raw_parity", parity_header=3)
    add_dp("auditor_uniform_header_packed", flat_header=3, parity_mode="raw_parity",
           parity_header=3, packed=True)
    add_dp("auditor_additional_header", flat_header=3, parity_mode="raw_parity", parity_header=4)
    add_dp("auditor_additional_header_packed", flat_header=3, parity_mode="raw_parity",
           parity_header=4, packed=True)
    add_dp("auditor_codec_repo_tag_mixed", flat_header=TAG_BITS, parity_mode="raw_parity")
    add_dp("auditor_codec_repo_tag_mixed_packed", flat_header=TAG_BITS,
           parity_mode="raw_parity", packed=True)
    add_dp("repo_mixed", flat_header=TAG_BITS, parity_mode="factored", parity_header=TAG_BITS)
    add_dp("repo_mixed_packed_hypothetical", flat_header=TAG_BITS, parity_mode="factored",
           parity_header=TAG_BITS, packed=True)
    add_dp("repo_flat", flat_header=TAG_BITS)
    add_dp("auditor_flat", flat_header=3)
    add_dp("auditor_flat_packed", flat_header=3, packed=True)

    # Independent check against the historical round-2 pure-flat DP.
    for name, idx, budget in (("repo_clumped", clumped_indexed, 2048),
                              ("repo_flat", indexed, BUDGET)):
        historical = optimal_flat([item for _, item in idx], budget)
        assert [p.level for p in historical] == [r["repo_level"] for r in models[name]["allocation"]]
        assert models[name]["bits"] == sum(p.bits + TAG_BITS for p in historical)
    states, peak, admission_bits, _ = budgeted_stream(stream, routed=True, fallback=FlatCountArray)
    selected = [verified_option("factored" if isinstance(state, FactoredParityPyramid)
                                else "flat", state, grid)
                for (_, grid), state in zip(stream, states)]
    models["repo_routed_greedy"] = allocation_record(indexed, selected, BUDGET)
    models["repo_routed_greedy"]["peak_bits"] = peak
    assert max(admission_bits) <= BUDGET

    for model in models.values():
        model["same_retention_cross_prices"] = cross_price(model, rows)

    steps = []
    for source, target, effect, fixed_allocation_bits_delta in (
        ("auditor_static", "auditor_codec_repo_tag_mixed",
         "3-bit to 1-bit flat header (16 clumped records); keep 31-bit raw parity codec",
         models["auditor_codec_repo_tag_static"]["bits"] - models["auditor_static"]["bits"]),
        ("auditor_codec_repo_tag_mixed", "repo_mixed",
         "replace compact raw parity generators with repo factored count pyramid; reoptimize",
         models["repo_static"]["bits"] - models["auditor_codec_repo_tag_static"]["bits"]),
        ("repo_mixed", "repo_flat",
         "remove all sieve/factored options to compare to round-2 pure-flat oracle; reoptimize",
         16 * (flat_cost(L, 0) - factored_bits(L, 0))),
    ):
        steps.append({
            "from": source, "to": target, "effect": effect,
            "fixed_allocation_bits_delta": fixed_allocation_bits_delta,
            "score_delta": models[target]["score"] - models[source]["score"],
        })
    gap = models["auditor_static"]["score"] - models["repo_flat"]["score"]
    bridge_delta = sum(step["score_delta"] for step in steps)
    return {
        "passed": (
            models["auditor_static"]["feasible"]
            and models["auditor_static"]["score"] == 136
            and models["auditor_mixed"]["score"] == models["auditor_static"]["score"]
            and models["auditor_mixed_packed"]["score"] == 138
            and models["repo_flat"]["score"] == 95
            and models["repo_flat"]["clumped_score"] == 47
            and all(p.score == p.nominal_score
                    for row in rows for p in (*row["flat"], row["base5"]))
            and bridge_delta == -gap
        ),
        "configuration": {
            "size": L, "stream_seed": STREAM_SEED, "budget_bits": BUDGET,
            "stream_order": [label for label, _ in stream],
            "scale_sides_coarse_to_fine": list(reversed(SCALES)),
            "flat_payload_costs": [flat_cost(L, level) for level in range(4, -1, -1)],
            "packed_scale3_payload_bits": PackedScale3.bits,
            "raw_parity_payload_bits": RawParity.bits,
            "repo_factored_payload_costs": [factored_bits(L, level) for level in range(4, -1, -1)],
            "repo_pyramid2d_payload_costs": [pyramid2d_bits(L, level) for level in range(4, -1, -1)],
            "repo_pyramid2d_dominated_by_flat": True,
            "repo_flat_header_bits": TAG_BITS,
            "auditor_flat_header_bits": 3,
            "auditor_parity_total_bits": 32,
            "auditor_uniform_header_parity_total_bits": 34,
            "auditor_additional_header_parity_total_bits": 35,
            "static_raw_clumped_ids": [i for i, _ in clumped_indexed[:4]],
            "clumped_budget_bits": 2048,
            "repo_actual_parity_remainder_bits": BUDGET - 16 * (factored_bits(L, 0) + TAG_BITS),
            "all_candidates_recoverable_counts_verified": True,
            "flat_extra_scales_over_nominal": sum(p.score - p.nominal_score
                                                for row in rows for p in row["flat"]),
            "base5_extra_scales_over_nominal": sum(row["base5"].score - row["base5"].nominal_score
                                                 for row in rows),
            "dp_tie_break": "minimum bits, then older finer levels, then mode name",
        },
        "models": models,
        "score_bridge": {
            "steps": steps, "auditor_to_repo_flat_gap": gap,
            "auditor_to_repo_mixed_gap": models["auditor_static"]["score"] - models["repo_mixed"]["score"],
            "signed_explained_delta": bridge_delta,
            "unexplained_scales": gap + bridge_delta,
        },
    }
