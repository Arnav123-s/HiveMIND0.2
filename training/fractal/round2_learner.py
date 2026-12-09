"""Round 2C: the same parity commitments, with packed witness generators.

The round-1 forest tracks relative parity, not a chosen complete grid. Here a
canonical complete witness is part of the state: every component's minimum
vertex has value zero, and all other values are its parity potentials. The
row-zero gauge is therefore always zero. We store the forest as a star (one
root label per vertex), with potentials obtained from the witness rather than
a duplicate edge-potential array. A union can relabel and flip an entire old
component; this is at most 32 vertices and needs no persistent ranks or sizes.

The two arms use identical commitment structure and transition logic. Only
the witness encoding changes: 31 flat bits versus 57 count-pyramid bits.
Neither arm stores raw commitments, a second copy of the witness, a cached
decoded forest, or a counter. A single integer holds all persistent fields.
Widths are fixed by the 16x16 machine, not by the number of nonzero bits in
an integer or by CPython object memory.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import accumulate
from math import comb
from random import Random

from .parity import ParityLearner
from .round2_pyramid import FactoredParityPyramid


L = 16
VERTICES = 2 * L
# The smallest vertex in a component labels that component. Consequently
# root(v) is in 0..v, including v itself (an isolated variable).
ROOT_WIDTHS = tuple(v.bit_length() for v in range(VERTICES))
ROOT_OFFSETS = (0,) + tuple(accumulate(ROOT_WIDTHS[:-1]))
COMMITMENT_BITS = sum(ROOT_WIDTHS)
COMMITMENT_MASK = (1 << COMMITMENT_BITS) - 1
INITIAL_ROOTS = sum(v << ROOT_OFFSETS[v] for v in range(VERTICES))

COMMITMENT_SEED = 2026121203
RECTANGLE_SEED = 2026121204
COMMITMENT_COUNT = 100_000
RECTANGLE_STATES = 1_000
RECTANGLES_PER_STATE = 10
CLAIM_BITS = 131


class _PackedParityLearner:
    """Canonical weighted union-find with implicit potentials and packed state."""

    __slots__ = ("_payload",)
    GENERATOR_BITS: int

    def __init__(self):
        self._payload = INITIAL_ROOTS | (
            self._encode_generators((0,) * VERTICES) << COMMITMENT_BITS
        )

    @property
    def payload(self) -> int:
        """Fixed-width packed state, including the entire commitment structure."""
        return self._payload

    @property
    def persistent_bits(self) -> int:
        return COMMITMENT_BITS + self.GENERATOR_BITS

    @property
    def _generator_payload(self) -> int:
        return self._payload >> COMMITMENT_BITS

    @staticmethod
    def _encode_generators(values: tuple[int, ...]) -> int:
        raise NotImplementedError

    def generators(self) -> tuple[int, ...]:
        """Decode a *transient* vector in vertex order, including the gauge bit."""
        raise NotImplementedError

    def _root(self, v: int) -> int:
        return (
            self._payload >> ROOT_OFFSETS[v]
        ) & ((1 << ROOT_WIDTHS[v]) - 1)

    def _cell_value(self, i: int, j: int) -> int:
        raise NotImplementedError

    @staticmethod
    def _validate_cell(i: int, j: int) -> None:
        if not (
            isinstance(i, int) and isinstance(j, int) and 0 <= i < L and 0 <= j < L
        ):
            raise IndexError((i, j))

    def accept(self, i: int, j: int, y: int) -> bool:
        self._validate_cell(i, j)
        if not isinstance(y, int) or y not in (0, 1):
            raise ValueError("commitment value must be 0 or 1")

        a, b = self._root(i), self._root(L + j)
        if a == b:
            # A cycle tests a previously determined relative parity. This read
            # changes neither state field, even when the commitment is wrong.
            return self._cell_value(i, j) == y

        values = list(self.generators())
        flip = y ^ values[i] ^ values[L + j]
        keep, move = min(a, b), max(a, b)
        connectivity = self._payload & COMMITMENT_MASK
        for v in range(VERTICES):
            if self._root(v) == move:
                # Union: every variable of move is reparented to keep. Flipping
                # the whole old component changes no parity within that component.
                connectivity &= ~(((1 << ROOT_WIDTHS[v]) - 1) << ROOT_OFFSETS[v])
                connectivity |= keep << ROOT_OFFSETS[v]
                values[v] ^= flip

        # The representative of the merged component remains the minimum
        # vertex and has bit zero. In particular row zero is never flipped.
        self._payload = connectivity | (
            self._encode_generators(tuple(values)) << COMMITMENT_BITS
        )
        return True

    def forced(self, i: int, j: int) -> int | None:
        self._validate_cell(i, j)
        return self._cell_value(i, j) if self._root(i) == self._root(L + j) else None

    def encode(self) -> tuple[int, ...]:
        """Round-1 canonical logical code, reconstructed from the packed state."""
        values = self.generators()
        return tuple(2 * self._root(v) + values[v] for v in range(VERTICES))

    def rectangle_count(self, row: int, col: int, height: int, width: int) -> int:
        """Count ones in the canonical witness, not all possible completions."""
        raise NotImplementedError

    @staticmethod
    def _validate_rectangle(row: int, col: int, height: int, width: int) -> None:
        if not all(isinstance(v, int) for v in (row, col, height, width)) or not (
            0 <= row < L and 0 <= col < L and 1 <= height <= L - row
            and 1 <= width <= L - col
        ):
            raise ValueError("rectangle must be nonempty and within the grid")


class FlatParityLearner(_PackedParityLearner):
    """Store the gauge-fixed 31-bit flat witness."""

    __slots__ = ()
    GENERATOR_BITS = VERTICES - 1

    @staticmethod
    def _encode_generators(values: tuple[int, ...]) -> int:
        return sum(values[v] << (v - 1) for v in range(1, VERTICES))

    def generators(self) -> tuple[int, ...]:
        witness = self._generator_payload
        return (0,) + tuple((witness >> v) & 1 for v in range(VERTICES - 1))

    def _cell_value(self, i: int, j: int) -> int:
        witness = self._generator_payload
        r = (witness >> (i - 1)) & 1 if i else 0
        c = (witness >> (L + j - 1)) & 1
        return r ^ c

    def rectangle_count(self, row: int, col: int, height: int, width: int) -> int:
        self._validate_rectangle(row, col, height, width)
        return sum(
            self._cell_value(i, j)
            for i in range(row, row + height)
            for j in range(col, col + width)
        )


class FactoredParityLearner(_PackedParityLearner):
    """Store the gauge-fixed 57-bit witness in two 1D count pyramids."""

    __slots__ = ()
    # Derive capacity from the actual encoding. Neither size nor resolution
    # varies in this learner, so they need no stored selector or mode bit.
    GENERATOR_BITS = FactoredParityPyramid.from_generators((0,) * L, (0,) * L).bits

    @staticmethod
    def _encode_generators(values: tuple[int, ...]) -> int:
        return FactoredParityPyramid.from_generators(values[:L], values[L:]).payload

    def _pyramid(self) -> FactoredParityPyramid:
        # A temporary view; no persistent wrapper, list, or flat bit copy.
        return FactoredParityPyramid(L, 0, self._generator_payload)

    def generators(self) -> tuple[int, ...]:
        rows, columns = self._pyramid().generators()
        return tuple(rows) + tuple(columns)

    def _cell_value(self, i: int, j: int) -> int:
        return self._pyramid().rectangle_count(i, j, 1, 1)[0]

    def rectangle_count(self, row: int, col: int, height: int, width: int) -> int:
        self._validate_rectangle(row, col, height, width)
        return self._pyramid().rectangle_count(row, col, height, width)[0]


def _random_commitment(rng: Random) -> tuple[int, int, int]:
    return rng.randrange(L), rng.randrange(L), rng.randrange(2)


def _random_rectangle(rng: Random) -> tuple[int, int, int, int]:
    # Uniformly chosen nonempty row and column intervals, not just dyadic blocks.
    r0, r1 = sorted(rng.sample(range(L + 1), 2))
    c0, c1 = sorted(rng.sample(range(L + 1), 2))
    return r0, c0, r1 - r0, c1 - c0


def _new_machines() -> tuple[FlatParityLearner, FactoredParityLearner, ParityLearner]:
    return FlatParityLearner(), FactoredParityLearner(), ParityLearner(L)


def _commitment_experiment(count: int) -> dict:
    rng = Random(COMMITMENT_SEED)
    flat, factored, original = _new_machines()
    result = {
        "seed": COMMITMENT_SEED,
        "commitments": count,
        "accepted_flat": 0,
        "accepted_factored": 0,
        "accepted_round1": 0,
        "flat_factored_decision_mismatches": 0,
        "flat_round1_decision_mismatches": 0,
        "factored_round1_decision_mismatches": 0,
        "flat_rejection_mutations": 0,
        "factored_rejection_mutations": 0,
        "canonical_state_checks": 0,
        "flat_canonical_state_mismatches": 0,
        "factored_canonical_state_mismatches": 0,
        "forced_cell_checks": 0,
        "flat_forced_cell_mismatches": 0,
        "factored_forced_cell_mismatches": 0,
    }
    for step in range(1, count + 1):
        edge = _random_commitment(rng)
        before_flat, before_factored = flat.payload, factored.payload
        a, b, c = (machine.accept(*edge) for machine in (flat, factored, original))
        result["accepted_flat"] += a
        result["accepted_factored"] += b
        result["accepted_round1"] += c
        result["flat_factored_decision_mismatches"] += (a != b)
        result["flat_round1_decision_mismatches"] += (a != c)
        result["factored_round1_decision_mismatches"] += (b != c)
        result["flat_rejection_mutations"] += not a and flat.payload != before_flat
        result["factored_rejection_mutations"] += not b and factored.payload != before_factored

        # Audit the canonical state at every early step (when the forest
        # usually changes), every thousandth step and at the final step.
        if step <= 128 or step % 1000 == 0 or step == count:
            code = original.encode()
            result["canonical_state_checks"] += 1
            result["flat_canonical_state_mismatches"] += flat.encode() != code
            result["factored_canonical_state_mismatches"] += factored.encode() != code
            # Compare a deterministic next cell rather than advancing the
            # commitment RNG, keeping the stream independent of audit calls.
            i, j = divmod(step % (L * L), L)
            expected = original.forced(i, j)
            result["forced_cell_checks"] += 1
            result["flat_forced_cell_mismatches"] += flat.forced(i, j) != expected
            result["factored_forced_cell_mismatches"] += factored.forced(i, j) != expected
    result["flat_factored_decisions_matching"] = count - result[
        "flat_factored_decision_mismatches"
    ]
    result["decisions_match_percent"] = 100 * result[
        "flat_factored_decisions_matching"
    ] / count
    result["passed"] = not any(
        val for key, val in result.items()
        if key.endswith(("_mismatches", "_mutations"))
    )
    return result


def _rectangle_experiment(states: int, rectangles_per_state: int) -> dict:
    rng = Random(RECTANGLE_SEED)
    result = {
        "seed": RECTANGLE_SEED,
        "committed_states": states,
        "rectangles_per_state": rectangles_per_state,
        "rectangles": states * rectangles_per_state,
        "commitments": 0,
        "decision_disagreements": 0,
        "canonical_state_mismatches_flat": 0,
        "canonical_state_mismatches_factored": 0,
        "flat_count_mismatches": 0,
        "factored_count_mismatches": 0,
        "fully_connected_states": 0,
        "partly_connected_states": 0,
        "distinct_canonical_states": 0,
    }
    # These states and the oracle's direct grid stay in the experiment harness,
    # never in either packed learner.
    distinct = set()
    for case in range(states):
        flat, factored, original = _new_machines()
        # Sample sparse as well as late states; a single long stream otherwise
        # saturates the forest quickly and rarely exercises component merges.
        steps = rng.randrange(32) if case % 2 == 0 else rng.randrange(32, 129)
        for _ in range(steps):
            edge = _random_commitment(rng)
            a, b, c = (machine.accept(*edge) for machine in (flat, factored, original))
            result["commitments"] += 1
            result["decision_disagreements"] += not (a == b == c)

        code = original.encode()
        distinct.add(code)
        if len({entry // 2 for entry in code}) == 1:
            result["fully_connected_states"] += 1
        else:
            result["partly_connected_states"] += 1
        result["canonical_state_mismatches_flat"] += flat.encode() != code
        result["canonical_state_mismatches_factored"] += factored.encode() != code
        # Independent direct oracle: use round-1 canonical root potentials to
        # expand the entire witness grid, then sum cells, not pyramid counts.
        grid = [
            [(code[i] & 1) ^ (code[L + j] & 1) for j in range(L)]
            for i in range(L)
        ]
        for _ in range(rectangles_per_state):
            row, col, height, width = rectangle = _random_rectangle(rng)
            expected = sum(
                grid[i][j]
                for i in range(row, row + height)
                for j in range(col, col + width)
            )
            result["flat_count_mismatches"] += flat.rectangle_count(*rectangle) != expected
            result["factored_count_mismatches"] += (
                factored.rectangle_count(*rectangle) != expected
            )
    result["distinct_canonical_states"] = len(distinct)
    result["factored_counts_matching"] = result["rectangles"] - result[
        "factored_count_mismatches"
    ]
    result["factored_counts_match_percent"] = 100 * result[
        "factored_counts_matching"
    ] / result["rectangles"]
    result["passed"] = not any(
        result[key] for key in (
            "decision_disagreements", "canonical_state_mismatches_flat",
            "canonical_state_mismatches_factored", "flat_count_mismatches",
            "factored_count_mismatches",
        )
    )
    return result


def state_sizes() -> dict:
    """Report actual persistent packed fields, plus an illustrative lower bound."""

    def fields(machine: _PackedParityLearner) -> dict:
        return {
            "generator_bits": machine.GENERATOR_BITS,
            "commitment_structure_bits": COMMITMENT_BITS,
            "glue_bits": 0,
            "total_persistent_bits": machine.persistent_bits,
        }

    @lru_cache(maxsize=None)
    def partitions(a: int, b: int) -> int:
        # Same distinguished-row combinatorial recurrence as round 1, but
        # *without* the powers of two for relative parity labels. Every
        # nonsingleton component must cross the two axes. Not a learner cache.
        if a == 0 or b == 0:
            return 1
        return partitions(a - 1, b) + sum(
            comb(a - 1, i - 1) * comb(b, j) * partitions(a - i, b - j)
            for i in range(1, a + 1)
            for j in range(1, b + 1)
        )

    n_partitions = partitions(L, L)
    flat, factored = fields(FlatParityLearner()), fields(FactoredParityLearner())
    return {
        "flat": flat,
        "factored": factored,
        "claim_bits": CLAIM_BITS,
        "factored_minus_claim_bits": factored["total_persistent_bits"] - CLAIM_BITS,
        "claim_met": factored["total_persistent_bits"] <= CLAIM_BITS,
        "root_field_widths": list(ROOT_WIDTHS),
        "distinct_connectivity_partitions": n_partitions,
        "independent_fixed_width_connectivity_lower_bound_bits": (
            n_partitions - 1
        ).bit_length(),
        "factored_plus_independent_connectivity_lower_bound_bits": (
            factored["generator_bits"] + (n_partitions - 1).bit_length()
        ),
        "lower_bound_scope": (
            "Every admissible connectivity partition is reachable by accepting "
            "zero-valued edges of its component spanning trees; all such states "
            "have the same canonical all-zero witness, but distinct future "
            "compatibility decisions. With a separate fixed-width canonical "
            "witness, the commitment field must distinguish these partitions. "
            "This is not a bound for arbitrary joint encodings or other gauges."
        ),
        "bit_accounting": (
            "One packed integer with fixed-width root labels and witness; "
            "L=16 and full resolution are compile-time constants. No mode bit, "
            "stored sizes, explicit potentials, duplicate generators, or "
            "other mutable metadata. Excludes Python object/allocator overhead."
        ),
    }


def run(
    commitment_count: int = COMMITMENT_COUNT,
    rectangle_states: int = RECTANGLE_STATES,
    rectangles_per_state: int = RECTANGLES_PER_STATE,
) -> dict:
    """Run the predeclared audit (smaller sample sizes are useful for unit tests)."""
    if min(commitment_count, rectangle_states, rectangles_per_state) < 1:
        raise ValueError("sample sizes must be positive")
    sizes = state_sizes()
    commitments = _commitment_experiment(commitment_count)
    rectangles = _rectangle_experiment(rectangle_states, rectangles_per_state)
    return {
        "L": L,
        "state_sizes": sizes,
        "commitments": commitments,
        "rectangles": rectangles,
        "checks_passed": commitments["passed"] and rectangles["passed"],
        "claim_met": sizes["claim_met"],
        "pass_lines": {
            "identical_decisions": commitments["passed"],
            "exact_rectangle_counts": rectangles["passed"],
            "persistent_bits_at_most_131": sizes["claim_met"],
        },
    }
