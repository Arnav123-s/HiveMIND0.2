"""Round 3: enumerative connectivity, with the round-2 canonical witness.

The only mutable persistent field is a fixed-width 115-bit payload. The
low 84 bits rank the unsigned partition; the high 31 bits encode the
gauge-fixed witness. Decoded roots and temporary merge work are discarded at
the end of each call. The public semantics match FlatParityLearner.
"""
from __future__ import annotations

from random import Random
from statistics import median
from time import perf_counter_ns

from .round2_learner import FlatParityLearner, L, VERTICES, _random_commitment, _random_rectangle
from .round3_partition import partition_count, rank_partition, unrank_partition

PARTITION_COUNT = partition_count(L, L)
PARTITION_BITS = (PARTITION_COUNT - 1).bit_length()
GENERATOR_BITS = VERTICES - 1
PERSISTENT_BITS = PARTITION_BITS + GENERATOR_BITS
PARTITION_MASK = (1 << PARTITION_BITS) - 1
INITIAL_RANK = rank_partition(tuple(range(VERTICES)), L, L)

COMMITMENT_SEED = 2026121303
RECTANGLE_SEED = 2026121304
TRAJECTORIES = 1_000
STEPS_PER_TRAJECTORY = 100
RECTANGLE_STATES = 1_000
RECTANGLES_PER_STATE = 10
TIMING_REPEATS = 3


class RankedParityLearner:
    """Same canonical union and cycle rules, with ranked connectivity."""

    __slots__ = ("_payload",)
    GENERATOR_BITS = GENERATOR_BITS

    def __init__(self):
        self._payload = INITIAL_RANK

    @property
    def payload(self) -> int:
        return self._payload

    @property
    def persistent_bits(self) -> int:
        return PERSISTENT_BITS

    def roots(self) -> tuple[int, ...]:
        return unrank_partition(self._payload & PARTITION_MASK, L, L)

    def generators(self) -> tuple[int, ...]:
        witness = self._payload >> PARTITION_BITS
        return (0,) + tuple((witness >> v) & 1 for v in range(GENERATOR_BITS))

    def _cell_value(self, i: int, j: int) -> int:
        witness = self._payload >> PARTITION_BITS
        r = (witness >> (i - 1)) & 1 if i else 0
        c = (witness >> (L + j - 1)) & 1
        return r ^ c

    def accept(self, i: int, j: int, y: int) -> bool:
        FlatParityLearner._validate_cell(i, j)
        if not isinstance(y, int) or y not in (0, 1):
            raise ValueError("commitment value must be 0 or 1")
        roots = self.roots()
        a, b = roots[i], roots[L + j]
        if a == b:
            return self._cell_value(i, j) == y

        # The round-2 canonical witness has each component's least vertex
        # at zero. Move/flip the higher-root component to the lower one.
        keep, move = min(a, b), max(a, b)
        flip = y ^ self._cell_value(i, j)
        witness = self._payload >> PARTITION_BITS
        merged = list(roots)
        for v, root in enumerate(roots):
            if root == move:
                merged[v] = keep
                if flip:
                    # move > keep, so vertex zero cannot be flipped.
                    witness ^= 1 << (v - 1)
        self._payload = rank_partition(tuple(merged), L, L) | (witness << PARTITION_BITS)
        return True

    def forced(self, i: int, j: int) -> int | None:
        FlatParityLearner._validate_cell(i, j)
        roots = self.roots()
        return self._cell_value(i, j) if roots[i] == roots[L + j] else None

    def encode(self) -> tuple[int, ...]:
        return tuple(2 * root + bit for root, bit in zip(self.roots(), self.generators()))

    def rectangle_count(self, row: int, col: int, height: int, width: int) -> int:
        FlatParityLearner._validate_rectangle(row, col, height, width)
        # The rank is not needed for witness queries.
        return sum(
            self._cell_value(i, j)
            for i in range(row, row + height)
            for j in range(col, col + width)
        )


def state_sizes() -> dict:
    return {
        "feasible_unsigned_partitions": PARTITION_COUNT,
        "partition_rank_bits": PARTITION_BITS,
        "generator_bits": GENERATOR_BITS,
        "glue_bits": 0,
        "total_persistent_bits": PERSISTENT_BITS,
        "existing_flat_bits": FlatParityLearner().persistent_bits,
        "saved_bits": FlatParityLearner().persistent_bits - PERSISTENT_BITS,
        "initial_rank": INITIAL_RANK,
        "payload_slots": list(RankedParityLearner.__slots__),
        "has_instance_dict": hasattr(RankedParityLearner(), "__dict__"),
        "target_exactly_115": PERSISTENT_BITS == 115,
    }


def commitment_streams(trajectories: int, steps: int) -> tuple:
    rng = Random(COMMITMENT_SEED)
    return tuple(tuple(_random_commitment(rng) for _ in range(steps))
                 for _ in range(trajectories))


def audit_commitments(streams: tuple) -> dict:
    result = dict(
        seed=COMMITMENT_SEED, trajectories=len(streams),
        steps_per_trajectory=len(streams[0]),
        commitments=sum(map(len, streams)), accepted_existing=0,
        accepted_ranked=0, decision_mismatches=0,
        canonical_state_mismatches=0, canonical_state_checks=0,
        forced_cell_mismatches=0, forced_cell_checks=0,
        rejection_mutations=0, payload_range_violations=0,
        existing_state_changes=0, ranked_state_changes=0,
    )
    for edges in streams:
        flat, ranked = FlatParityLearner(), RankedParityLearner()
        for step, edge in enumerate(edges):
            before_flat, before_ranked = flat.payload, ranked.payload
            a, b = flat.accept(*edge), ranked.accept(*edge)
            result["accepted_existing"] += a
            result["accepted_ranked"] += b
            result["decision_mismatches"] += a != b
            result["canonical_state_checks"] += 1
            result["canonical_state_mismatches"] += flat.encode() != ranked.encode()
            result["rejection_mutations"] += not b and ranked.payload != before_ranked
            result["existing_state_changes"] += flat.payload != before_flat
            result["ranked_state_changes"] += ranked.payload != before_ranked
            result["payload_range_violations"] += not (
                0 <= ranked.payload < (1 << PERSISTENT_BITS)
                and (ranked.payload & PARTITION_MASK) < PARTITION_COUNT
            )
            if step % 10 == 0:
                i, j = divmod(step % (L * L), L)
                result["forced_cell_checks"] += 1
                result["forced_cell_mismatches"] += flat.forced(i, j) != ranked.forced(i, j)
    result["decisions_matching"] = result["commitments"] - result["decision_mismatches"]
    result["passed"] = (
        result["existing_state_changes"] == result["ranked_state_changes"]
        and not any(result[k] for k in ("decision_mismatches", "canonical_state_mismatches",
                                         "forced_cell_mismatches", "rejection_mutations",
                                         "payload_range_violations"))
    )
    return result


def audit_rectangles(states: int, rectangles_per_state: int) -> dict:
    rng = Random(RECTANGLE_SEED)
    result = dict(
        seed=RECTANGLE_SEED, committed_states=states,
        rectangles_per_state=rectangles_per_state, rectangles=states * rectangles_per_state,
        commitments=0, decision_mismatches=0, canonical_state_mismatches=0,
        rectangle_count_mismatches=0, direct_count_mismatches=0,
        payload_restore_mismatches=0, fully_connected_states=0,
        partly_connected_states=0, duplicate_states_skipped=0,
    )
    distinct = set()
    # Pick fresh trajectories of both sparse and late commitments. Require
    # exactly 'states' distinct logical states, not just that many samples.
    while len(distinct) < states:
        flat, ranked = FlatParityLearner(), RankedParityLearner()
        steps = rng.randrange(1, 32) if len(distinct) % 2 == 0 else rng.randrange(32, 129)
        for _ in range(steps):
            edge = _random_commitment(rng)
            result["commitments"] += 1
            result["decision_mismatches"] += flat.accept(*edge) != ranked.accept(*edge)
        code = flat.encode()
        result["canonical_state_mismatches"] += ranked.encode() != code
        if code in distinct:
            result["duplicate_states_skipped"] += 1
            continue
        distinct.add(code)
        name = "fully_connected_states" if len({v // 2 for v in code}) == 1 else "partly_connected_states"
        result[name] += 1
        restored = object.__new__(RankedParityLearner)
        restored._payload = ranked.payload
        result["payload_restore_mismatches"] += restored.encode() != code
        grid = tuple(tuple((code[i] & 1) ^ (code[L+j] & 1) for j in range(L)) for i in range(L))
        for _ in range(rectangles_per_state):
            row, col, h, w = rect = _random_rectangle(rng)
            expected = flat.rectangle_count(*rect)
            actual = restored.rectangle_count(*rect)
            direct = sum(grid[i][j] for i in range(row, row+h) for j in range(col, col+w))
            result["rectangle_count_mismatches"] += actual != expected
            result["direct_count_mismatches"] += actual != direct
        # Also restore transition semantics from only the serialized integer.
        edge = _random_commitment(rng)
        a, b = ranked.accept(*edge), restored.accept(*edge)
        result["payload_restore_mismatches"] += a != b or ranked.payload != restored.payload
    result["distinct_canonical_states"] = len(distinct)
    result["counts_matching"] = result["rectangles"] - result["rectangle_count_mismatches"]
    result["passed"] = not any(result[k] for k in (
        "decision_mismatches", "canonical_state_mismatches", "rectangle_count_mismatches",
        "direct_count_mismatches", "payload_restore_mismatches"))
    return result


def benchmark(streams: tuple, repeats: int = TIMING_REPEATS) -> dict:
    """Wall time for accept calls on exactly the same prerecorded streams.

    Constructors (fresh machine per trajectory), RNG and checks are outside
    the timed section; codec dimension tables are warmed. Times include both
    merge and already-connected accepted/rejected edges.
    """
    machines = (("existing_flat", FlatParityLearner), ("ranked", RankedParityLearner))
    samples = {name: [] for name, _ in machines}
    count = sum(map(len, streams))
    # Warm both arms on a short trajectory before collecting measurements.
    for _, cls in machines:
        machine = cls()
        for edge in streams[0]:
            machine.accept(*edge)
    for repeat in range(repeats):
        for name, cls in machines[::1 if repeat % 2 == 0 else -1]:
            fresh = [cls() for _ in streams]
            start = perf_counter_ns()
            for machine, edges in zip(fresh, streams):
                for edge in edges:
                    machine.accept(*edge)
            elapsed = perf_counter_ns() - start
            samples[name].append(elapsed / count)
    result = {
        "commitments_per_repeat": count,
        "fresh_trajectories_per_repeat": len(streams),
        "repeats": repeats,
        "method": "perf_counter_ns; paired pre-generated trajectories; fresh machines before timer; alternating arm order; warm dimension tables; no concurrent audit",
    }
    for name, times in samples.items():
        result[name] = {
            "runtime_ns_per_commitment_samples": times,
            "runtime_median_ns_per_commitment": median(times),
            "runtime_median_us_per_commitment": median(times) / 1000,
        }
    result["runtime_ranked_over_flat_ratio"] = median(samples["ranked"]) / median(samples["existing_flat"])
    return result


def run(trajectories: int = TRAJECTORIES, steps: int = STEPS_PER_TRAJECTORY,
        rectangle_states: int = RECTANGLE_STATES, rectangles_per_state: int = RECTANGLES_PER_STATE,
        *, timing: bool = True) -> dict:
    if min(trajectories, steps, rectangle_states, rectangles_per_state) < 1:
        raise ValueError("sample sizes must be positive")
    streams = commitment_streams(trajectories, steps)
    sizes = state_sizes()
    commitments = audit_commitments(streams)
    rectangles = audit_rectangles(rectangle_states, rectangles_per_state)
    result = {
        "state_sizes": sizes,
        "commitments": commitments,
        "rectangles": rectangles,
        "pass_lines": {
            "persistent_bits_exactly_115": sizes["target_exactly_115"],
            "at_least_100000_identical_commitments": commitments["passed"] and commitments["commitments"] >= 100_000,
            "at_least_10000_rectangles_over_1000_distinct_states": (
                rectangles["passed"] and rectangles["rectangles"] >= 10_000
                and rectangles["distinct_canonical_states"] >= 1_000),
        },
    }
    if timing:
        result["timing"] = benchmark(streams)
    return result
