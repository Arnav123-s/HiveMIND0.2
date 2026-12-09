"""Three exact commitment machines and the seeded 16x16 discovery experiment.

Machine C's candidate eliminations and predictions depend on streamed
commitments alone. Target bits enter the experiment harness only, which
scores predictions on cells not yet revealed to any machine.
"""

from __future__ import annotations

from functools import lru_cache
from math import comb
from random import Random
from time import perf_counter

from .counting import ceil_log2
from .gf2 import LinearSystem
from .parity import ParityLearner
from .stencils import RULE90_ID, StencilFamily, library

GRID_SIDE = 16
TRIALS_PER_SUITE = 100
STRUCTURED_SEED = 20261210
NOISE_SEED = 20261211
SURPLUS_THRESHOLD = 19


@lru_cache(maxsize=None)
def raw_state_bits(n_cells: int, k: int) -> int:
    """Conditional-on-k bit charge for k committed cell identities and values."""
    if not 0 <= k <= n_cells:
        raise ValueError("committed cell count out of range")
    return ceil_log2(comb(n_cells, k)) + k


def locked_state_bits(n_cells: int, rank: int) -> int:
    """The specified post-lock bit charge, not Python object memory."""
    return 9 + 6 + raw_state_bits(n_cells, rank)


def _validate_correction(n_cells: int, cell: int, value: int) -> None:
    if not isinstance(cell, int) or not 0 <= cell < n_cells:
        raise IndexError(cell)
    if not isinstance(value, int) or value not in (0, 1):
        raise ValueError("correction value must be a bit")


class RawCommitmentTable:
    """Machine B: remember an exact table, without structural inference."""

    def __init__(self, n_cells: int):
        self.n_cells = n_cells
        self.values: dict[int, int] = {}

    def accept(self, cell: int, value: int) -> bool:
        _validate_correction(self.n_cells, cell, value)
        if cell in self.values:
            return self.values[cell] == value
        self.values[cell] = value
        return True

    def forced(self, cell: int) -> int | None:
        return self.values.get(cell)

    @property
    def state_bits(self) -> int:
        return raw_state_bits(self.n_cells, len(self.values))


class DiscoveryLearner:
    """Machine C: version-space discovery followed by one locked family.

    Each surviving candidate has an incremental equation system; its surplus
    equals the common raw commitment count minus its own rank. Candidates
    are sorted by dimension, then 9-bit identity, before any data are seen.
    A contradiction eliminates a candidate, never a raw correction.

    At lock the raw list is compressed to its independent basis of cell
    commitments and the other candidates are discarded. The locked system
    is a derived elimination cache for that basis. Its logical state is
    charged by the contract's enumerative expression, without charging
    temporary working memory or the shared family library.
    """

    def __init__(
        self,
        families: tuple[StencilFamily, ...],
        n_cells: int = GRID_SIDE**2,
    ):
        if n_cells < 1:
            raise ValueError("n_cells must be positive")
        self.n_cells = n_cells
        self.families = tuple(sorted(families, key=lambda f: (f.dimension, f.id)))
        if any(len(f.cell_masks) != n_cells for f in self.families):
            raise ValueError("family grid size mismatch")
        if len({f.id for f in self.families}) != len(self.families):
            raise ValueError("duplicate candidate ID")
        self.alive_mask = (1 << len(self.families)) - 1
        self.candidate_systems: list[LinearSystem | None] = [
            LinearSystem(f.dimension) for f in self.families
        ]
        self.raw_commitments: list[tuple[int, int]] = []
        self._raw_values: dict[int, int] = {}
        self.locked_family: StencilFamily | None = None
        self.locked_system: LinearSystem | None = None
        self.basis_commitments: list[tuple[int, int]] = []

    @property
    def rank(self) -> int | None:
        return self.locked_system.rank if self.locked_system is not None else None

    @property
    def post_lock_bits(self) -> int | None:
        r = self.rank
        return locked_state_bits(self.n_cells, r) if r is not None else None

    def surplus(self, candidate_index: int) -> int | None:
        """Current surplus of a live pre-lock hypothesis; None if eliminated."""
        system = self.candidate_systems[candidate_index]
        return len(self.raw_commitments) - system.rank if system is not None else None

    def _lock(self, index: int) -> None:
        family = self.families[index]
        # Replay just once, retaining independent cell commitments as an
        # explicit representation of the rank-dependent persistent state.
        locked = LinearSystem(family.dimension)
        basis = []
        for cell, value in self.raw_commitments:
            before = locked.rank
            if not locked.add(family.cell_masks[cell], value):
                raise AssertionError("surviving candidate contradicted its own commitments")
            if locked.rank > before:
                basis.append((cell, value))
        if locked.rank != self.candidate_systems[index].rank:
            raise AssertionError("lock replay did not preserve rank")
        self.locked_family = family
        self.locked_system = locked
        self.basis_commitments = basis
        self.raw_commitments.clear()
        self._raw_values.clear()
        self.candidate_systems.clear()
        self.alive_mask = 0

    def accept(self, cell: int, value: int) -> bool:
        _validate_correction(self.n_cells, cell, value)
        if self.locked_system is not None:
            before = self.locked_system.rank
            accepted = self.locked_system.add(self.locked_family.cell_masks[cell], value)
            if accepted and self.locked_system.rank > before:
                self.basis_commitments.append((cell, value))
            return accepted

        # Only distinct cells contribute evidence. Repeating a compatible
        # correction is a no-op; a contradictory repeat is rejected.
        if cell in self._raw_values:
            return self._raw_values[cell] == value
        self.raw_commitments.append((cell, value))
        self._raw_values[cell] = value
        pending = self.alive_mask
        while pending:
            bit = pending & -pending
            pending ^= bit
            index = bit.bit_length() - 1
            family = self.families[index]
            system = self.candidate_systems[index]
            if not system.add(family.cell_masks[cell], value):
                self.candidate_systems[index] = None
                self.alive_mask ^= bit

        if self.alive_mask:
            # The lowest live bit identifies the minimum-dimension candidate,
            # with ID as a fixed secondary tie-breaker.
            best = (self.alive_mask & -self.alive_mask).bit_length() - 1
            if self.surplus(best) >= SURPLUS_THRESHOLD:
                self._lock(best)
        return True

    def forced(self, cell: int) -> int | None:
        """A prediction only if entailed by the currently accepted theory."""
        if not 0 <= cell < self.n_cells:
            raise IndexError(cell)
        if self.locked_system is None:
            return self._raw_values.get(cell)
        return self.locked_system.forced(self.locked_family.cell_masks[cell])


def _accuracy_percent(correct: int, predictions: int) -> float | None:
    return 100.0 * correct / predictions if predictions else None


def run_trial(
    target: int,
    order: list[int],
    families: tuple[StencilFamily, ...],
    *,
    trial_index: int = 0,
    L: int = GRID_SIDE,
) -> dict:
    """Run all three machines on one identical target and cell permutation.

    Count each unseen cell at most once, when it first becomes forced from
    lock onward. The newly received cell is never scored as a prediction.
    Also keep a separate snapshot of forecasts made immediately at lock.
    """
    start = perf_counter()
    n = L * L
    if not isinstance(target, int) or not 0 <= target < (1 << n):
        raise ValueError("target must fit the grid")
    if len(order) != n or set(order) != set(range(n)):
        raise ValueError("stream order must be a permutation of all cells")

    a = ParityLearner(L)
    b = RawCommitmentTable(n)
    c = DiscoveryLearner(families, n)
    a_accepted = b_accepted = c_accepted = 0
    b_peak = 0
    lock_time = lock_rank = lock_id = lock_surplus = peak_c_bits = None
    predictions: dict[int, int] = {}
    seen: set[int] = set()
    at_lock_predictions = at_lock_correct = 0

    for step, cell in enumerate(order, start=1):
        value = (target >> cell) & 1
        i, j = divmod(cell, L)
        a_accepted += a.accept(i, j, value)
        b_accepted += b.accept(cell, value)
        b_peak = max(b_peak, b.state_bits)
        rank_before = c.rank
        c_accepted += c.accept(cell, value)
        seen.add(cell)
        rank_after = c.rank

        if rank_after is not None:
            bits = c.post_lock_bits
            peak_c_bits = bits if peak_c_bits is None else max(peak_c_bits, bits)
            just_locked = rank_before is None
            if just_locked:
                lock_time = step
                lock_rank = rank_after
                lock_id = c.locked_family.id
                # Every correction through lock was accepted; all cells distinct.
                lock_surplus = step - rank_after
            # The forced set cannot grow if no independent commitment was added.
            if just_locked or rank_after > rank_before:
                for unseen in range(n):
                    if unseen not in seen and unseen not in predictions:
                        predicted = c.forced(unseen)
                        if predicted is not None:
                            predictions[unseen] = predicted
            if just_locked:
                at_lock_predictions = len(predictions)
                at_lock_correct = sum(
                    value == ((target >> cell) & 1)
                    for cell, value in predictions.items()
                )

    correct = sum(value == ((target >> cell) & 1) for cell, value in predictions.items())
    return {
        "trial_index": trial_index,
        "target_hex": f"{target:0{(n + 3) // 4}x}",
        "a_accepted": a_accepted,
        "a_rejections": n - a_accepted,
        "b_accepted": b_accepted,
        "b_rejections": n - b_accepted,
        "b_peak_bits": b_peak,
        "b_final_bits": b.state_bits,
        "c_accepted": c_accepted,
        "c_rejections": n - c_accepted,
        "c_lock_time": lock_time,
        "c_lock_id": lock_id,
        "c_lock_rank": lock_rank,
        "c_lock_surplus": lock_surplus,
        "c_at_lock_predictions": at_lock_predictions,
        "c_at_lock_correct": at_lock_correct,
        "c_at_lock_accuracy_percent": _accuracy_percent(at_lock_correct, at_lock_predictions),
        "c_forced_predictions": len(predictions),
        "c_correct_predictions": correct,
        "c_accuracy_percent": _accuracy_percent(correct, len(predictions)),
        "c_peak_post_lock_bits": peak_c_bits,
        "c_final_rank": c.rank,
        "runtime_seconds": perf_counter() - start,
    }


def _range(values: list[int]) -> dict:
    return {
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "mean": sum(values) / len(values) if values else None,
    }


def summarize_trials(trials: list[dict]) -> dict:
    """Aggregate measurements without dropping trials that never lock."""
    locks = [r for r in trials if r["c_lock_time"] is not None]
    n_predictions = sum(r["c_forced_predictions"] for r in trials)
    n_correct = sum(r["c_correct_predictions"] for r in trials)
    n_at_lock = sum(r["c_at_lock_predictions"] for r in trials)
    n_correct_at_lock = sum(r["c_at_lock_correct"] for r in trials)
    a_accepted = sum(r["a_accepted"] for r in trials)
    a_rejections = sum(r["a_rejections"] for r in trials)
    histogram: dict[int, int] = {}
    id_histogram: dict[int, int] = {}
    for trial in locks:
        step = trial["c_lock_time"]
        histogram[step] = histogram.get(step, 0) + 1
        candidate_id = trial["c_lock_id"]
        id_histogram[candidate_id] = id_histogram.get(candidate_id, 0) + 1
    return {
        "trial_count": len(trials),
        "a_accepted_total": a_accepted,
        "a_rejections_total": a_rejections,
        "a_acceptance_percent": _accuracy_percent(a_accepted, a_accepted + a_rejections),
        "b_accepted_total": sum(r["b_accepted"] for r in trials),
        "b_rejections_total": sum(r["b_rejections"] for r in trials),
        "b_peak_bits": _range([r["b_peak_bits"] for r in trials]),
        "b_final_bits": _range([r["b_final_bits"] for r in trials]),
        "c_rejections_total": sum(r["c_rejections"] for r in trials),
        "c_rejection_trials": sum(r["c_rejections"] > 0 for r in trials),
        "c_lock_count": len(locks),
        "c_no_lock_count": len(trials) - len(locks),
        "c_lock_time": _range([r["c_lock_time"] for r in locks]),
        "c_lock_time_histogram": dict(sorted(histogram.items())),
        "c_lock_id_histogram": dict(sorted(id_histogram.items())),
        "c_lock_rank": _range([r["c_lock_rank"] for r in locks]),
        "c_at_lock_predictions": _range([r["c_at_lock_predictions"] for r in trials]),
        "c_at_lock_prediction_total": n_at_lock,
        "c_at_lock_correct_total": n_correct_at_lock,
        "c_at_lock_accuracy_percent": _accuracy_percent(n_correct_at_lock, n_at_lock),
        "c_forced_predictions": _range([r["c_forced_predictions"] for r in trials]),
        "c_forced_prediction_total": n_predictions,
        "c_correct_prediction_total": n_correct,
        "c_accuracy_percent": _accuracy_percent(n_correct, n_predictions),
        "c_peak_post_lock_bits": _range([r["c_peak_post_lock_bits"] for r in locks]),
    }


def evaluate_pass_lines(structured: list[dict], noise: list[dict]) -> dict[str, bool]:
    """The four fixed thresholds; no seed choice or calibration here."""
    return {
        "structured_zero_rejections": all(r["c_rejections"] == 0 for r in structured),
        "structured_predictions_accuracy_and_timely_lock": all(
            r["c_lock_time"] is not None
            and r["c_lock_time"] <= 65
            and r["c_forced_predictions"] >= 191
            and r["c_correct_predictions"] == r["c_forced_predictions"]
            for r in structured
        ),
        "structured_peak_post_lock_bits": all(
            r["c_peak_post_lock_bits"] is not None and r["c_peak_post_lock_bits"] <= 231
            for r in structured
        ),
        "noise_zero_false_locks": all(r["c_lock_time"] is None for r in noise),
    }


def _run_suite(
    seed: int,
    families: tuple[StencilFamily, ...],
    target_family: StencilFamily | None,
) -> dict:
    start = perf_counter()
    rng = Random(seed)
    trials = []
    for index in range(TRIALS_PER_SUITE):
        # Save a distinct reproducibility seed for the whole trial. Sampling
        # the target and shuffling the order consume only this local RNG.
        trial_seed = rng.getrandbits(64)
        trial_rng = Random(trial_seed)
        target = (
            target_family.sample(trial_rng) if target_family is not None
            else trial_rng.getrandbits(GRID_SIDE**2)
        )
        order = list(range(GRID_SIDE**2))
        trial_rng.shuffle(order)
        record = run_trial(target, order, families, trial_index=index)
        record["trial_seed"] = trial_seed
        trials.append(record)
    return {
        "trials": trials,
        "summary": summarize_trials(trials),
        "runtime_seconds": perf_counter() - start,
    }


def run_suites() -> dict:
    """Build the fixed library, then run 100 structured and 100 noise trials."""
    start = perf_counter()
    families = library(GRID_SIDE)
    rule90 = next(f for f in families if f.id == RULE90_ID)
    if rule90.dimension != 46:
        raise AssertionError("Rule-90 library family must have 46 free coordinates")
    structured = _run_suite(STRUCTURED_SEED, families, rule90)
    noise = _run_suite(NOISE_SEED, families, None)
    noise["summary"]["false_locks"] = noise["summary"]["c_lock_count"]
    structured_trials = structured["trials"]
    pass_lines = evaluate_pass_lines(structured_trials, noise["trials"])
    growth = [raw_state_bits(GRID_SIDE**2, k) for k in range(GRID_SIDE**2 + 1)]
    return {
        "grid_side": GRID_SIDE,
        "candidate_count": len(families),
        "rule90_id": RULE90_ID,
        "rule90_dimension": rule90.dimension,
        "structured_seed": STRUCTURED_SEED,
        "noise_seed": NOISE_SEED,
        "trials_per_suite": TRIALS_PER_SUITE,
        "surplus_threshold": SURPLUS_THRESHOLD,
        "machine_b_state_growth_bits": growth,
        "machine_b_peak_bits": max(growth),
        "machine_b_peak_steps": [k for k, bits in enumerate(growth) if bits == max(growth)],
        "structured": structured,
        "noise": noise,
        "pass_lines": pass_lines,
        "structured_at_lock_predictions_accuracy_and_timely_lock": all(
            r["c_lock_time"] is not None
            and r["c_lock_time"] <= 65
            and r["c_at_lock_predictions"] >= 191
            and r["c_at_lock_correct"] == r["c_at_lock_predictions"]
            for r in structured_trials
        ),
        "passed": all(pass_lines.values()),
        "runtime_seconds": perf_counter() - start,
    }
