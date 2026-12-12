"""Offline S-W18 audit. Replay each real RX gradient through c14316f before voting."""
from __future__ import annotations

from copy import copy
from pathlib import Path
from runpy import run_path
import subprocess
import sys
from unittest.mock import patch

import torch

from p3_engine import NativeLibrary

W12 = "c14316f12a42271bcc71d9557eb341ff7dcc33e7"
PER_STEP = 84_934_656
ERRORS = ("flip_differences", "bit_differences", "counter_differences", "rng_differences",
          "reset_errors", "count_errors", "rms_differences", "draw_differences")
COUNTS = ("projections", "decisions", "baseline_flips", "candidate_flips", "up", "down",
          "rms_rows", "draws", "tiles", "native_rng_projections", *ERRORS)


def reference(baseline):
    """Load the pinned full-matrix Python voter and its own compiled hm_vote_rows."""
    baseline = Path(baseline).resolve()
    git = ["git", "-C", baseline]
    if (subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != W12
            or subprocess.run([*git, "diff", "--quiet", "HEAD"]).returncode):
        raise ValueError("need a clean c14316f worktree")
    cpu = baseline / "bench/cpu"
    experiments = baseline / "training/experiments"
    # ondevice inserts its own bench directory at import time. Do not let it
    # redirect lazy imports in the candidate when the second half restarts.
    paths = sys.path.copy()
    try:
        sys.path.insert(0, str(experiments))
        voter = run_path(str(experiments / "ondevice.py"))["FullModel"]._cast_votes
        kernels = run_path(str(cpu / "update_kernels.py"))["UpdateKernels"]("avx512")
    finally:
        sys.path[:] = paths
    kernels.lib = NativeLibrary(cpu / "libhm_cpu.so").lib
    return voter, kernels


def count(mask):
    return int(torch.count_nonzero(mask))


class Inputs:
    """Inspect arguments at the SIMD boundary before the next tile overwrites them."""

    def __init__(self, baseline, candidate):
        self.reference = baseline.vote
        self.tiled = candidate.vote
        self.rows = self.tiles = self.rms_diff = self.draw_diff = 0

    def capture(self, bits, evidence, gv, rms, draws, *scales):
        self.rms, self.draws = rms, draws
        return self.reference(bits, evidence, gv, rms, draws, *scales)

    def check(self, bits, evidence, gv, rms, draws, *scales):
        sl = slice(self.rows, self.rows + len(bits))
        if self.draws[sl].shape != draws.shape or self.rms[sl].shape != rms.shape:
            raise ValueError("invalid tile dimensions")
        self.rms_diff += count(self.rms[sl].view(torch.int32) != rms.view(torch.int32))
        self.draw_diff += count(self.draws[sl].view(torch.int32) != draws.view(torch.int32))
        self.rows += len(bits)
        self.tiles += 1
        return self.tiled(bits, evidence, gv, rms, draws, *scales)

    def summary(self, kernels):
        if self.rows != len(self.rms):
            raise ValueError("incomplete SIMD tile coverage")
        return dict(rms_rows=self.rows, draws=self.draws.numel(), tiles=self.tiles,
                    native_rng_projections=int(kernels.vote_tiles.uniform is not None),
                    rms_differences=self.rms_diff, draw_differences=self.draw_diff)


def compare(before, shadow, update, i, ref_count, actual_count):
    # A signed change records both the position and direction of each crossing.
    ref = shadow.bits[i].to(torch.int8) - before
    actual = update.bits[i].to(torch.int8) - before
    up, down = count(actual == 1), count(actual == -1)
    if count(ref) != ref_count or count((ref != 0) & (shadow.evid[i] != 32 * ref)):
        raise ValueError("invalid baseline crossing count or reset")
    gap = (shadow.evid[i].short() - update.evid[i]).abs()
    return dict(step=update.step_n, projection=i, projections=1, decisions=before.numel(),
                baseline_flips=ref_count, candidate_flips=actual_count, up=up, down=down,
                flip_differences=count(ref != actual),
                bit_differences=count(shadow.bits[i] != update.bits[i]),
                counter_differences=count(gap), max_counter_gap=int(gap.max()),
                rng_differences=int(not torch.equal(shadow.rng.get_state(), update.rng.get_state())),
                reset_errors=count((actual != 0) & (update.evid[i] != 32 * actual)),
                count_errors=int(actual_count != up + down or actual_count != ref_count))


def totals(rows):
    result = {k: sum(row[k] for row in rows) for k in COUNTS}
    result["max_counter_gap"] = max(row["max_counter_gap"] for row in rows)
    result["native_rng"] = result["native_rng_projections"] == result["projections"]
    result["passed"] = not any(result[k] for k in ERRORS)
    return result


class Replay:
    """One audit per seed across both halves of the step-four restart."""

    def __init__(self, baseline):
        self.voter, self.kernels = reference(baseline)
        self.rows = []
        self.seed = None

    def wrap(self, update):
        if self.seed is None:
            self.seed = update.seed
        if (update.seed != self.seed or update.step_n * 48 != len(self.rows)
                or update.kernels.backend != "avx512" or update.project.dense):
            raise ValueError("expected the next S-W18 RX step on AVX-512")
        original = update._cast_votes

        def checked(i, gv, eta):
            # Both SIMD voters update in place. Isolate all three mutable inputs.
            before = update.bits[i].to(torch.int8)
            shadow = copy(update)
            shadow.kernels = self.kernels
            shadow.bits, shadow.evid = list(update.bits), list(update.evid)
            shadow.bits[i], shadow.evid[i] = update.bits[i].clone(), update.evid[i].clone()
            shadow.rng = update.rng.clone_state()
            inputs = Inputs(shadow.kernels, update.kernels)
            with patch.object(shadow.kernels, "vote", inputs.capture):
                ref = int(self.voter(shadow, i, gv, eta))
            with patch.object(update.kernels, "vote", inputs.check):
                actual = int(original(i, gv, eta))
            self.rows.append(dict(**inputs.summary(update.kernels),
                                  **compare(before, shadow, update, i, ref, actual)))
            return actual
        update._cast_votes = checked

    def summary(self):
        if [(r["step"], r["projection"]) for r in self.rows] != [
                (s, i) for s in range(1, 9) for i in range(48)]:
            raise ValueError("incomplete or out-of-order vote replay")
        steps = [dict(step=s, **totals([r for r in self.rows if r["step"] == s]))
                 for s in range(1, 9)]
        if any(s["decisions"] != PER_STEP or s["draws"] != PER_STEP or s["rms_rows"] != 82_944
               for s in steps):
            raise ValueError("missing full-model decisions")
        failures = [r for r in self.rows if any(r[k] for k in ERRORS)]
        return dict(seed=self.seed, steps=steps, first_difference=next(iter(failures), None),
                    **totals(steps))


def aggregate(summaries):
    if sorted(s["seed"] for s in summaries) != [7, 8, 9] or any(
            s["decisions"] != 8 * PER_STEP or s["projections"] != 8 * 48 for s in summaries):
        raise ValueError("expected three complete independent replays")
    return dict(baseline_commit=W12, **totals(summaries))
