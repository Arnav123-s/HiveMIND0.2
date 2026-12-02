# Pressure-Gated Elastic Governor — preregistered smoke

**Verdict: FAIL; KILL triggered by PWM loss.** No constants were retuned.
Draft only, based on corrected per-step-gradient PR #29
(`667713a8849d85931ed2b8db0841ddda561e1a78`).

## Implementation

The existing `servo` flag enables the new per-row threshold. Flags-off
training remains unchanged (all three corrected golden parity tests pass).

- Flip and opposing-counter p90 EMAs: beta 0.9, both zero initialized.
  Pressure uses committed bits and signed counters after the step's flip/reset.
  Opposing magnitude is max(0, (1 - 2w)c); pressure is qhat/min(T,C_max).
- The existing micro-lab applies RMS-normalized votes, with nominal per-step
  increment v = eta * eta_mult for each layer (eta 12 -> 1.5, with the
  existing layer multiplier). It does not use unit sign votes. Thus the scales
  and anchors are recomputed per layer per step, not a single constant for the
  entire run. C_max = min(127, v/(1-gamma)); sigma = v/sqrt(1-gamma^2).
  At gamma=1 they are 127 and 0 respectively.
- T_min=8, or max(8, ceil(2*sigma)) for gamma>0.96 with unit increment;
  T_max=min(127,max(T_min+4,floor(0.90*C_max)));
  T_nom=clip(floor(0.50*C_max),12,32). At initialization gamma=.95,
  v=12 gives C_max=127, T_min=8, T_max=114, T_nom=32;
  T_0=64 is within bounds and was not clipped. For a smaller T_max the
  servo initializes within the bounds before staggering (e.g. unit v, gamma=.95:
  T_max=18 and T_0=18). Fixed-T controls are never clipped.
- f_hi=max(1/D, 0.04*(0.005/0.04)^(t/t_max)); f_lo=0.25*f_hi.
  Up = 0.040*min(1,(fhat-f_hi)/f_hi) only above ceiling.
  Down = -0.025*min(1,(p-0.65)/(1-0.65)) only if fhat<f_lo,
  p>0.65, and qhat>2*sigma. Log-space update includes restoration
  -0.015*(log T-log T_nom), then clips to log bounds.
- Trace counts reversals as flips of a previously flipped bit divided by
  total committed flips, excluding PWM's temporary comparator bits.
  No additional RNG draws. All 1,728 rows are tracked.

## Protocol

All 15 cells: add, 250 steps, dim=64, batch=256, gamma=.95, stagger on,
Kawasaki off, default 10 layers, one Torch CPU thread per cell, PyTorch
2.15.0+cpu. Same harness seeds torch=1234, data=555, counter=7/8,
probe=31337, held=9000. Governor T_0=64, fixed T={12,16,24,32} with
servo off. Best fixed means lowest final probe loss per trainer; its EM and
reversal rate are the paired comparators. EM deltas are percentage points.
For gate 1, compare the global median T to the global median of the
contemporaneous row anchors at step 250; for visits and glued use each
row's contemporaneous layer anchor, inclusive windows.

| Trainer | Floor share @250 | Median T @100 | IQR @100 | Median T @250 | Median T_nom @250 (range) | Visits both sides 50–200 | Within ±2 throughout 50–250 | Final loss | EM | Reversal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain BiVote | 0/1728 (0%) | 37.2872 | 0.0000 | 22.8683 | 15 (12–31) | 0% | 0% | 1.1794 | 7.81% | 49.2705% |
| BiVote+PWM | 0/1728 (0%) | 37.2872 | 0.0000 | 27.8458 | 16 (15–26) | 0% | 0% | 1.1717 | 5.08% | 33.5234% |
| Muon-BiVote | 0/1728 (0%) | 37.2872 | 0.0000 | 21.8009 | 12 (12–21) | 0% | 0% | 0.6592 | 47.66% | 38.3227% |

## Fixed-T sweep

| Trainer | Fixed T | Loss | EM | Reversal |
|---|---:|---:|---:|---:|
| Plain BiVote | 12 | 1.2193 | 4.69% | 56.1032% |
| Plain BiVote | 16 | 1.4440 | 2.34% | 52.7229% |
| Plain BiVote | 24 | 1.2706 | 4.30% | 47.8665% |
| Plain BiVote | **32** | **1.2128** | 5.47% | 45.5173% |
| BiVote+PWM | **12** | **1.1352** | 7.03% | 53.1911% |
| BiVote+PWM | 16 | 1.2014 | 6.25% | 46.3777% |
| BiVote+PWM | 24 | 1.2593 | 6.64% | 40.3182% |
| BiVote+PWM | 32 | 1.2390 | 5.08% | 36.7351% |
| Muon-BiVote | 12 | 0.7727 | 33.98% | 53.4999% |
| Muon-BiVote | **16** | **0.7434** | 36.72% | 49.3028% |
| Muon-BiVote | 24 | 0.8433 | 25.00% | 43.8447% |
| Muon-BiVote | 32 | 0.8625 | 25.39% | 39.1429% |

## Preregistered gates

| Trainer | G1: Floor ≤10%, median ≥12 and within [0.65,1.35]×T_nom | G2: IQR ≥4 and both-side visits ≥5% | G3: Δloss ≤+0.02, ΔEM ≥−1 pp, Δreversal ≤0 |
|---|---|---|---|
| Plain BiVote | **FAIL**: floor and ≥12 pass; 22.8683 > 20.25 | **FAIL**: 0, 0% | **FAIL**: −0.0334, +2.34 pp, +3.7532 pp (reversal fails) |
| BiVote+PWM | **FAIL**: floor and ≥12 pass; 27.8458 > 21.60 | **FAIL**: 0, 0% | **FAIL**: +0.0365, −1.95 pp, −19.6677 pp (loss and EM fail) |
| Muon-BiVote | **FAIL**: floor and ≥12 pass; 21.8009 > 16.20 | **FAIL**: 0, 0% | **PASS**: −0.0842, +10.94 pp, −10.9802 pp |

Kill criteria:

1. Plain floor >25% or median ≤10: **NOT TRIGGERED** (0%, 22.8683).
2. Gate 1 passes only because >90% stay within ±2 of T_nom throughout
   steps 50–250: **NOT TRIGGERED** (0% for all three; G1 fails).
3. Loss >best fixed +0.03: **TRIGGERED** for PWM (+0.0365);
   not triggered for plain (−0.0334) or Muon (−0.0842).

The floor collapse is gone, but the governor induces no row-level threshold
spread at 100 and no row crosses its anchor in both directions. This is a
clean failure; do not promote the governor or retune it to pass.

## Reproduction and tests

```sh
python -m training.experiments.governor_smoke /tmp/governor-results
python -m pytest -q tests/test_micro_lab_variants.py tests/test_equal_bytes_runner.py
python scripts/lean_tests.py
```

Focused suite: **22 passed in 13.73s**, exit 0 (includes all three corrected
golden checksums).

Lean suite: **1072 passed, 21 skipped, 80 deselected, 45 warnings in
422.77s (0:07:02)**, exit 0. Existing exclusions unchanged (4 files and
80 tests from tests/LEAN-DESELECT.tsv).
