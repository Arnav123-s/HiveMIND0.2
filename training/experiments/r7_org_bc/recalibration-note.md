# R7 recalibration · Organization #12, phases B/C

Build only on `revival/r7-org-bc-recal` from `revival/r7-org-bc` at
`bc7c0778f8740498bf816ff6a48e48e08eef6381`. The original CPU vote harness
remains pinned to `0280e1adb7178a418d8508bb14fea0ec1e47cb54`.

## Why change B training exposure?

The 2026-12-11 [run return](https://docs.google.com/document/d/12qWzalrJ3O2RcIfEy5hZiuzsTwDu6RkZ/edit)
was UNRESOLVED. Only 4/8 R seeds qualified. At the inclusive ceiling, R can
get 54 of 60 exceptions right. Seeds 83, 97, 149 and 179 got 57, 56, 56 and
55 respectively. The [original report](https://docs.google.com/document/d/1eNVerWFMceWlRLCQ1X3fah1M1yw8ePP_/edit)
places their first 90% crossings at B rows 486, 842, 676 and 941. The pilot
alone missed this saturation risk. No performance comparison came from that run.

Each exception adds a unique two-bit cue to a familiar A class and changes
the label to the next class. Inactive motifs always use a nonmatching
pattern. A proposal containing both cue wires can therefore be very specific,
even though its two extra bits narrow coverage. On a mistaken exception,
one four-wire draw contains the pair with probability 6/496. Across 128
draws the chance of at least one such candidate is about 78.9%
(`1 − (1 − 6/496)^128`), versus 31.7% on 64 wires. This measures proposal
opportunity only. The prefix score and guard still determine acceptance.
With 75 examples per cue, R had many opportunities to accumulate votes.

## One fixture change

B training now contains **160 exceptions instead of 300** in 1,000 rows.
Forty examples per class give roughly the previous exposure by row 533,
near the middle of the old learning curve. This is a design estimate.
The lower prevalence also increases competition from stays in the prefix.
There is no measured guarantee that R will stay in band.

Before setting selectors, motifs or labels, convert 35 exceptions per
class into ordinary stays and retain the final shuffle. The same RNG draws
preserve the other eight splits for a given seed. Guard and assessment
remain at 30/100 and 60/200, deliberately richer in exceptions than training.
All arms see this same shift. There is no label noise, clipping, scheduled
exception placement or change to A or C generation. Learned B state can
still affect C. The 32-wire test retains the 6.3× distractor reduction
(38 → 6), limiting generalization to this dense synthetic setting.

## Design and budget

Use the first nine consecutive primes above 179, without screening outcomes.
Pilot **181** is excluded. The main grid is **191, 193, 197, 199, 211, 223,
227, 229**. The fallback uses the first six through **223**. No prior
pilot or main seed recurs. The first six use each arm order once.

The hard cap is **3,353 s** (0.93139 CPU-hour rounded). Taking the longer
reported prior duration, floor(3,600 − 246.2) also respects the requested
0.932-hour ceiling. The 288 s pilot and 60 s analysis reserve are inside it.

All six [gate fixes](https://docs.google.com/document/d/1SkujBmA0hDXeRZkZoGP4Vvjroszlm7-l/edit)
remain. Retention uses lower bounds alone for PASS. A single excluded pilot
controls the eight/six choice. R uses the shared proposal path at width four.
Candidate RNG keys include seed, phase, example and candidate, with actual
2/4/6 proposals and accepts logged by third. The R validity counts and
distractor disclosure are unchanged. All arms restore the shared A state.
P must beat both R and H, which shuffles P's whole profiles within each
phase. Early two-wire alignment could help P, but the ordering effect remains
an empirical question. A win alone cannot establish late six-wire efficacy.

Primary is the equal-weight mean of B-exception and whole-C checkpoint
means at rows 250, 500, 750 and 1,000. Use paired two-sided 95% Student-t
intervals over seeds (df 7 or 5) for P−R and P−H. Retention endpoints are
A after B, A after C and B after C. One allowed R failure stays in the
intervals. The pilot contributes no observations.

## Frozen notebook lines

Validity: Verify identical A-state and data/split hashes within every triple. Require ≥7/8 R seeds (≥5/6 on fallback) with A-end ≥60%, B-exception and whole-C ends each in [40%, 90%] and each ≥5 pp above its own start. Use all selected seeds in one paired look. Failed validity gives UNRESOLVED without intervals.

Validity (calibration): Exclude pilot 181 (R/P/H, ≤288 s including setup). Require complete pairing, all arms within limits and R learnable. Choose eight if max charged pilot arm wall ≤120 s and the projection fits, else six if it fits. Require elapsed + 3 × n × max pilot wall + 60 ≤ 3353 s. Otherwise stop UNRESOLVED.

Validity (resources): One named CPU, one thread, zero GPU. Setup, pilot, grid and analysis share 3353 s (≤0.932 CPU-hour). Charge A to each arm. Require ≤180 s wall and peak RSS <10,000,000,000 bytes per arm. A logged main P-only breach is eligible for KILL only with both controls within limits, verified pairing and full-grid R validity.

PASS: Against each control, the primary gain's 95% lower bound is ≥+3 points. Mean gains on B and C separately are nonnegative. At all three retention endpoints, the P−control difference's 95% lower bound is ≥−2 points. P's median paired training-time ratio is ≤1.10 against each control. Every P run finishes within 180 s end to end and below 10,000,000,000 bytes peak RSS.

KILL: Either control rules out the material gain (primary 95% upper bound <+3 points), or any retention endpoint's upper bound is <−2 points against either control. Also kill for this CPU budget if P exceeds the 1.10 median time ratio against either control. A logged P-only time/RAM breach with both matched controls inside their limits is sufficient for a resource kill, even when that P run has no final accuracy. A win over R with a ruled-out gain over H closes the ordering claim.

UNRESOLVED: Any other interval pattern, shared resource failure, incomplete pairing for reasons other than the specified P-only breach, or exhausted overall budget. Publish all eight seed results or identify missing pairs (all six on the fallback). No replacement seeds, changed floor, extra looks or post-run threshold selection.

## Build verification

Run from the checkout root.

```sh
python -B -m training.experiments.r7_org_bc.check_build
OPENBLAS_NUM_THREADS=1 python -B -m training.experiments.r7_org_bc.check_preflight
```

The first check audits the notebook, pinned sources and protocol. The second
uses non-record fixtures and fabricated decision records only. A separate
comparison against the parent generator on seeds 5001–5003 found exactly
140 changed B training rows per seed and identical hashes for all other
splits. The notebook ships with `RUN_R7 = False`. No recalibrated pilot,
main training, timing measurement or performance verdict was produced.
