# SPEC — {0,1} Binary Arm (binary-arm-2026-12-01)

**Status (2026-12-01, post-pivot):** binary is the MAIN LINE (Arnav 17:22/17:40 PT).
Ternary is parked; its Colab number (layered held BPB **1.8573**, 80 min, T4) is a
reference yardstick only. The 80-minute binary run fires later, on the parent's
call — this spec's job is the best binary configuration **proven at small scale**
plus the improvement log. Design input: `../binary-consult-neon-2026-12-01.md`
(Route A + BiVote-8). All numbers below are measured in this directory unless
marked *derived* (closed-form arithmetic, formula validated against the Colab
harvest record — see §5).

Originals untouched: `../scratch-2bit-run-2026-12-01/` and
`../bitnet-lab/train.py` were never modified. Everything here is a copy + additions.
Copy integrity: the copied harness running the ternary layered arm reproduces the
original harness exactly at init (held 8.194 = 8.194, same seed/data/config).

---

## 1. The mechanism (Route A, per the consult)

Per BitLinear layer, effective weights are **W_eff[i,j] = α_i · B_ij + β_i**,
B ∈ {0,1}, with **per-row** learned α_i > 0 (exp-parametrized) and β_i
(AdamW, lr 3e-4). Forward identity (rung a, verified): y = α·(Bx) + β·S(x),
S(x) = per-token input sum — the β term costs one O(d) reduction per token,
+0.39% FLOPs at 768×768 (consult §2). At β_i = −α_i/2 the layer is *exactly*
bipolar {−α/2, +α/2}; learned β is strictly more expressive (rows can go
excitatory {0,α} or inhibitory {−α,0}).

**Route D (optional, implemented, flag `--route-d`):** W_eff = h_j·(α_i·B_ij + β_i),
h_j = exp(log_h_j) a learned per-column scale (+0.003 B/wt state).

In the chassis this runs through a binary branch added to the copied
`BitLinear.forward`: quantize z = (w − β)/α → round/clamp {0,1} → α·z + β,
wrapped in the same ease-blended STE the ternary branch uses. On-grid weights
make it an identity, exactly as in the ternary arms.

## 2. The trainer (BiVote-8, consult §3, implemented as `CH.BiVote`)

- Evidence: gt = clip(−g / rowRMS(g), −3, +3) per row (g = ∂L/∂W_eff; voting
  on ∂L/∂B is identical after row-RMS normalization since α_i > 0 is a
  positive per-row constant).
- Leaky int8 counter: e ← SR_int8(γ·e + η·mult_l·gt), γ = 0.95, η annealed
  12 → 1.5 over run progress. **Stochastic rounding is mandatory** (without
  it, sub-0.5 updates truncate to zero and training freezes — consult).
- Schmitt flip at τ = 64: B=0 & e ≥ +64 → B=1, e ← +32; B=1 & e ≤ −64 →
  B=0, e ← −32. (96 units of opposing evidence to flip back.)
- Per-layer flip governor: step flip fraction ρ > 0.015 → mult ×0.85;
  ρ < 1e-5 after 20% progress → mult ×1.05.
- Init: α_i = 2/√n, β_i = −1/√n (bipolar He init), B = sign of FP init
  (Bernoulli(0.5) marginally), e ~ U(−32, 32).
- AdamW: shared chassis params lr 1e-3; α/β(/h) lr 3e-4 (consult). Betas (0.9, 0.95).

**State, exact (lab convention):** int8 counter 1 B/wt + packed bit 1/8 B/wt
+ fp32 α/β = **1.1328 B/wt** at full scale (96,215,040 B for 84,934,656 linear
weights, *derived*); Route D **1.1359 B/wt** (96,473,088 B). References:
ternary Direct 1.25 B/wt, Layered 2.5 B/wt, FP32 STE-AdamW 12 B/wt.

## 3. The ladder — what was proven, rung by rung

**(a) Layer math — PASS.** Three identities on random data (64×48, 256 tokens):
S(x)-trick vs explicit W_eff matmul max err 4.8e-07; bipolar equivalence at
β = −α/2 max err 6.0e-07; chassis binary branch vs explicit Route A reference
(with the chassis int8 activation quant) max err 2.4e-07. (`rung_a_layer_math.py`)

**(b) One layer learns — PASS.** A single BiVote BitLinear (32×32) fitting a
fixed Route A teacher layer: eval MSE **1.7256 → 0.0170** (101×) in 300 steps,
recovering **99.6% of the teacher's exact bits**. (`rung_b_one_layer.py`)

**(c) Micro-lab tasks — COMPLETE for BiVote; verdict MIXED** (frozen suite
`../micro-lab-2026-12-01/`: add/sub/mul/logic/copyrev, exact-match scoring,
dim 64, 500 steps). BiVote: best loss of every counter trainer on add
(1.5871 vs routeA-counter 1.7792, ternary 1.9578) and the family's only
real exact-match signal (logic 0.0977) — but STE (0.2955) beats the whole
counter family by ~5× at this budget, so the rung is not passed and
binary-vs-ternary at micro scale stays unresolved until a 2,000-step cell
runs. Full tables, the ste exact-match record inconsistency, and next
tests: §6.

**(d) Full-chassis smoke — PASS.** Same pipeline/held set as every arm
(6 MB smoke stream, fixed 256-block held tail), dim 128, 2 layers, batch 4,
150 s train budget, seed 0:

| config | init held | final held | steps |
|---|---|---|---|
| BiVote-8 (γ .95, τ 64) | 7.9015 | **6.3347** | 14 |
| BiVote-8 + Route D | 7.9015 | **5.1475** | 27 |
| BinaryDirect learned v8 (best counter variant) | 8.2538 | 6.3582 | 21 |
| BinaryDirect learned v16 | 8.2538 | 6.8179 | 13 |
| BinaryDirect fixed v16 | 8.2538 | 6.7215 | 17 |
| BinaryDirect none v16 (no offset) | 8.2538 | 6.7499 | 15 |
| BinaryDirect row v16 (per-row q, shared scale) | 8.2538 | 6.7397 | 15 |
| BinaryDirect learned v32 | 8.2538 | 7.0794 | 9 |
| BinaryDirect learned v16 @ dim 180 (equal-bytes analog) | 8.1432 | 6.5324 | 12 |
| (context) ternary layered, same config | 8.194 | 7.694 | 3 |

## 4. Improvement log — what each change bought

1. **Offset mechanism (BinaryDirect variants):** at smoke scale, learned /
   fixed / per-row / no offset are within noise of each other (6.72–6.82 at
   v16, step counts 13–17). Honest read: the offset is *not yet* the
   discriminator at 15 steps on a 2-layer toy — early learning is carried by
   the shared FP parts. Its value is a longer-horizon question (the consult's
   C2 probe design: 15-min arms). Not claimed either way.
2. **Flip threshold (counter trainer):** lower votes → better held at equal
   wall-clock (v8 6.358 < v16 6.818 < v32 7.079). Direction is mechanistically
   expected (flips are the only way bits learn; v32 barely flips in 150 s),
   but step counts varied (9/13/21) under shared-CPU load — treat as
   directional, not a tuned optimum.
3. **BiVote-8 over the plain counter:** better init (7.9015 vs 8.2538 — the
   He-scaled bipolar init, a real mechanistic advantage, not training) and
   the best final (6.3347 in 14 steps vs the counter's best 6.3582 in 21).
   Row-RMS votes + leak + Schmitt hysteresis replace the median gate +
   saturate/reset; rung (b) shows the dynamics can recover a teacher's bits
   almost exactly.
4. **Route D (column scale h_j):** headline 5.1475 vs 6.3347 — BUT it ran 27
   steps vs 14 in the same 150 s (machine contention differed; per-step
   rates 0.102 vs 0.112 held/step are within noise). **Not proven better
   per-step.** Kept as a variant, not promoted — next discriminator is a
   fixed-step (not fixed-wall-clock) comparison.
5. **Width at equal bytes (smoke analog):** dim 180 (1.978× linear weights
   of dim 128) reached 6.5324 in 12 steps vs dim-128 learned-v16's 6.8179 in
   13 — faster per-step progress at ~equal packed bytes, consistent with the
   capacity-per-byte claim. Directional only (toy scale, load variance).

**Confounds, stated plainly:** this VM is shared/throttled (~1.5 cores), so
equal-wall-clock smokes got unequal step counts; all smoke comparisons are
directional. Fixed-step comparisons on Colab are the remedy, and the
micro-lab (fixed steps, exact match) is the cleaner small-scale judge.

## 5. Full-scale configuration (ready to fire on the parent's call)

Chassis: 12 layers, VOCAB 256 raw bytes, CTX 512, rotary, batch 12, 80 min,
same FineWeb-Edu stream + fixed held tail as the ternary runs.

- **Equal-params:** dim 768 → 85,645,824 total params, 84,934,656 linear
  weights, packed weights 10,616,832 B (0.51× the ternary 2-bit packing).
- **Equal-bytes:** dim 1088 → 171,466,624 total params (*derived*; formula
  reproduces the dim-768 record exactly), 170,459,136 linear weights,
  packed 21,307,392 B vs ternary's 21,233,664 B (**+0.35%** — equal bytes).

```
# in this directory, on Colab (T4), after the data download cell:
python run_binary.py --arm bivote --dim 768  --layers 12 --batch 12 --minutes 80 --out /content/bin768
python run_binary.py --arm bivote --dim 1088 --layers 12 --batch 12 --minutes 80 --out /content/bin1088
# Route D variant (unproven per-step — see log #4):
python run_binary.py --arm bivote --route-d --dim 1088 --layers 12 --batch 12 --minutes 80 --out /content/bin1088d
```

Reference line (parked ternary, same pipeline): layered held BPB **1.8573**.

## 6. Rung (c) micro-lab results — BiVote cells COMPLETE; verdict MIXED

Cells run on the frozen suite (`../micro-lab-2026-12-01/`, dim 64, bs 256,
500 steps, exact-match on 256 held examples; records in that suite's
`results.json`). My runner completed all 5 bin-bivote cells + add/bin-routeA,
then was killed (SIGTERM) during the remaining routeA cells; the `/ste/`
invocation never ran under my script — the ste/ternary/raw/half/center
records below are the sibling builder's stage-A cells in the same file.

**bin-bivote, all five tasks (this build):**

| task | exact match | final train loss | flips | bit balance |
|---|---|---|---|---|
| add | 0.0 | 1.5871 | 56,734 | 0.5045 |
| sub | 0.0 | 1.4644 | 56,531 | 0.4994 |
| mul | 0.0 | 1.6243 | 56,865 | 0.5052 |
| logic | **0.0977** | 0.5156 | 62,077 | 0.5024 |
| copyrev | 0.0 | 2.9332 | 57,172 | 0.4978 |

**add task, every trainer (sibling cells, same budget):**

| trainer | exact match | final train loss |
|---|---|---|
| ste (FP master yardstick) | 0.7266 * | 0.2955 |
| **bin-bivote** | 0.0 | **1.5871** |
| bin-routeA (plain counter, Route A weights) | 0.0039 | 1.7792 |
| bin-half | 0.0117 | 1.8344 |
| bin-center | 0.0039 | 1.8510 |
| bin-raw (no offset) | 0.0039 | 1.8661 |
| ternary (Direct counter) | 0.0078 | 1.9578 |

\* Record inconsistency flagged, not hidden: an earlier add/ste record in
this file read EM 0.0195 at the *identical* probe loss 0.2955; the current
file reads 0.7266. The trained model should be deterministic (same seeds),
so the exact-match evaluation itself likely changed between the sibling's
runs. The loss comparison (the load-bearing one here) is unaffected.

**Verdict: rung (c) NOT passed at 500 steps — but the ordering is
informative.** (i) Every counter/vote trainer, ternary included, sits at
loss 1.59–1.96 on add vs STE's 0.2955: at 500 steps the whole counter
family is timescale-starved (BiVote flipped 0.38×/weight over the cell;
STE moves every weight every step), so this budget cannot separate
"binary is weak" from "counters are slow". (ii) Within the counter family,
**BiVote-8 has the best add loss** (1.5871, ahead of routeA-counter 1.7792
and ternary 1.9578) and the family's only real exact-match signal
(logic 0.0977). (iii) Exact-match ≈ 0 for every counter trainer on
add/sub/mul/copyrev — no counter configuration is close at this budget.
Cheapest next tests, in order: (i) bivote + ternary cells at 2,000 steps
on add/logic (does the counter family close on STE at its own timescale?);
(ii) η0 12 → 24 and γ 0.95 → 0.92 (faster evidence turnover); (iii)
stage-B γ/τ sweep. Until (i) runs, "binary vs ternary" at micro scale is
UNRESOLVED — what is resolved is BiVote ≥ the other counters, STE ≫ all
counters at 500 steps.

## 7. Fairness notes (explicit, per standing rules)

- Same data pipeline, same held set, same seed, same chassis for every arm
  in this directory. Nothing about the data path differs between arms.
- Mechanisms BiVote has that the ternary arms do not: per-row α/β (Route A
  is the binary arm's *definition*, the counterpart of ternary's per-layer
  scale), a two-group LR (shared 1e-3 / αβ 3e-4, consult-specified; ternary
  arms use a single 1e-3), He-scaled bipolar init (vs sign·mean|w|), and
  stochastic rounding in the counter. Each is flagged here rather than
  hidden; the consult's protocol answer is equal *tuning budget*, and the
  micro-sweeps (γ, τ) are the next rung before any big run.
- BinaryDirect (the first build) is retained as the compared variant family:
  per-layer scale + sigmoid-bounded offset ratio, median-gated counters —
  the consult's C2-style shift probe at smoke scale.
- Next improvements in queue (per Arnav's build order — keep pushing):
  fixed-step Route D vs plain BiVote discriminator; γ ∈ {0.92, 0.98} and
  τ ∈ {48, 96} micro-sweeps (micro-lab stage B); BiVote-16 counter-precision
  diagnostic if int8 noise is suspected; Centered-RMSNorm before Q/K/V/Up
  (consult Route B hybrid).
