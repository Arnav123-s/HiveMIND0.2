# K25 · Keyed sparse binary residual memory

Can a binary decoder reuse a descent direction learned on an earlier encounter with a context? A useful bank should reduce forgetting on fresh text while preserving acquisition and speeding up relearning. The gated pass checks mechanics, cost and behaviour on a pilot panel. It makes no efficacy decision.

## Boundary

Start at W13 `1e560f97c594e63ebd93582db350ea897ac914d1`. [Blueprint v2](https://docs.google.com/document/d/1K2RmpTYexQFIx60u5q-BRE5KE9zMXM0r/edit) §2 explicitly excludes keyed banks from locked v1. Keep this experiment opt-in. No edits to the production ABI, engine, KV cache, store, P3b weights, or W13 trainer. No external model or service. Follow the raw CPU byte interface and checked clocks in §§1, 4–5. This is the training oracle at research scale. A deployment would need a new versioned snapshot including live keys and values, full optimizer and clock state, repacking, invalidation and parity, admission and restart tests. Ordinary Tiny checkpoints omit bank state. Never install this arm in a v1 overlay.

## Mechanism

* For input byte position j≥7, pack x[j−7…j] little-endian into a 64-bit key. Reset at the start of every row. Probe one slot by the SplitMix64 finalizer, resolve collisions by linear probing and compare all eight bytes. Zero is a legal key. Earlier positions and misses return the zero vector. No document IDs, task labels, row offsets, boundary events or future bytes enter the lookup.
* Let h be the width-64 residual after the first two transformer blocks. For a hit, unpack vᵢ = +0.375 for a set bit and −0.375 otherwise. Feed z = h + v into the **entire third block**, final normalization and ordinary tied head. Use this path for both training and scoring. The same loss changes attention, projection gradients, switch votes and optimizer moments. The bank supplies no separate scores or next-byte IDs.
* After the entire ordinary minibatch has finished backward and the optimizer update, write each unknown key once in row-major order. Bit i is 1 iff ∂L/∂zᵢ < 0 at that occurrence. The sign minimizes the first-order change over a fixed-amplitude binary vector. It includes credit from later positions through causal attention during training. Reads use only prior completed batches. Probes and serving never write. The first occurrence wins even inside a batch. No pooling, global decay, resets in T, or replacement.
* Store two little-endian uint64 words per occupied row. The 2²⁴ index slots are uint32 **offsets** into at most 10,485,760 rows. The checked occupancy clock is uint64. The bank reserves 234,881,032 bytes including the index. If the candidate count exceeds the space left, count distinct **missing** keys first. Refuse the entire bank write before mutation only if that count exceeds the remaining space. Reads and ordinary decoder training continue. A later batch can still use any space left. Existing keys cost zero rows. The fixed load ceiling is 5/8. Expected lookup work is constant, linear in a worst-case cluster.
* The 20-book test writes 20 × 911 × 512 random input bytes with independent synthetic descent signs, then regenerates and checks all 9,201,100 eligible codes through the production reader after filling the bank. The first seven outputs of every row must remain zero. Separate tests cover exact collisions, duplicate conflicts, zero keys, full admission refusal and shared suffixes. This proves physical recall under this load. Identical eight-byte contexts with conflicting meanings alias by design. A stale direction can become harmful as the decoder moves. Unseen contexts cannot benefit directly. The separate behavioural check below measures what survives as the decoder changes.

## Protocol

Use the two-book K24 protocol from `bf153b2552d6282e439ae48e2b4d1d8ddeb0ca11`, including its verified K11 manifest, data loader and Linux meter adapted here. Train Tiny(3,64,4 heads), rotary attention, FP32 shared tensors, 147,456 binary switches, locked fast BiVote, NS-3, governor and detached margin-gated loss. Hold the terminal learning rate after tick 416. Use the W13 AdamW single-tensor arithmetic with one shared uint64 clock for synchronous parameters. Store the bounded ±127 switch evidence as int64 between ticks. Global step, flip count, fresh targets and bank occupancy are uint64. Refuse prospective training clock overflow before mutation. Test the 2²⁴ boundary, signed boundary, maximum and stock parity.

Use [the pinned Gutenberg ZIP](https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/gutenberg.zip), SHA-256 `2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611`. Verify every member. A is Emma and B is the King James Bible. Each update uses two 513-byte rows sharing one byte, 1,024 fresh targets. No wrap. Separate the training, pilot and reserved panels.

| Stage | Start byte | Updates | Measurements |
|---|---:|---:|---|
| Initial | — | 0 | A0 and B0 |
| A | 0 | 256 | A240, AA and AB before intervention |
| B | 0 | 160 | BA and BB |
| A continuation | 262144 | 32 | A at return steps 8, 16, 24 and 32 |

The second letter is the scored book. Score all 32,768 targets in 64 disjoint 513-byte rows, including cold starts, FP64 log-softmax on FP32 logits, bits per byte (bpb), top-1 with lowest ID on ties. Pilot starts at 320000, reserved evaluation at 408005. Check state purity, packed hits, hashes and identical 458,752-target tapes. Drop pilot scores after integrity checks.

### Arms

* **S** is stock from the first update. **T** writes gradient signs and keeps the bank throughout.
* **R** and **H** follow T through AA and AB. Require equality of T/R/H trajectory hashes, state, 16 loss/flip bins and pre-seam probes. Erase only R’s bank and shuffle H’s values once with the private NumPy generator seeded at seed + 50000. Require ≥95% of values changed. Continue ordinary training for all arms.
* **F** uses the same key, table, insertion order, first-sight timing, read path and ±0.375 as T. Instead of the sign of a gradient, store the SplitMix64 finalizer of (key + 0x9e3779b97f4a7c15) modulo 2⁶⁴, once per new key. The seam leaves F untouched. The value is independent of the learner and its RNG. This tests whether any stable per-key embedding would suffice.
* Require identical ordered key hashes, occupancy and panel hit counts for T/H/F, unchanged surviving rows, no backbone changes at intervention, distinct S/T/F learned states after A and five distinct backbones after B.

The twelve paired seeds 4101–4112 use STFRH, TRSHF, RHTFS, HFRST, FSHTR, HRFTS, FHSRT, SFTHR, TSRFH, RTHSF, STFRH and TRSHF in order. Every position and directed predecessor occurs two or three times per arm. Use a fresh serial worker for each arm, seeded for initialization and with seed + 1 for rounding. No seed selection. Only the separately invoked offline evaluation can score reserved panels for efficacy. It requires a fresh preflight and live pilot admission.

## Decision table

`decide` rechecks the raw records before any effect or cost ruling. Missing, mismatched, unaudited, interrupted, nonfinite, pilot or weak evidence means **INCONCLUSIVE**. In every stock seed require ≥128 acquired A targets (wrong at A0, right at A240 and AA), ≥32 lost at BA and lost/acquired ≥3%. Define D = BA − AA in bpb. Require stock D ≥3% of AA in every seed, lower bound on stock D ≥0.030 bpb and mean stock A0−AA and AB−BB gains each ≥0.050 bpb. Define G = BA − mean(return8, return16, return24, return32) in bpb within each arm.

Rows 1–27 reproduce the original tests in reducer order. Each of S/R/H supplied three retention, two relearning and four plasticity lines. Rows 28–36 add F with the same thresholds as the other bank controls. Each expression is evaluated **within seed**. Higher favours T. Scores are bpb except for top-1 fractions. The original KILL allocation was .05/27 on every original row.

| # | Reducer key | Signed contrast | Floor | New KILL allocation |
|---:|---|---|---:|---|
| 1 | `BA_S` | BA_S − BA_T | 0.030 | .01 |
| 2 | `BA_R` | BA_R − BA_T | 0.010 | .01 |
| 3 | `BA_H` | BA_H − BA_T | 0.010 | .01 |
| 4 | `forgetting_S` | D_S − D_T | 0.010 | .01/26 |
| 5 | `forgetting_R` | D_R − D_T | 0.010 | same as BA_R |
| 6 | `forgetting_H` | D_H − D_T | 0.010 | same as BA_H |
| 7 | `relative_S` | 0.97 D_S − D_T | 0.000 | .01/26 |
| 8 | `relative_R` | 0.97 D_R − D_T | 0.000 | .01/26 |
| 9 | `relative_H` | 0.97 D_H − D_T | 0.000 | .01/26 |
| 10 | `return32_S` | return32_S − return32_T | 0.010 | .01/26 |
| 11 | `return32_R` | return32_R − return32_T | 0.010 | .01/26 |
| 12 | `return32_H` | return32_H − return32_T | 0.010 | .01/26 |
| 13 | `recovery_S` | G_T − G_S | 0.005 | .01/26 |
| 14 | `recovery_R` | G_T − G_R | 0.005 | .01/26 |
| 15 | `recovery_H` | G_T − G_H | 0.005 | .01/26 |
| 16 | `AA_bpb_S` | AA_S − AA_T | -0.020 | .01/26 |
| 17 | `AA_top1_S` | AA top1_T − AA top1_S | -0.005 | .01/26 |
| 18 | `BB_bpb_S` | BB_S − BB_T | -0.020 | .01/26 |
| 19 | `BB_top1_S` | BB top1_T − BB top1_S | -0.005 | .01/26 |
| 20 | `AA_bpb_R` | AA_R − AA_T | -0.020 | fixed at zero |
| 21 | `AA_top1_R` | AA top1_T − AA top1_R | -0.005 | fixed at zero |
| 22 | `BB_bpb_R` | BB_R − BB_T | -0.020 | .01/26 |
| 23 | `BB_top1_R` | BB top1_T − BB top1_R | -0.005 | .01/26 |
| 24 | `AA_bpb_H` | AA_H − AA_T | -0.020 | fixed at zero |
| 25 | `AA_top1_H` | AA top1_T − AA top1_H | -0.005 | fixed at zero |
| 26 | `BB_bpb_H` | BB_H − BB_T | -0.020 | .01/26 |
| 27 | `BB_top1_H` | BB top1_T − BB top1_H | -0.005 | .01/26 |
| 28 | `BA_F` | BA_F − BA_T | 0.010 | .01 |
| 29 | `forgetting_F` | D_F − D_T | 0.010 | .01/26 |
| 30 | `relative_F` | 0.97 D_F − D_T | 0.000 | .01/26 |
| 31 | `return32_F` | return32_F − return32_T | 0.010 | .01/26 |
| 32 | `recovery_F` | G_T − G_F | 0.005 | .01/26 |
| 33 | `AA_bpb_F` | AA_F − AA_T | -0.020 | .01/26 |
| 34 | `AA_top1_F` | AA top1_T − AA top1_F | -0.005 | .01/26 |
| 35 | `BB_bpb_F` | BB_F − BB_T | -0.020 | .01/26 |
| 36 | `BB_top1_F` | BB top1_T − BB top1_F | -0.005 | .01/26 |

### Bounds and power

Use the paired mean and sample SE = sample SD / √12. Student t has 11 degrees of freedom. With valid evidence and product limits satisfied, **PASS** requires every one of the 36 lower bounds (mean − 1.795884818704044 SE) to meet its own floor, including F. The original intersection-union test and equality rule stand. Any product limit violation or any tested upper bound strictly below its own floor gives **KILL**. Otherwise the result is **INCONCLUSIVE**. Keep retention, relearning, plasticity and cost separate. Never pool positions as independent observations.

The family-wise one-sided KILL budget remains .05. The identical pre-seam AA scores make four R/H plasticity contrasts constant and the two R/H absolute forgetting contrasts exact duplicates of their BA comparisons. Those six rows remain in PASS. The four direct BA contrasts each get .01 (upper = mean + 2.7180791838138627 SE). The other 26 distinct tests share .01 (upper = mean + 4.59656489954665 SE). Weighted Bonferroni controls the union without assuming independence. This increases power to reject zero BA benefit at the expense of power to reject isolated secondary shortfalls.

For a zero sample mean and paired SD equal to the BA floor, the old upper was 1.05881 times the floor. The new upper is 0.78464 times the floor. At 0.010 bpb this moves 0.01059 to 0.00785, and at 0.030 it moves 0.03176 to 0.02354. The 12-pair regression case exercises each control in isolation. With independent normal seed differences, true mean zero and population SD equal to the floor, per-comparison KILL power goes from 46.5% to 75.9% (noncentral t CDF at minus the critical value, df 11, noncentrality −√12). This is a design calculation. Actual variance is unknown. At sample mean zero, a sample SD ≥1.27447 times the floor can still leave the BA line inconclusive.

## Behaviour and storage

The [256-update record](../results/k25-keyed-sparse-retention/gated/divergence.csv) replays S and T on seed 4101. Count prior bank hits before the update and compare installed model parameters, switches, vote evidence and the complete common state after it. The common digest excludes the bank. Parameter differences use FP32 subtraction and an FP64 L2 norm. The count of differing switches is a Hamming distance, independent of the number of flips made by either learner.

The [behavioural diagnostic](../results/k25-keyed-sparse-retention/gated/retention.json) trains T on A, fixes the same 32,768 Emma pilot targets and tracks bpb, top-1 count and retained members of the A0/A240/AA acquisition cohort. It then trains 32 updates per text through the 16 other verified texts in manifest order, excluding A and B. Each probe checks the original A rows. Synthetic writes through the real bank bring occupancy to 9,201,100 and then within 32 × 1,010 rows of capacity. This isolates occupancy from decoder drift. Run 32 fresh B updates there, fill exactly to capacity and run 32 further B updates. The ceiling is 10,485,760 / (911 × 505) = 22.7924 synthetic book equivalents. Occupancy equivalents count distinct rows. The diagnostic uses short real-text segments and one seed, so it cannot establish comparative efficacy over 23 complete novels.

## Resources and reproduction

Linux, little-endian, C++17, Python 3.12, NumPy, CPU-only Torch and pytest. Pin one CPU and one thread per process. No swap or GPU. The private hash kernel compiles locally in a temporary directory. The supervisor charges process-tree CPU, elapsed wall and kernel peak RSS including child high-water marks. Refuse ≥10,000,000,000 bytes. Train latency covers staging through completed updates and memory writes. Audit hashes and scoring are excluded from those clocks.

Preflight adds a paired high-load benchmark to the isolated-arm cost checks. Physically write 9,700,000 synthetic rows to T, warm both models for 32 A updates, then time the rest of the pilot tape. For each matching request alternate S-first and T-first in the cycle ST, TS, TS, ST. After B and after return separately warm 128 and measure 384 single-row 512-byte forwards per arm alternating A/B. Use monotonic wall nanoseconds, with block totals for 16 updates or 32 forwards. Require pooled T/S and mean paired block T/S ≤1.15 for timed A+B, B, all timed training and combined forwards. Preserve both isolated-arm ratios across seeds for the same four clocks. Count setup, compilation, high-load timing and integrity work in the total cost.

Use one set of host-independent ceilings. CPU <10,800 s, wall <12,600 s, each isolated arm <240 CPU s, setup including preflight and pilot <1,500 CPU s. Project each aggregate as incurred + 1.10 × 12 × measured five-arm pilot seed + 1 s. For each arm charge 1.35 × max(measured CPU, non-update CPU + 7 × first 64 updates' CPU). Require >2.2× headroom on every local projection when accepting a build. Future admission uses the same absolute caps. No hostname overrides. Default external setup allowance is 15 s on each clock.

For this gated pass, use a fresh output directory and set K13_ARCHIVE to the verified ZIP. The preflight pins itself. For the diagnostic commands set CORE to a single available CPU.

```sh
python -m training.experiments.k25 PREFLIGHT --archive "$K13_ARCHIVE" --out runs/k25-check
taskset -c "$CORE" python -m training.experiments.k25.divergence "$K13_ARCHIVE" runs/k25-check/divergence.csv
taskset -c "$CORE" python -m training.experiments.k25.retention "$K13_ARCHIVE" > runs/k25-check/retention.json
```

The original four-arm pilot receipt belongs to `cce4b8f`. Its projection does not admit the five-arm design.
