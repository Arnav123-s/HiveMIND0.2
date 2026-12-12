# K21 · Price a switch flip by its weight change

**Frozen before implementation.** Can redistributing vote strength within a binary matrix improve held-out compression on the second book? One intervention, two arms, one primary endpoint. This is a CPU screen of training dynamics. A pass would justify an independent wider test on different authors. It would establish neither transfer nor a new champion.

## The mismatch

In the Wave 3 trainer, flipping bit Bᵢⱼ changes the installed weight Wᵢⱼ = αᵢBᵢⱼ + βᵢ by ±αᵢ at fixed row parameters. AdamW changes that distance every step. BiVote normalizes the orthogonalized gradient to unit row RMS before clipping. After that, rows in a matrix have the same nominal step even when a crossing in one row moves the weights much farther. The flip governor sees counts alone.

A stock probe on the first 128 *Emma* updates (seed 977) found α/α₀ from 0.530 to 1.535 across 1,728 rows. A bit at the high end moves about 8.4 times as far in squared weight distance as one at the low end, relative to their respective initial scales. That spread motivates an experiment. It says nothing about the direction of the bpb effect.

## One change to BiVote

Use the α installed for the current forward, before AdamW. For each matrix independently, compute these FP32 row vectors using its frozen initial scale α₀.

    xᵢ = (αᵢ / α₀ᵢ)²
    uᵢ = 1 / (1 + xᵢ)
    gᵢ = 1 + (2/3) (uᵢ − mean_rows(u))
    vᵢⱼ = clip(−NS3(∇W L)ᵢⱼ / row_RMSᵢ, −3, 3)
    e*ᵢⱼ = (1 − 0.02 s) eᵢⱼ + η M ((vᵢⱼ gᵢ) s)

Multiply the clipped vote in place by g before the inherited margin factor s. No second clip. Use stock stochastic rounding, clamp to [−127,127], then flip 0→1 at evidence ≥64 or 1→0 at ≤−64, resetting to +32 or −32 respectively. Every crossing commits. Keep the same uniforms, int8 counters, τ, reset, NS3, raw α/β gradients, optimizer groups, loss and global schedule η = 12 − 10.5 t/768. The stock multiplier M still drops by a factor 0.85 above a 1.5% flip rate and rises by 1.05 below 0.001% after 20% progress.

For relative scales (½, 1, 2), g = (1.2, 1, 0.8). In real arithmetic its matrix mean is one and ⅓ < g < 5/3. The coefficient leaves a maximal late vote at M=1 above the leak at evidence 63 even at the lower bound (1.5s > 1.26s). A depressed governor or weak gradients can still stall crossings. All rows keep voting. The uniform initial scale gives an identical first update.

The inverse cost u softens the penalty near zero. At fixed mean multiplier, mean(xg) − mean(x) = (2/3) Cov(x,u) ≤ 0 since u decreases with x. This shifts nominal vote strength toward smaller jumps. It might reduce needless disruption of predictive features while letting smaller switches refine byte probabilities. This argument assumes flip rate responds linearly to gain. Real counters have thresholds, saturation and feedback. Big jumps might be the useful ones. Small rows might churn, the governor might compensate, or the effect may be too small. The mean constraint preserves neither flip count nor vote norm. Report flip counts and switch hashes at both boundaries. No tuning from diagnostics.

[STATE-DIGEST](https://docs.google.com/document/d/1oI_XfD61biqu2kvB1UknvuKgD_3szaLY/edit) records mixed optimizer state even at micro scale. [LEDGER](https://docs.google.com/document/d/1kKL7cs7v7N6xiT-N5cqwSiIu6S4U5gXR/edit) reopens storage in switches on a short horizon. K16 (52816b6) records K13's successful restoration and failed lock. K21 carries no saved pattern, examples, protected set, admission decision, keys, new votes, links or auxiliary task. It changes neither positions, tying, model capacity nor decoding. K15's proposed row projection subtracts bit-class means before NS3. Here signs and within-row ratios of clipped votes survive. There is no recomputation of α/β, noise injection, new reset, flip servo or exposure schedule.

## Matched test

Isolated from main 95ad061. Materialize pinned Git objects for train.py (d2504bd) and K13 corpus verification (a892d07). Verify the K11 manifest, raw NLTK Gutenberg ZIP, all 18 members and stream digests. Use K18's capability tape (bf75b86) and K16's paired-state and validity discipline. The capability trainer uses physical scales and int8 evidence, unlike K16's retention harness.

* Use **24 matched seed pairs**, 2101 through 2124 in order. Each arm gets a fresh process on the same single pinned logical CPU, one Torch thread, deterministic CPU FP32. Seed Torch and BiVote with the pair seed. Verify identical initial model, scales, offsets, optimizer, switches, counters, governor and RNG hashes. Require frozen training and panel hashes.
* Run Tiny(3,64), four heads, tied 256-byte classifier, stock rotary tables, margin loss, fast sync and batched NS3. Train 384 steps on A (*Emma*), then 384 on B (*Persuasion*), t = 0…767. Carry all learner state. Restart each source at zero. Each 16 × 64 batch predicts 1,024 successive targets. Use offsets 1…393216 once per book. No wrap or cross-book context.
* Each panel comprises 256 disjoint 65-byte rows in [408005,424645), leaving 14,788 bytes after training unused. Score all 16,384 predictions by ordinary mean next-byte cross-entropy divided by ln 2, no gradients, updates or adaptation. Score A after A and after B, B only after B. D and the reserved Emma suffix stay out.
* Interleave the two workers serially in 32-update blocks. For successive seeds the first arm follows control, K21, K21, control repeated six times. Within each pair use that same four-block pattern relative to its starter, reversing the order on the middle two blocks. Both workers finish each block before either continues. After scoring, warm up 20 forwards per arm, then time 20 blocks of ten no-grad forwards per arm on the same first B panel input (1 × 64), with the same balancing. Audit order and intervals. No substitutions, optional stopping or checkpoint selection.

## Decision frozen in bpb

Within each seed form G = control − K21 B after B, P = K21 − control A after B, F = P − (K21 − control A after A). Positive G helps. Positive P or F indicates a cost. Compute separate one-sided 95% Student limits for each paired vector, mean ± 1.713871527747048 × sample SD / √24. Inference covers seed variation conditional on these books.

1. Missing, mismatched, incomplete or nonfinite evidence, failed correctness checks, or exceeded budgets invalidate the run. Issue no quality verdict.
2. **KILL** only for upper G < +0.015. Equality does not kill.
3. **Retention guard.** Always enforce P. Report F and both limits unconditionally, enforce F only when mean P > 0. Losing part of a lead while still ahead on A cannot activate F. A lower limit > +0.020 on an enforced guard is a retention veto.
4. **PASS** only for lower G ≥ +0.030 and upper limits ≤ +0.020 on every enforced guard. Otherwise **INCONCLUSIVE** absent the kill or veto above. No diagnostic can rescue a miss.

At K15's planning SD 0.019, half-width is 0.006647. PASS needs observed mean G ≥ 0.036647 at that spread. Even the lower-bound target requires 491.52 bits saved per B panel. Under independent normal paired gains, primary power is 80.41% to pass at +0.040 or kill at +0.005, 98.24% at +0.045 or zero respectively. A true +0.020 will usually be unresolved. SD is uncertain and both books share an author.

## Cost and verification

* K21/control **≤1.08× separately** for training (loss through installed update) and forward, using summed elapsed times across all scored seeds. Enforce the same limits on pooled timing pilots. Each matched pair must add **≤16 MiB** of peak process RSS. Require zero observed swap and <10 decimal GB combined. No extra persistent state. Scratch scales with rows, at most 3,072 per matrix at full width. The vote multiply reuses its buffer. No new inference operations or cache.
* Require exact off versus stock and on versus independently recomputed updates through 30 steps with reload at 15. Check installed weights, optimizer, counters, RNGs and logits, causality at every suffix cut at lengths 64 and 512, row isolation, zero future gradients, plain scoring and boundary cases. Require all checks to pass with zero skips.
* Also exercise Tiny(12,768), 84,934,656 switches, on training bytes. Two isolated same-core workers, 2 × 512 updates, two warm and eight timed per arm. Then 1 × 512 forwards, two warm and 32 timed. Alternate first position in balanced blocks. Gate each ratio of medians at 1.08× and peak increment at 16 MiB. Require exact bit packing, weight reconstruction and logits, equal tensor storage and causal prefixes. No claim of native engine speed.
* Preflight is separate. Use two off-seed pilot pairs (977 and 983, opposite order), 96 steps per book and full evaluation workloads on **training bytes only**. Pad the slower whole pair plus three additional copies of its measured training blocks by 35%, rounding up. Charge 24 such serial pairs plus 60 s on each clock. Require projected and actual totals ≤5,400 aggregate CPU seconds (1.5 hours), ≤4,200 s wall, **zero GPU**. Reject oversize plans. Reserve budget before each pair, bound workers and record actual totals.

## Reproduce

Use Linux, Python 3.11+, CPU Torch, NumPy, Git and taskset. Set K13_ARCHIVE for an offline pinned ZIP. Start in a fresh directory for receipts.

```sh
lab=training/experiments/k21/run.py
out=runs/k21
python "$lab" PLAN --out "$out"
python "$lab" PREFLIGHT --out "$out"
python "$lab" VERIFY --out "$out"
```

Only a separate approved `SCREEN` invocation with the same arguments can score the experiment. Verify the frozen plan, source and environment hashes, preflight and projections before writing an exclusive launch receipt. Preserve every pair and the final reduction. Hashes detect drift, without authenticating the operator.
