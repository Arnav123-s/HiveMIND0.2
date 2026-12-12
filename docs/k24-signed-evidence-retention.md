# K24 · Signed evidence retention

**Question.** When the binary learner changes a switch, does preserving its signed history improve retention and speed up learning the old book again? Smaller forgetting alone could reflect slower learning. The treatment must beat an otherwise identical learner that erases the slow value on a flip, improve recovery from its own starting point, and meet both books' plasticity limits. The local pilot measures cost only. A qualifying screen would justify replication on new books and a wider model.

## Scope and integration

This is the Core experiment on W13 `1e560f97c594e63ebd93582db350ea897ac914d1`. The design follows Candidate 1 and the common protocol in [the audit](https://docs.google.com/document/d/1rVIlcHwM-2LLfVnTFmuGpBEMrmCccDUr/edit), the [full L2-A review](https://docs.google.com/document/d/1VF3kYox6l1VkYMVQaiX_E7wyWE9a2l7D/edit), the [symmetric kill amendment](https://docs.google.com/document/d/1f50xNnF3gj3PhTtGxPAMheo3NYcCkEK8/edit) and the [v1 boundary](https://docs.google.com/document/d/1K2RmpTYexQFIx60u5q-BRE5KE9zMXM0r/edit).

Core supplies contiguous raw bytes, shifted targets and the decision. The research oracle is W13's dense FP32 trainer with its causal, tied 256-way head. One training batch consumes 1,025 bytes, including zeros. Each row has 512 observable inputs and 512 next-byte labels. A single row produces FP32 [512,256] logits. Neither the model nor the update receives a book identifier, boundary flag, probe result, saved examples or an older set of bits. Only the evaluator knows which panel and phase it is measuring.

The standalone v1 learner freezes deployed bits and adapts anchored last-block scales in eight 128-target windows. It cannot test switch flips. Keep the K24 all-layer, 2 × 512 Wave 3 experiment separate from that path. The stock default calls the same rounding and crossing arithmetic extracted into one method. No live overlay, engine, ABI, KV cache, export, request protocol or store schema changes. Deployment would require fresh packing and a versioned snapshot for changed bits, separate memory admission and v1 parity and recovery qualification. This build makes no native release claim.

## Update

Use Tiny with three blocks, width 64, four rotary heads, tied embedding, dense FP32, locked BiVote, fast synchronization, batched NS-3, stock AdamW, gradient clearing and row recalibration. Seed the model and initial vote generator with the paired seed. Stock fast rounding uses seed + 1. The independent slow generator uses seed + 2. All draws run on CPU. No latent real-valued master weights are learned for the switches.

Initialize bits from the signs of the projection weights and f uniformly on integers −32…32. At fan-in K, row scale starts at 2/√K and offset at −1/√K. Shared AdamW uses learning rate 0.001 with betas (0.9, 0.95). Scale and offset use 0.015 times initial scale with betas (0.9, 0.99), zero weight decay and ε = 10⁻⁸. Clamp each scale to [0.05, 8] times its initial value and each offset to [−2, 1] times the current scale.

Weight each training target's cross-entropy by 0.05 + 0.95 × clip((5 − true logit + maximum other logit)/3, 0, 1), detached. Divide by target count. Set m to the mean weight divided by 0.25, clamped to [0.35, 1]. Start each matrix multiplier g at 1. Following the stock governor, multiply g by 0.85 if the fraction flipped exceeds 0.015, or by 1.05 if that fraction is below 0.00001 and t/416 exceeds 0.2. This affects subsequent updates.

Let f be the int8 fast evidence, q the additional int16 value initially zero, s = q / 256. Compute both proposals from the **old** f and s. Use the stock detached margin loss and compensation m, governor multiplier g and normalized negative NS-3 vote v clipped to [−3,3]. With zero-based global tick t,

    η = 12 − 10.5 min(t / 416, 1)
    u = (1 − m(1 − 0.98)) f + η g (m v)
    fast proposal = u + (s − f) / 128
    raw q = q + (256 f − q) / 128

For each proposal x take floor(x) plus a Bernoulli draw of probability x − floor(x), including for negative x. Clamp fast to [−127,127]. A zero bit at ≥64 becomes one and f resets to +32. A one bit at ≤−64 becomes zero and f resets to −32. Commit every eligible crossing. Keep the original governor. The slow update is a convex average bounded by ±32,512 in stored units. T carries q through each reset. No autonomous restoration is assumed.

The old 1/32 coupling lowered the unit-compensation fast diagonal to 0.94875. The revised diagonal is 0.9721875. A constant f charges the slow trace to 1 − (127/128)^256 = 86.57% in expectation. The old 512-step horizon reached about 39%. The diagonal describes one term of the coupled system. Retention must be measured directly.

The extra array uses 294,912 bytes for 147,456 switches and would use 169,869,312 bytes for 84,934,656. The extra RNG and transient work count toward RSS. Inference reads neither counter. Between updates, the research snapshot preserves the model, bit and vote tensors, row parameters, moments, governor, mode, clocks, fast, slow and CPU RNG states. A checked integer clock ends at 448 and all Adam clocks must equal it exactly on restore. The bounded run cannot reach the FP32 stall at 2²⁴. Resume from the registered seed, arm and next tick using the same verified stream. The seam intervention belongs to the harness and is applied once after A.

## Five paired arms

| Arm | Update and purpose |
|---|---|
| S · stock | Ordinary BiVote, one counter. Reference for quality, timing and memory. |
| T · treatment | Full update above. Slow evidence survives a fast reset. |
| M · matched damping | Compute and store the same slow proposal and draw the same random stream. Use u − f/128 on the fast path. Isolate the change in fast damping without signed feedback. |
| R · reset on flip | Identical to T through A. Record the full state after AA and AB, then enable reset without clearing q. Throughout B and return, zero the new q only where a bit changed. |
| H · shuffled sham | Identical to T through A. Once after A, permute q within matrix, row, current bit and sign(f), with separate negative, zero and positive groups. Use NumPy default_rng(seed + 50000). |

Verify initial model, optimizer, votes, CPU and fast RNG, panel, target tape and final fast RNG hashes across arms. Check slow RNG alignment among M, R, H and T. Reject any mismatch among T, R and H in all 16 A training bins, A240, AA, AB or the full state hash before intervention. Preflight also compares T and R after every A update and checks that they first diverge on the first B update for seed 3101. For H, at least 25% of q entries must change. Require unchanged common state and bit-exact immediate logits on two rows. Verify stratum multisets in preflight.

## Data, clock and measurements

The pinned [Gutenberg ZIP](https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/gutenberg.zip) has SHA-256 `2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611`. Reproduce the K14 source checks at `df55f05` with the frozen K11 manifest, ZIP size, digest and Git blob ID, member names and order, README, all 18 member sizes, CRCs and digests and the two 466,292-byte prefix hashes. No normalization. Reject missing or changed input.

| Phase | Raw book and start byte | Global ticks | Evaluations |
|---|---|---|---|
| Entry | Both books | Before 0 | A0 and B0 |
| A | Emma, 0 | 0–255 | A240 after 240 updates, AA and AB after 256 |
| B | King James Bible, 0 | 256–415 | BA and BB after 160 B updates |
| A return | Fresh Emma continuation, 262144 | 416–447 | A after 8, 16, 24 and 32 further updates |

Use SequentialBatches with stride 512 within each pair and 1,024 between pairs. Reset context at each row. Preserve the complete learning state across phases. No wrap. Every training target occurs once by position. Hash and verify the 458,752-target tape. Record flips and mean margin loss in 16-update bins, including all ten B bins. Freeze the original 416-step schedule and hold its terminal rate through the 32 return updates.

Score 64 disjoint 513-byte rows per book starting at 408005 with stride 513. Predict every target including the first in each row. Score all 32,768 predictions equally, no updates or selection. Use FP64 log-softmax on FP32 logits, mean negative log₂ probability in bits per byte (bpb), and top-1 accuracy with lowest byte on ties. Save packed correctness bits and prediction hashes. Verify state purity around probes. The second letter of AA, AB, BA and BB specifies the book scored, the first the last phase trained.

## Decision frozen before any held-out run

Use all 12 paired seeds, 3101–3112 in order. This trims 16 pairs to two complete cycles of the six S/T/H orders and reduces statistical precision. The S/T/H subsequence cycles STH, THS, HST, HTS, TSH, SHT. At zero-based seed index i insert M at i mod 4, then R at (i + 2) mod 5. Each arm starts from scratch in a fresh process.

**Validity comes first.** Require all checks, intact costs and evidence, paired finite complete records, identical exposures and no pilot rows. For each seed freeze the stock A predictions wrong at A0 and correct at both A240 and AA. Require ≥128 acquired and ≥32 of these lost at BA, with lost / acquired ≥3% in every seed. Stock must gain ≥0.05 bpb on average on each of A0 − AA and AB − BB. Define F = BA − AA in bpb per arm. Also require the lower bound of stock F ≥0.030 bpb. Missing evidence, interruption, invalid controls, weak signal or nonfinite data give INCONCLUSIVE before any effect or cost ruling.

For each seed compute G = bpb at BA minus the arithmetic mean of A bpb at return steps 8, 16, 24, 32. A larger G means more progress sooner from that arm's own starting score. A constant score advantage inherited before the return cancels. Require both faster progress and a better final A score against each of R, H and S so greater headroom alone cannot earn a pass.

| Paired contrast, computed within seed | Lines | Floor |
|---|---:|---:|
| BA bpb of S minus T | 1 | +0.030 |
| BA bpb of each M, R, H minus T | 3 | +0.010 each |
| F of each S, R minus F of T | 2 | +0.010 each |
| Return-32 A bpb of each R, H, S minus T | 3 | +0.010 each |
| G of T minus G of each R, H, S | 3 | +0.005 each |
| At AA and BB separately, bpb of each S, M, R, H minus T | 8 | −0.020 each |
| At AA and BB separately, top-1 of T minus each S, M, R, H | 8 | −0.005 each |

The last 16 lines measure plasticity inside `decide`. A failure on either task against any control can kill the claim. R and H coincide with T through AA by construction. Consequently the direct forgetting contrast F_R − F_T equals BA_R − BA_T in exact arithmetic. Keep both gates explicit and count all 28 lines in the correction. The separate tenfold diagnostic L(0.1 F_S − F_T) ≥0 has no vote.

Compute sample SE = SD/√12 across paired seeds. L = mean − 1.795884818704044 SE, one-sided Student t with 11 degrees of freedom and tail .05. U = mean + 3.6886695713736377 SE, tail .05/28. Correct only the union of kill tests. **Every line uses one floor for both directions.** With valid evidence KILL if any U is strictly below its own floor or a measured product limit fails. PASS requires every L at or above that same floor and all costs within limits. Otherwise report INCONCLUSIVE. No alternate weak kill floors, seed deletion, inference from pooled tokens or retuning.

## Resource accounting and operation

Use Linux, Python 3.11+, CPU-only PyTorch, NumPy and pytest. From the repository root with K13_ARCHIVE pointing to the pinned ZIP, choose fresh output directories.

    python -m training.experiments.k24 PREFLIGHT --archive "$K13_ARCHIVE" --out runs/k24-check
    python -m training.experiments.k24 PILOT --archive "$K13_ARCHIVE" --out runs/k24-pilot --prior-cpu-seconds 15

PILOT repeats preflight, requires the exact test inventory with zero skips, and runs the complete five-arm seed 3101. Use disjoint training-partition panels at 320000, outside all training targets. Discard pilot scores after integrity checks. SCREEN is a separate explicit mode. It repeats preflight and sizing, refuses failed admission and uses fresh processes for every scored arm. Include prior setup CPU in the argument. There is no remote dispatch.

Pin serial processes to one CPU, one thread, zero GPU. Use the Linux process tree and wait4 for CPU, high-water RSS and elapsed time. Charge supervisor plus largest concurrent worker tree. Require a swap-free host, job RSS strictly below 10,000,000,000 bytes and each arm at most 32 MiB above its paired S peak. The hard job budget is 7,200 CPU seconds (2.00 CPU-hours) with a stop at 7,080 and 120 reserved for shutdown. A budget stop leaves incomplete evidence.

Sum integer wall nanoseconds for training from data staging and loss through the completed optimizer and bit update, including all counter work. Require summed T/S ≤1.15 on A+B, B alone and all 448 steps separately. Time 32 full single-row 512-byte forwards after four warmups, and report their ratio. Charge initialization, probes, shuffling, integrity checks, I/O and children to total CPU. Preserve per-arm setup and step timings.

For each arm require 1.35 × (non-update CPU + 7 × first 64 updates' CPU) ≤135 seconds. Seven blocks include the return probe. Charge at most 900 seconds for setup, preflight and pilot. For all 60 scored arms project incurred CPU + 1.10 × 12 × measured five-arm seed CPU + 1 second for reduction. This uses full trajectories for the aggregate estimate and a separate early timing guard for each variant. Refuse a projection above 7,080 seconds. Preflight replays the recorded pilot clocks under the registered plan. SCREEN must also pass its own live pilot. A pilot cannot establish an efficacy verdict.

Manager-ordered pre-screen host-class ceiling amendment (0 prior screen runs; EPYC to Xeon 2.20 GHz measured 1.87x per-arm slowdown).

pre-screen Xeon host-class ceiling amendment #2 (0 prior screen runs; attempt 2 measured: projected 1.427 CPU-h aggregate, worst arm 102.5 s, setup charge 459.8 s).

## Local sizing record · 12 December 2026 UTC

**Pilot admission passed on this host.** The five-arm seed required 185.942 CPU seconds. The 12-seed projection is 246.203831 + 1.10 × 12 × 185.941538 + 1 = **2,701.63 CPU seconds (0.750453 CPU-hours)**. This includes a 15-second prior allowance. Even with the full shutdown reserve the total is 0.767120 CPU-hours. No scored screen ran.

The [pilot](../results/k24-signed-evidence-retention/report.json) ran on AMD EPYC 9V74 with Python 3.13.5 and Torch 2.15.0+cpu on logical CPU 3. The standalone and supervised preflights each passed 118/118 with zero skips. The five serial workers ran 2,240 updates. Training T/S was **0.9558×** overall (27.868 s versus 29.156 s), 0.9569× through B and 0.9742× on B alone. The observed forward ratio was 0.9985×. Both arms have the same forward graph. These single-seed timings include host variability. A speedup remains unproven. The largest arm estimate was 51.10 CPU seconds. Peak job RSS was 376,049,664 bytes with zero swap.

T, R and H recorded 118,115 flips each through A and identical seam hashes. H then changed 94.39% of its slow entries. All five workers reached every return checkpoint. This measurement provides no evidence for or against the retention hypothesis.
