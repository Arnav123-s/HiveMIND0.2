# K20 · Predict a continuation from a distant repeat

**Question.** Does a single, bounded change to the tied next-byte logits improve held-out compression after the model has read several hundred bytes? Train, evaluate and check deployment at context 512. The only primary endpoint is *Persuasion* bits per byte immediately after training on that book.

## One change

Keep the binary decoder, base-10000 rotary attention, tied embedding E and final normalized hidden vector h. At position t the stock logit for byte v is h[t] · E[v]. Given just the current row x[0…t], apply the following deterministic rule before the usual training loss or evaluation softmax.

1. Consider earlier endpoints j ≤ t−128. Find the longest identical suffix ending at j and t, truncated to eight bytes. Discard lengths below three. Among ties use the greatest j. If none qualify, return the stock logits.
2. For winning length n, add **(n−2)/2** to the logit of **x[j+1]**. Leave the other 255 alone. For example, two occurrences of the same six bytes give the earlier continuation a +2 natural-logit increment, multiplying its odds against every alternative by about 7.39.
3. Reset at each row. During incremental decode keep only the current input prefix alongside ordinary KV. Rebuild both on a context slide or model change. Never carry history between books, batches, rows or independent streams.

Here j+1 ≤ t−127. Even the shortest match cannot fire until t=130. A 64-byte row is identically stock. There is no extrapolation of a short-window position schedule. Training sees the same correction as inference. The addition has identity derivative in the raw logits. The existing detached margin weights and next-byte gradients see the adjusted distribution. Binary projections, evidence, governors, AdamW groups, RNG draws and update rules are otherwise stock.

### Why this could work and how it could fail

A surname, repeated quotation or unusual spelling can recur within a paragraph. Exact bytes preserve a source even when the projections fail to separate it from similar content. The 128-byte separation reserves this mechanism for distant evidence. A trigram gets only +0.5 because it can recur by chance. Capping the advantage at +3 limits the cost of a wrong continuation. These are frozen design choices.

On 196,608 late **training** targets per book the rule fires 54,932 times in *Emma* and 55,835 in *Persuasion*. It picks the actual target 23,042 and 23,737 times respectively. This is coverage evidence only. If the raw model already assigns the suggested byte probability p, the direct saving at fixed weights is

    (bonus × 1[hit] − log(1 + p × (exp(bonus) − 1))) / log(2).

Common continuations may already be predictable. Wrong suggestions pay the normalization charge too. Training can also change logits at positions with no match. A pass requires at least 737.28 bits of lower-bound savings over 24,576 B targets. Neither the coverage counts nor K15-C1's +0.00924 bpb estimate this effect. A win would establish a useful decoder rule on these books, without establishing that the switches learned long-range recall unaided.

### Separation and scale

K17 changed frequencies. K18 at `2230f8d` unties the byte classifier. K20 retains both the stock phases and shared matrix, without new trainable parameters. It neither shifts input channels, projects votes nor adds a second target (K15). The ledger and Revival addendum exclude guarded additions, links, keyed banks, readout calibration, JEPA, alternative bit objectives, write or raw gates, dose steering, residual multipliers, switch placement or lifetime changes, collective self-read, ensembles and tiled or intermittent updates. K20 has no persistent examples, admission, independent labels, probes at inference, replay or lock. It directly scans the same visible bytes available to the control.

At 512, there are at most 73,153 candidate endpoint pairs per row, each comparing at most eight bytes. Work is quadratic in context and independent of hidden width. No distance matrix is allocated. The native search returns one int64 index and FP32 bonus per target, plus a byte copy (13 KiB at 2 × 512). Packed B stores at most 512 history bytes, A at most 4 KiB of int64 history plus transient copies. No new weight file. Scaling past 512 is untested.

## Frozen experiment

Base `95ad061`, isolated under `training/experiments/k20/`. Use the Wave 3 binary trainer at `d2504bd` and K13 `a892d07` verified raw Gutenberg archive, manifest and member hashes. The runner materializes pinned Git objects outside the checkout. Neither production defaults nor upstream engines change.

- **24 matched pairs**, integer seeds 2001 through 2024 inclusive. Fresh deterministic CPU FP32 process per arm, one thread, same pinned core within pair, identical Torch and BiVote seed. Require matching initial hashes of model, optimizer, scales, counters, switches, governors and RNGs. Verify fixed batch and panel hashes. No substitution, checkpoint selection, interim quality decisions or extra pairs.
- **12 waves on two lanes** in ascending seed order. On lane zero, repeat control-first, K20-first, K20-first, control-first three times. Lane one takes the opposite order. Both first arms finish before either second arm starts. Both second arms finish before the next wave. Check affinity, timestamps, overlap and barriers. Each lane leads six times per condition. Every slot contains one of each and the linear order trend cancels within blocks.
- Tiny(3,64), four heads, batch 2 × 512, fast sync, batched NS3 and locked margin-gated BiVote. Take 384 sequential updates each on A (*Emma*) then B (*Persuasion*). Global schedule i/768 from i=0. Start each stream at zero, consume 393,216 targets through raw index 393216 without wrapping, carry trainer state across the seam. Exclude D and the reserved Emma suffix.
- In each book take 96 disjoint rows of 513 raw bytes from **[408005,457253)**. Leave 14,788 unused bytes after training. Supply inputs 0…511, score predictions at t=256…511 against bytes 257…512. The first 256 predictions are warmup only. Every target has 257–512 bytes of visible history. Use plain mean cross-entropy divided by ln 2, gradients off, no updates. Score A after A and after B. Score B only after B.

## Frozen decision

The seed is the sampling unit. For each pair compute G = control minus K20 B bpb, P = K20 minus control final A bpb, and F = P minus the analogous A penalty immediately after A. Positive G helps. Positive P or F hurts. Use separate one-sided 95% Student limits, mean ± 1.713871527747048 × sample SD / √24, conditional on the fixed books.

| Order on a valid, within-budget run | Result |
|---|---|
| Upper G **< +0.015** bpb | KILL |
| Otherwise lower P or lower F > +0.020 bpb | RETENTION_VETO, failure |
| Lower G **≥ +0.030** bpb and upper P and upper F each ≤ +0.020 bpb | PASS |
| Everything else | INCONCLUSIVE |

A alone can never earn PASS. Uncertain retention blocks promotion. Equality at the primary kill line does not kill. Missing, nonfinite, mismatched, over-budget or failed correctness evidence invalidates a quality verdict.

**Power.** Under independent normal paired differences with SD 0.019 the planning half-width is 0.006647 bpb. Twice that is below the 0.015 gap. At that sample SD pass needs mean G ≥ 0.036647 and kill needs mean G < 0.008353. The runner integrates over sample variance (23 df) and tests against independent noncentral-t values.

| True G | Primary decision probability |
|---|---:|
| 0 | 98.24% KILL |
| +0.005 | 80.41% KILL |
| +0.040 | 80.41% PASS |
| +0.045 | 98.24% PASS |

At either exact boundary the corresponding probability is 5% by construction. At +0.040 with both A contrasts centered at zero and SD 0.019, joint pass power is at least 80.33% by a union bound, conditional on valid costs. The actual SD at 512 may differ. Near-threshold effects can remain unresolved.

## Mandatory preflight and costs

- Verify stock-off and independent Python byte-search-on logits and complete training state exactly through 30 updates with reload at 15. Check all 511 future suffix cuts, all 512 incremental offsets, row isolation, zero future gradients, long-distance activation, bounds and plain scoring on training bytes.
- Every K20/control time ratio must be **≤1.08×**. In SCREEN divide summed wall times separately for all loss-through-BiVote updates and 200 no-grad 1 × 512 forwards after 20 warmups per arm on the first B panel input. Startup, hashing and scoring count toward overall budget.
- Preflight balances first position after warming both arms at screen width and at Tiny(12,768), 12 heads, 84,934,656 binary weights. At full width use isolated workers on one core, two warm and four timed 2 × 512 updates each. Then, without intervening updates, run two warm and 32 individually interleaved 1 × 512 forwards per arm on matched training inputs. Both finish before export. An earlier eight-forward check interspersed with training exceeded the cap (1.08458×). The longer check keeps the same 1.08× gate and records every sample.
- Use one actual six-update export for dense PyTorch, packed A `0f5f174` and scalar B `9b43f4f` (24 bitplanes, excluding defective AVX packing). Time warmed, interleaved 512-byte prefill and 32 single steps after 480 bytes separately in each engine, including history and matching. Require poisoned-cache reset, stale-step rejection, causality, exact A KV replay, exact B full/split and exact dense reconstruction. Require bitwise correction against an independent oracle on every native baseline and identical outputs on common logits. Native reductions differ. Require 512/512 argmax matches and maximum absolute error ≤1e−4 versus PyTorch on all logits both ways, and ≤1e−5 for A mixed shapes.
- Each matched pair, including pilots, full workers and isolated packed workers, must add **≤16 MiB peak RSS**. Also enforce this on full-width glibc live allocation peaks sampled every 5 ms. Require zero observed swap and <10 decimal GB per arm and combined screen.
- SCREEN cap **5,400 aggregate CPU seconds, 4,200 s wall, zero GPU**. For four pilot workers on both lanes (seeds 977 and 983), time 192 updates and all evaluation work on training bytes. Multiply only loop time by four, pad the slowest total by 35% and round up to seconds. Require ≤110 s per arm. Charge 48 arms CPU, 24 serial slots wall and 60 s each for coordination. Reserve 128 MiB parent plus two maximum pilot peaks each padded 64 MiB. Enforce timeouts, CPU reservations and actual totals. Preflight is separate.

## Reproduce

Linux x86-64, glibc 2.33+, taskset, Git, g++ with OpenMP, Python 3.10+, CPU PyTorch and NumPy. Set K13_ARCHIVE to the pinned Gutenberg ZIP for offline use. Run from the root on the same two available cores in a fresh directory.

```bash
set -eu
lab=training/experiments/k20/run.py
out=runs/k20
for mode in PREFLIGHT PLAN VERIFY; do
  python "$lab" "$mode" --out "$out"
done
# Only for the separate approved record run after review
# python "$lab" SCREEN --out "$out"
```
