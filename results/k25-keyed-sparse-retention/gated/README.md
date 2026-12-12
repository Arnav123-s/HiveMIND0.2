# K25 gated verification

`core/k25-gated-patch` starts at `cce4b8f`. The tested learner at `be1755c` and its base `1e560f9` are ancestors. No screen, Kaggle run, GPU or reserved-panel scoring. The new design has no efficacy verdict.

**S and T diverged at update 2.** After 24 hits, 48 of 147,456 switches and 43,901 evidence counters differed. The installed model’s L2 distance was 1.28346849. All 107 original preflight cases and nine additions passed.

## Five findings

| Finding | Before | After | Status |
|---|---|---|---|
| Frozen-random arm | S, T, R and H could not isolate a fixed embedding benefit. | F writes one deterministic ±0.375 SplitMix64 vector per new key with T’s addressing and capacity. The full 256-update check compares the ordered keys and verifies 156,994 unchanged F entries through the seam and first B update. T must beat F as well. | Addressed |
| Timing | Separate workers reported 0.84694× forward and 1.02570× training at low load. | Interleaved forwards 1.0518×, training 1.0320× over 9,726,724–9,944,929 occupied rows. Both pooled and paired measures gate admission. | Addressed |
| Decision | 27 equal KILL allocations included four constant rows and two duplicates. | All 27 signed rows and nine F rows are explicit. PASS still requires all 36. The four direct BA contrasts share .04, the other 26 distinct contrasts .01. With n=12 and paired SD equal to a 0.010 bpb floor, zero mean gives an upper bound of 0.00785 instead of 0.01059. | Addressed, with lower KILL power on secondary lines |
| Behaviour | Exact recovery of 588,870,400 signs established storage only. | T kept 10,949 of 12,458 acquired Emma targets after training on 16 intervening texts and 10,644 after further training near and at capacity. | Addressed as a single-seed diagnostic |
| Exact edge | The checked-in test filled a 10-row table. Worst-case reservation rejected even duplicates and could stop the optimizer. | With 10,485,759 rows, a write of two new keys changes no bank bytes and the optimizer advances. One hundred hits plus two conflicting copies of key zero fill the last slot once, first in row-major order. The full table accepts hits and refuses new keys. | Addressed |

## Book 1

[All 256 update records](divergence.csv) use the verified Emma training tape, seed 4101, and the same updates in S and T. Prior hits are counted before each update. The Hamming distance measures differing learned binary switches. L2 and maximum absolute differences cover the installed FP32 model, excluding the bank. Common SHA-256 digests also cover optimizer state, evidence, clocks and RNG.

| Update | Prior hits | S loss | T loss | Different switches | Model L2 | Max abs |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 5.84490490 | 5.84490490 | 0 | 0.00000000 | 0.00000000 |
| 2 | 24 | 5.09986019 | 5.08325386 | 48 | 1.28346849 | 0.25720805 |
| 3 | 28 | 4.68367720 | 4.66952372 | 283 | 3.53078433 | 0.26266956 |
| 16 | 126 | 3.45004129 | 3.40806007 | 14,208 | 26.55744987 | 0.30976430 |
| 64 | 273 | 2.56125641 | 2.51453018 | 43,601 | 45.50297208 | 0.42255005 |
| 128 | 442 | 2.45922899 | 2.22868037 | 55,894 | 51.48738483 | 0.58004183 |
| 192 | 457 | 2.23632145 | 2.07909322 | 60,522 | 54.81019971 | 0.59637380 |
| 256 | 503 | 2.20938611 | 1.97485614 | 62,440 | 58.07780742 | 0.72508758 |

All 255 updates from 2 through 256 differ. The 258,560 eligible positions split into 156,994 first writes, 99,902 hits on completed batches and 1,664 further within-batch occurrences of newly seen keys. The first seven positions per row are ineligible.

The [original four-arm receipt](../pilot-arms.json) independently contradicts four-way equality. Its first 16-update bin has S loss 4.08831523 and 21,980 flips versus T/R/H loss 4.06484628 and 23,210 flips. The archived A-seam common hashes begin `e12f91b1` for S and `60222ee6` for T/R/H.

The CSV is a fresh replay on the starting learner. For the book-1 trajectory the original receipt saved bins and hashes only. This host reproduced initialization, but its S/T first-bin means are 4.09023970 / 4.06405728 and its final common hashes begin `102622ee` / `922e6493`. Python 3.12.14 reproduced the first two common hashes and first-bin means observed here with 3.13.5. Both used Torch 2.15.0+cpu. The source of the cross-run difference is unresolved. The exact first divergent update and distances are observations from the replay.

## Timing at high load

[Raw paired block times](timing.json) come from a single pinned CPU (logical CPU 1, AMD EPYC 9V74) with one Torch thread. T was physically filled to 9,700,000 rows through the normal bank writer. After 32 A updates for warm-up, timed load rose from 57.98% to 59.28% of the 2²⁴ hash slots. Training includes staging, backward, optimizer and bank writes. Forward calls use 512 bytes each, warming 128 and measuring 384 per arm after B and again after return. Matched requests alternate first position ST, TS, TS, ST. No observations were trimmed. The paired column averages T/S over blocks of 16 updates or 32 forwards.

| Clock | Calls per arm | S ms/call | T ms/call | Pooled T/S | Paired T/S |
|---|---:|---:|---:|---:|---:|
| A + B | 384 | 277.3925 | 286.5267 | 1.03293× | 1.05147× |
| B | 160 | 326.2232 | 317.2696 | 0.97255× | 0.97679× |
| All timed training | 416 | 283.1980 | 292.2580 | 1.03199× | 1.04938× |
| Forward | 768 | 50.3976 | 53.0091 | 1.05182× | 1.05781× |

The old isolated forward windows took S 4.361 and 3.201 seconds versus T 3.140 and 3.265 seconds. Their ordering reverses between windows. The old aggregate alone cannot identify a speedup or its cause. The new B-only window also falls slightly below 1×. Treat it as a noisy timing observation.

## Behaviour under load

[The full curve](retention.json) follows T on 32,768 disjoint Emma pilot targets. The fixed cohort was wrong at initialization and right at updates 240 and 256. Every probe verified the original Emma bank rows. Occupancy and exposure are separate. Each of the 16 intervening Gutenberg texts contributed 32 real training updates. Synthetic inserts then raised occupancy without changing model weights. The last 64 updates trained on fresh B bytes.

| Stage | Step | Live rows | Emma bpb | Top-1 | Acquired still right |
|---|---:|---:|---:|---:|---:|
| After Emma | 256 | 156,994 | 2.864105 | 44.41% | 12,458 (100.00%) |
| After 16 other texts | 768 | 457,596 | 2.926317 | 45.62% | 10,949 (87.89%) |
| 20-book occupancy | 768 | 9,201,100 | 2.926317 | 45.62% | 10,949 (87.89%) |
| Before near-full training | 768 | 10,453,440 | 2.926317 | 45.62% | 10,949 (87.89%) |
| After 32 B updates | 800 | 10,467,075 | 3.004811 | 44.10% | 10,599 (85.08%) |
| Full table | 800 | 10,485,760 | 3.004811 | 44.10% | 10,599 (85.08%) |
| After 32 more B updates | 832 | 10,485,760 | 2.938513 | 44.81% | 10,644 (85.44%) |

The cohort count (10,949), top-1 count and bpb were unchanged by both initial fills. At the end, aggregate top-1 exceeded its Emma baseline while 1,814 acquired predictions were lost. This demonstrates why storage and total accuracy alone are insufficient. One T trajectory with short segments and 22.7924 synthetic books of occupancy cannot establish an advantage over controls or retention across 23 full novels.

## Verification

* The unmodified `cce4b8f` preflight passed 107/107, zero skipped, exit 0. Its 16 source hashes matched the archived build.
* The [fresh full preflight](preflight.log) passed 116/116 including every original test ID, zero skipped, exit 0. The nine additions cover F and KILL power. The unchanged 20-book readback checked 9,201,100 × 64 = **588,870,400** sign bits before the edge cases.
* The [supervisor receipt](report.json) records 470.790 worker CPU seconds for tests and 370.371 for timing. Total peak 692,711,424 bytes, zero swap. This preflight alone cost 919.818 CPU seconds including the prior charge. At most 1.63× setup headroom remains against 1,500 s before a pilot, below the 2.2× local target. The latency ratios passed. This host has no five-arm sizing clearance.
* [Full signed decision table and protocol](../../../docs/k25-keyed-sparse-retention.md#decision-table). From the repository root run `python results/k25-keyed-sparse-retention/verify.py` to check the receipts.
