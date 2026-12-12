# K27 · SimHash replay verification

**DROP before any screen spend.** Stock news loss fell by 0.243283 bits per byte (bpb) between sessions 80 and 400. The gate requires an increase of at least 0.030 bpb, so this run is invalid for a retention claim. SimHash trailed reservoir despite meeting the latency limit. The paired delta is diagnostic only.

Seed 4101 · 400 sessions per arm · 12 December 2026 · local CPU only · 0 screens · 0 Kaggle · 0 GPU

## Retention and cost

| Measure | Stock reservoir | SimHash |
|---|---:|---:|
| News bpb after session 80 | 3.557091 | 3.581802 |
| News bpb after session 400 | 3.313808 | 3.377843 |
| Forgetting in bpb | -0.243283 | -0.203960 |
| Mean gain on the four new domains in bpb | +0.188544 | +0.190969 |
| Median session, ms | 482.357 | 485.587 |
| p95 session, ms | 555.511 | 548.718 |
| Maximum session, ms | 783.578 | 691.144 |
| 400 sessions, seconds | 197.009 | 196.879 |
| Training with replay selection, seconds | 164.722 | 164.810 |
| Worker CPU including probes, seconds | 224.054 | 223.521 |
| Peak worker RSS, bytes | 273,543,168 | 274,169,856 |
| Largest snapshot, bytes | 4,188,995 | 4,190,531 |

**Retention delta -0.039324 bpb.** Forgetting is the final news loss minus the same arm's post-acquisition news loss. Delta is reservoir forgetting minus SimHash forgetting. Positive favors SimHash. SimHash finished 0.064035 bpb worse on news. Each measurement scored the same 32,768 disjoint probe targets.

**Latency 1.0067× median and 0.9993× total.** These ratios divide SimHash by reservoir. Training alone took 1.0005×. The parent peaked at 300,756,992 bytes RSS. A conservative upper bound for the serial parent and largest worker together is 574,926,848 bytes, counting shared pages twice. Pilot wall including initial scoring, process overhead, replay audit and probes was 466.77 s.

The decision function requires 400 complete sessions, positive stock acquisition and ≥0.030 bpb oldest-domain stock forgetting. Missing, mismatched or weak evidence makes the comparison invalid and forces DROP. Given valid evidence, DROP for a nonpositive delta or median or total cycle time above 1.15×. SimHash missed the program’s 0.010 bpb improvement target. New-domain gains averaged 0.002425 bpb higher for SimHash, within the 0.005 bpb loss limit.

## What the policies replayed

| After session | 80 | 160 | 240 | 320 | 400 |
|---|---:|---:|---:|---:|---:|
| Reservoir news bpb | 3.557091 | 3.568976 | 3.408797 | 3.183621 | 3.313808 |
| SimHash news bpb | 3.581802 | 3.601204 | 3.468933 | 3.171161 | 3.377843 |
| Reservoir news slots | 128 | 60 | 37 | 32 | 25 |
| SimHash news slots | 128 | 26 | 10 | 3 | 2 |

Both arms learned 2,402 fresh windows (307,456 targets) and 798 replay windows (102,144 targets, 33.22% of fresh). After acquiring news, reservoir replayed 231 news windows and SimHash replayed 99. The byte and slot audit reconstructed every draw. Different content survived under the two rules even though both used the same uniform slot indices.

Only training-time admission changed. Each arm retained up to 128 raw 129-byte rows. SimHash added a 1,024-byte sketch. NFKC, script-aware tokens, transliteration and Unicode character trigrams determine the 64-bit fingerprint. Each of 2,274 contests sampled 16 residents and the arrival, then discarded a uniform member of a closest Hamming pair. Algorithm R was the sole control and stock baseline. Neither optimizer nor sketch is available to the scorer.

## Verification

| Run | Passed | Failed | Errors | Skipped | Exit |
|---|---:|---:|---:|---:|---:|
| K27 preflight 1 | 69 | 0 | 0 | 0 | 0 |
| K27 preflight 2 | 69 | 0 | 0 | 0 | 0 |
| Base suite | 1112 | 83 | 4 | 21 | 1 |
| Branch suite | 1181 | 83 | 4 | 21 | 1 |

**0 new failures or collection errors.** Compared pytest IDs with collection continued on both revisions. Three collection errors come from the archived grow.yml workflow and one from a missing retained-skills file. Three stock binary trainer golden checks also fail on this host on both revisions. The K27 tests directly compare restarted training with uninterrupted stock updates. Both preflights ran the same source hashes and asserted the complete test inventory. They covered 19 fingerprint, 9 replay, 6 data, 9 pilot and 26 decision cases.

* Branch `core/k27-simhash-replay` started at `1e560f97c594e63ebd93582db350ea897ac914d1`. Tested implementation `7e130dde0edf105263a8297f62fd2f555238e1e1`. Only documentation and receipts follow.
* The local W13 research trainer started cold at width 64 with all 48 projections trainable. Five English Brown genres supplied distinct training and probe documents. This pilot cannot establish multilingual efficacy or performance at 85M switches or on the bit-frozen deployment. Cross-script checks use known transliterations.
* CPU 3 on AMD EPYC 9V74, one thread, Python 3.13.5, PyTorch 2.15.0+cpu. The arms alternated order on a pinned CPU. Each worker loaded its own state, trained eight times and durably saved it. Session wall excludes fork and scoring. The branch suite ran on other CPUs.
* The [independent attack](https://docs.google.com/document/d/1ohIC9t5RouXBAunbro5F17QwdQkyvxbx/edit) and [program §4](https://docs.google.com/document/d/1QxNPjoYyxV1bbKRCLpd27CVScftI1UZ2/edit) define the mechanism. K15–K23 review found no duplicate diversity-eviction policy. K16 (52816b6) and K19b (1d58f1b) use reservoir rehearsal. K22 (ee957ff) uses a reservoir comparator.

## Evidence

The packet includes both preflight logs, source hashes and JUnit reports, all 800 per-session receipts in `pilot/arms.json`, the decision in `pilot/pilot.json` and the suite comparison in `suite.json`. Use `python results/k27-simhash-replay/verify.py "$BROWN"` from the repository root with the pinned Brown ZIP to replay the audit without training. See `docs/k27-simhash-replay.md` for the protocol, data pin and commands.
