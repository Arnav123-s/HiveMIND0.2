# K25 · Keyed sparse binary residual memory

Can a binary decoder reuse a descent direction learned on an earlier encounter with a context? A useful bank should reduce forgetting on fresh text while preserving acquisition and speeding up relearning. This build tests mechanics and cost only.

## Boundary

Start at W13 `1e560f97c594e63ebd93582db350ea897ac914d1`. [Blueprint v2](https://docs.google.com/document/d/1K2RmpTYexQFIx60u5q-BRE5KE9zMXM0r/edit) §2 explicitly excludes keyed banks from locked v1. Keep this experiment opt-in. No edits to the production ABI, engine, KV cache, store, P3b weights, or W13 trainer. No external model or service. Follow the raw CPU byte interface and checked clocks in §§1, 4–5. This is the training oracle at research scale. A deployment would need a new versioned snapshot including live keys and values, full optimizer and clock state, repacking, invalidation and parity, admission and restart tests. Ordinary Tiny checkpoints omit bank state. Never install this arm in a v1 overlay.

## Mechanism

* For input byte position j≥7, pack x[j−7…j] little-endian into a 64-bit key. Reset at the start of every row. Probe one slot by the SplitMix64 finalizer, resolve collisions by linear probing and compare all eight bytes. Zero is a legal key. Earlier positions and misses return the zero vector. No document IDs, task labels, row offsets, boundary events or future bytes enter the lookup.
* Let h be the width-64 residual after the first two transformer blocks. For a hit, unpack vᵢ = +0.375 for a set bit and −0.375 otherwise. Feed z = h + v into the **entire third block**, final normalization and ordinary tied head. Use this path for both training and scoring. The same loss changes attention, projection gradients, switch votes and optimizer moments. The bank supplies no separate scores or next-byte IDs.
* After the entire ordinary minibatch has finished backward and the optimizer update, write each unknown key once in row-major order. Bit i is 1 iff ∂L/∂zᵢ < 0 at that occurrence. The sign minimizes the first-order change over a fixed-amplitude binary vector. It includes credit from later positions through causal attention during training. Reads use only prior completed batches. Probes and serving never write. The first occurrence wins even inside a batch. No pooling, global decay, resets in T, or replacement.
* Store two little-endian uint64 words per occupied row. The 2²⁴ index slots are uint32 **offsets** into at most 10,485,760 rows. The checked occupancy clock is uint64. The bank reserves 234,881,032 bytes including the index. Reject a batch before mutation if all its eligible positions could exceed the limit. Even 22 × 466,292 distinct positions fit. The fixed load ceiling is 5/8. Expected lookup work is constant, linear in a worst-case cluster.
* The 20-book test writes 20 × 911 × 512 random input bytes with independent synthetic descent signs, then regenerates and checks all 9,201,100 eligible codes through the production reader after filling the bank. The first seven outputs of every row must remain zero. Separate tests cover exact collisions, duplicate conflicts, zero keys, full admission refusal and shared suffixes. This proves physical recall under this load. Identical eight-byte contexts with conflicting meanings alias by design. A stale direction can become harmful as the decoder moves. Unseen contexts cannot benefit directly. Semantic retention over 20 books is unmeasured.

## Protocol

Use the two-book K24 protocol from `bf153b2552d6282e439ae48e2b4d1d8ddeb0ca11`, including its verified K11 manifest, data loader and Linux meter adapted here. Train Tiny(3,64,4 heads), rotary attention, FP32 shared tensors, 147,456 binary switches, locked fast BiVote, NS-3, governor and detached margin-gated loss. Hold the terminal learning rate after tick 416. Use the W13 AdamW single-tensor arithmetic with one shared uint64 clock for synchronous parameters. Store the bounded ±127 switch evidence as int64 between ticks. Global step, flip count, fresh targets and bank occupancy are uint64. Refuse prospective overflow before mutation. Test the 2²⁴ boundary, signed boundary, maximum and stock parity.

Use [the pinned Gutenberg ZIP](https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/gutenberg.zip), SHA-256 `2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611`. Verify every member. A is Emma and B is the King James Bible. Each update uses two 513-byte rows sharing one byte, 1,024 fresh targets. No wrap. Separate the training, pilot and reserved panels.

| Stage | Start byte | Updates | Measurements |
|---|---:|---:|---|
| Initial | — | 0 | A0 and B0 |
| A | 0 | 256 | A240, AA and AB before intervention |
| B | 0 | 160 | BA and BB |
| A continuation | 262144 | 32 | A at return steps 8, 16, 24 and 32 |

The second letter is the scored book. Score all 32,768 targets in 64 disjoint 513-byte rows, including cold starts, FP64 log-softmax on FP32 logits, bits per byte (bpb), top-1 with lowest ID on ties. Pilot starts at 320000, reserved evaluation at 408005. Check state purity, packed hits, hashes and identical 458,752-target tapes. Drop pilot scores after integrity checks.

**Arms**. S is stock without bank reads or writes. T retains all rows. R and H are identical to T for every A update and through AA and AB. Once after A, erase only R's bank and shuffle H's values among the same keys with a private NumPy generator seeded at seed + 50000. Require ≥95% of values changed, matched H/T hit counts and occupancy, and unchanged common state. Thereafter all three run the same rule on B and the return. S is independent from tick zero. Require T/R/H equality of per-update trajectory hashes, seam state, 16 loss/flip bins and probes. Check that T differs from S in learned state and all four backbones differ after B. Check that surviving rows never change.

For future evaluation use 12 complete paired seeds 4101–4112 rotating STHR, TRSH, RHTS, HSRT. Each arm uses a fresh serial process, RNG seed for initialization and seed + 1 for rounding. No seed selection. Only the separately invoked offline evaluation mode can use reserved panels for efficacy. It must rerun preflight and pass live pilot admission first.

## Frozen decision

`decide` rechecks the raw arms. Missing, mismatched, unaudited, interrupted, nonfinite, pilot or weak evidence means **INCONCLUSIVE** before any effect or cost ruling. Require in every stock seed ≥128 acquired A targets (wrong at A0, right at A240 and AA), ≥32 lost at BA and lost/acquired ≥3%. Define F = BA − AA in bpb. Require stock F ≥3% of AA in every seed, lower bound on stock F ≥0.030 bpb and mean A0−AA and AB−BB gains each ≥0.050 bpb. Define G as BA bpb minus the mean of the four return bpb scores, separately per arm. This cancels a constant inherited advantage.

| Paired line for each c in S, R, H | Floor | Count |
|---|---:|---:|
| BA_c − BA_T | 0.030 for S, 0.010 otherwise | 3 |
| F_c − F_T | 0.010 | 3 |
| 0.97 F_c − F_T | 0 (≥3% reduction for positive F_c) | 3 |
| Return32_c − Return32_T | 0.010 | 3 |
| G_T − G_c | 0.005 | 3 |
| AA and BB, bpb_c − bpb_T separately | −0.020 | 6 |
| AA and BB, accuracy_T − accuracy_c separately | −0.005 | 6 |

For each line use mean and sample SE across paired seeds. Lower = mean − 1.795884818704044 SE (t₁₁, .05). Upper = mean + 3.6678178112747304 SE (t₁₁, .05/27). Correct only the union of kill tests, including the deliberately redundant matched contrasts. With valid evidence, **KILL** if any upper is strictly below its own floor or a product limit fails. **PASS** only if all lowers meet the same floors and all limits pass. All other outcomes are **INCONCLUSIVE**. Report retention, relearning, plasticity and cost separately. No rescue by pooling positions.

## Resources and reproduction

Linux, little-endian, C++17 compiler, Python 3.12, NumPy, CPU-only Torch and pytest. One pinned CPU, one thread, no swap, no GPU. The private hash kernel compiles locally in a temporary directory. Supervisor charges process-tree CPU, elapsed wall and kernel peak RSS including child high-water marks. Refuse ≥10,000,000,000 bytes. Train latency covers staging through completed update and memory writes, excluding audit hashes and evaluation. Measure 384 warm single-row 512-byte forwards after B and again after return, alternating A and B. Require both ratio of means and mean paired T/S ratios ≤1.15 separately for training A+B, B, all updates and combined forward. Initialization, compilation and integrity work count toward total cost.

Use one set of host-independent ceilings. CPU <10,800 s, wall <12,600 s, each arm <240 CPU s, setup including preflight and pilot <1,500 CPU s. Project each aggregate as incurred + 1.10 × 12 × measured pilot seed + 1 s. For each arm charge 1.35 × max(measured CPU, non-update CPU + 7 × first 64 updates' CPU). Require >2.2× headroom on every local projection when accepting this build. Future admission uses the same absolute caps. No hostname overrides. Default external setup allowance is 15 s on each clock.

From the repository root with K13_ARCHIVE set to the verified ZIP and fresh output paths, run only these two commands for this stage.

```sh
python -m training.experiments.k25 PREFLIGHT --archive "$K13_ARCHIVE" --out runs/k25-check
python -m training.experiments.k25 PILOT --archive "$K13_ARCHIVE" --out runs/k25-pilot
```

PILOT repeats the full test inventory, zero skips required, then runs only seed 4101. Inspect both `eligible` and `local_margin_ok` in the report. No efficacy inference from sizing.
