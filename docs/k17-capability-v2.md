# K17 · Give rotary attention finer byte resolution

**One change.** Use a different set of angular frequencies in the existing
rotary position encoding (RoPE) of every query and key. Train from scratch.
The sole endpoint is bits per byte on held-out *Persuasion* immediately after B.

## Why a byte model might benefit

In a 64-byte row, predicting the next letter can depend on which of several
nearby vowels, consonants or separators occurred one, two or three places
back. The same letters in a different order can imply different continuations.
A small attention head has only eight coordinate pairs to locate those cues.
With the stock frequencies, four pairs rotate by less than one radian across
the entire row. Spending more of that capacity on short distances may help
the binary projections assign different scores to similar keys at those lags.

For a concrete measure, average the cosine of each pair's phase difference
at separation r. This is the normalized positional dot product for identical
vectors with equal energy per pair.

| Distance in bytes | Stock, head width 16 | K17 |
| ---: | ---: | ---: |
| 1 | 0.9356 | 0.5885 |
| 2 | 0.7960 | 0.4136 |
| 3 | 0.6929 | 0.3219 |

This geometry changes in every layer and affects every next-byte gradient.
It gives the projections more distinct short-lag signals without requiring
them to amplify a tiny angular change. It predicts no particular bpb gain.
The faster rotations can also confuse distant offsets or weaken long-span
dependencies. The same-author, short-context panel cannot settle that risk
at product scale. A gain of 0.030 bpb corresponds to about 492 bits over
the registered B panel.

## What happens

1. Embed the current byte and compute the ordinary normalized Q, K and V
   projections. For head width h, pair coordinate j with j + m, where
   m = h/2 and j runs from 0 to m−1.
2. In the control, angular speed is 1 / 10000^(j/m) radians per byte.
   In K17 it is **2.5 / 64^(j/m)**. The upper speed stays below π.
   At width 16 the slowest pair still turns 4.14 radians over 63 positions.
   The constants are fixed across widths, layers, heads and training steps.
3. At zero-based position t form cosine c and sine s of t times that speed
   in FP32. Map each Q and K pair (a,b) to (ac−bs, as+bc).
   The dot product now depends on the difference of the two positions.
   Compute ordinary masked attention over the unchanged values. Position
   zero has identity rotation. Every row starts at zero.
4. Apply the existing output projection, residuals, feed-forward layers and
   tied byte head. Use exactly the existing next-byte margin loss, backward
   pass and BiVote updates. No other objective or learned coefficient enters.
   K17 changes neither switch count nor optimizer state. Shared embedding,
   normalization, scales, offsets and training state retain the baseline's
   mixed precision and storage types.
5. Decode with the same frequencies. Offset a new query and key by the
   number of cached tokens. Store rotated keys once. Invalidate the cache
   on reset, context rebuild or table replacement. There is no cross-row
   input channel, external memory, prediction bank, vote adjustment, replay,
   lock or auxiliary head. The exclusions follow the Drive ledger and the
   three K15 dispositions.

## Exact implementation and controls

The branch starts at main `95ad061608d325075a99f173121297f10ee0c825`.
Use the binary trainer from `d2504bd`, identical to Wave 3 `cb3909e`
(SHA-256 `7a82aa16e3a8aed1ef8e97e6f13e59964b951975c3108f457108390b037e4521`).
Compare fresh controls using the text path of K15-C1 `876f661`. The previous
byte experiment is excluded. Production code is unchanged.

In `training/experiments/k17/`, `sources.py` materializes exact Git blobs in a
temporary directory. `model.py` uses stock Tiny for control. ByteRotary overrides
only hidden(), passing one shared table through stock blocks. Round table
length up to a multiple of four for consistent vectorized sin/cos, then slice.
`engines.patch` enables table replacement in the temporary packed engines.
Engine A (`0f5f174`) accepts the offset-aware generator. Engine B
(`9b43f4f`) reads the identical 512 × 32 cosine and sine values from a
131,072-byte FP32 sidecar into its existing buffers. The file contains fixed
positions only. Both consume the same real five-update control export so
timing isolates the mechanism. B uses the K15 scalar backend because the
AVX packer has a known defect.

## Frozen comparison

- Six paired seeds **101, 202, 303, 404, 505, 606**. Keep K15's sample
  size. There is no new power estimate for K17. Alternate arm order,
  control first at 101. Each arm gets a fresh process on the pair's pinned
  core, deterministic FP32, one Torch thread and hidden CUDA devices.
  Require matching starting hashes including bits, evidence, model, scales,
  optimizer, governors and both RNGs. Verify exact K15 tape and panel hashes.
- Tiny(3,64), four heads, context 64, batch 16, fast sync and batched NS3.
  Use K13 `a892d07` verified raw Gutenberg data. Stream 384 sequential
  updates of A (*Emma*) then 384 of B (*Persuasion*), each starting at
  byte zero, 393,216 targets per book, no wrap. Carry training state across
  the seam, reset context and use zero-based global step / 768 for done.
  No D or extra training. Omit K15's subsequent task phase entirely.
- For each book reshape raw bytes [408005,424645) into 256 disjoint
  65-byte rows. Average plain, unweighted next-byte cross-entropy over all
  16,384 targets and divide by ln 2, with gradients off and no updates.
  Record A after A and B as diagnostics. Score B once after B.
- For each seed take **control B bpb minus K17 B bpb**. Use the six
  differences as observations. Form separate one-sided 95% Student t
  limits, mean ± 2.0150483733330233 × sample SD / √6. These limits quantify
  seed variation conditional on the fixed texts.

| Valid, within-budget screen | Decision |
| --- | --- |
| Lower limit ≥ +0.030 bpb | PASS |
| Upper limit < +0.015 bpb | KILL |
| All other cases, including upper limit exactly +0.015 | INCONCLUSIVE |

No other quality gate. No seed substitutions, checkpoint selection,
optional stopping or added pairs. Missing, mismatched, nonfinite or
over-budget results and parity failures stop the run without a quality
verdict. No favorable bpb can override them.

## Frozen cost and correctness checks

All treatment/control time ratios must be **≤1.08×**. Charge the sum of
text update wall times including loss through BiVote finish, excluding
generation, hashing and scoring. Separately sum 200 no-grad 1 × 64 forwards
after 20 warmups per arm on the first B panel row at B-end. Divide sums
across seeds. Preflight also checks matched small training and forward
blocks, five interleaved full-width Tiny(12,768) updates per arm at 16 × 64,
and packed B decode in two 256-token runs per side, alternating eight-token
blocks and exchanging allocations.

Require **≤16 MiB** extra peak RSS for every matched pair, including
isolated small, full-width and packed decode preflight workers. Also enforce
that increment on full-width glibc live allocation samples at 5 ms intervals.
RSS is the Linux high-water mark. Sampling alone can miss short spikes.
Require zero swap, <10,000,000,000 bytes per arm and for the aggregate
screen bound. Full-width probes measure feasibility at context 64 only.

Require exact stock-off and independent table-injected stock-on logits
and state through 30 updates including reload at 15. Check all 63 future
suffix perturbations, row isolation, zero future gradients, active treatment,
all offsets and unchanged position zero. Require identical packed table
hashes, exact cached logits and KV replay against exported tables in A,
and bitwise full versus 40+24 and 1+63 decode in B, including reset and
causality checks. Separately retain K15's ≤1e−5 absolute drift safeguard
between A's differently shaped FP32 kernels. Cross-engine logit equality
is outside this comparison.

**SCREEN ceiling** is 5,400 aggregate CPU seconds (1.5 CPU-h), 4,200 s
wall and zero GPU. Preflight uses two fresh seed-977 workers with 128
updates and the full scoring workload on training bytes only. For each,
replace measured loop time by six times itself. Pad the slower total by
50% and round up to seconds. Stop above 360 s per arm. Charge twelve
such arms for CPU and six serial arms on two lanes for wall, plus 30 s
each for coordination. Project 128 MiB for the parent plus the larger
worker peak padded by 64 MiB per lane. The runner enforces worker timeouts,
aggregate budgets and a sum of per-lane RSS maxima plus parent. Preflight
is separate from SCREEN.

## Reproduce

Use Linux x86-64, glibc 2.33+, Python 3.10+, CPU PyTorch, NumPy, Git,
GNU patch, taskset and g++ with OpenMP. Set K13_ARCHIVE to the pinned
Gutenberg ZIP for offline data, otherwise the runner downloads and verifies
it. Run from the root with an unused output directory.

```bash
lab=training/experiments/k17/run.py
python "$lab" PREFLIGHT --out runs/k17
python "$lab" PLAN --out runs/k17
python "$lab" VERIFY --out runs/k17
```

The separate record command is `python "$lab" SCREEN --out runs/k17 --jobs 2`.
Use the same lane count throughout. VERIFY recomputes the plan and checks
the preflight, source, environment and receipt hashes. SCREEN writes its
plan exclusively before launching any arms. Keep all receipts on failure.
Checksums detect drift and accidental edits, without authenticating the author.
