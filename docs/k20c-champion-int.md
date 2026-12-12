# K20c on the standalone champion architecture

This is a one-seed CPU development pilot. The immutable starting point is the
six-file P3b export of cb3909e, 5,000 steps, 12 blocks at width 768, 12 heads,
512-byte context. It shares Wave 3 geometry. The 1.9011 checkpoint was not
saved. No comparison is made against that historical score.

## Frozen pilot plan

Use seed 977. The standalone 1e560f9 overlay updates 4,608 centered row
scales on the last block. P3b's 48 binary matrices stay frozen in every arm.
K20c changes only the input to the last block. The fixed and integrated heads
share the initial draw and row scales. Fixed installs the 768-wide identity
table and drops the optimizer, as in 4d2fed6. Integrated learns every one of
589,824 bits, with signed int8 evidence, stock NS-3 BiVote, separate stochastic
rounding, 768 alpha and 768 beta values and K26 checked uint64 Adam clocks.
The anneal spans 768 ticks. The pilot uses ticks 0 through 255.

Each arm sees the first 131,073 bytes of Emma, then the first 131,073 bytes
of Persuasion from the pinned K13 archive. Each book has 16 durable sessions
of eight updates of two independent 512-target rows. The boundary byte
overlaps as context only. The ordinary standalone mode retains eight 128-target
windows, with optional replay. Both modes save the same 64-window reservoir.
Paired mode is fresh only. No test text, filename, prompt, tuning, or
retrieval enters a training step. No checkpoints are selected by test loss.

After all updates freeze, obtain eight previously unseen original English
prose samples, 513–1,200 UTF-8 bytes each, from blinded writers, split equally
by document count between fiction and nonfiction. Use once, no selection
by score. Validate all comparison pools before scoring. Reject literal 32-
or 128-byte matches on raw and normalized data and normalized character
five-gram Jaccard at or above 0.50. Use the whole two training books, Alice
and the P3b evaluation slice as comparison pools. The original FineWeb
pretraining stream is unavailable. This pilot cannot establish a complete
historical contamination audit, independent publication or certification.

Score all original bytes in native Engine B, exactly once each, at both
initialization and the final frozen snapshot. Reset at each document and
every 512 bytes. Charge 8 bits for the unconditioned first byte. All other
distributions are normalized on a revealed prefix before the target enters
the decoder. No side information. Sum FP64 negative log2 probability, divide
by total bytes. Final bpb is primary. Recompute scores and verify arithmetic
round trips independently from the raw logit receipts.

## Decision fixed before training

Advance to a full audited champion-scale evaluation only for a positive
clean bpb gain over **both** matched controls, latency within **1.08×** and
peak RAM strictly below **10,000,000,000 bytes**. Otherwise **diagnose-first**.
Measure against bare using the ratio of mean full step times, mean of matched
step ratios and ratio of mean 512-byte forward times. Record native prefill
separately. Time all 256 steps including the complete update, with durable
publication timed separately. Time 96 FP32 forward replays after 10 warmups
per placement, plus 12 native prefills after one warmup on each of three
placements. Pin concurrent workers to separate cores and rotate every 32
updates. Report the sum of worker and coordinator RSS watermarks per phase,
then the larger phase. This is a diagnostic, with no confidence interval,
deployment approval or authorization for further runs.

## Reproduction

Linux x86-64, GCC 14, Python 3.13, CPU Torch 2.15.0, NumPy 2.5.5 and
orjson 3.13.0. Use three physical cores. Keep the export read-only and
stores private. Set these variables to absolute paths.

* `P3B` points to the [P3b export](https://drive.google.com/drive/folders/1F2IjY-2z-6477X4tIxVzMzrHl1GtxbHx). Use the six payloads and hash list in [STANDALONE.md](../bench/cpu/STANDALONE.md).
* `HIVEMIND_P3_ARTIFACT_DIR` points to the [legacy P3 pair](https://drive.google.com/drive/folders/1TZIgNUur968sHiXhc9A4YtRrc5KgDmyw) for the optional mixed-state regression. This fixture is never used as the pilot model.
* `K13_ARCHIVE` points to [gutenberg.zip](https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/gutenberg.zip). The runner verifies its SHA-256.
* `R` is a new private working directory. `PANEL` is a sealed directory of eight independent UTF-8 .txt files, available only after training. The filed pilot texts are retired and may only be used for reproduction.

Run from the repository root with the CPU environment active. The source
worktree is separate because the pinned native probe checks W13 source bytes.
Do not substitute a checkout with local edits. Require zero skipped or failed
checks in both preflights before training. The repository comparison is
separate because of known missing workflow and report fixtures on the base.

```sh
set -eu
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export K13_ARCHIVE P3B HIVEMIND_P3_ARTIFACT_DIR
git worktree add --detach "$R/source" 4d2fed6e4c377582adba652256af1a11f05d1c39
for i in 1 2; do
  (cd "$R/source" && taskset -c 0,2 python -m training.experiments.k20c.run preflight "$R/orig$i")
  make -C bench/cpu standalone check selftest check-engine check-device
  python -m pytest -q -rs tests/test_k20c_champion.py tests/test_update_store.py \
    tests/test_ondevice.py tests/test_simd_update.py bench/cpu --junitxml="$R/integ$i.xml"
done
python bench/cpu/k20c_pilot.py train --work "$R/pilot" --export "$P3B" --archive "$K13_ARCHIVE" --cpus 0 2 4
python bench/cpu/k20c_pilot.py score --work "$R/pilot" --export "$P3B" --archive "$K13_ARCHIVE" --cpus 0 2 4 --panel "$PANEL"
python bench/cpu/k20c_verify.py "$PANEL" "$R/pilot" > "$R/verification.json"
```

For ordinary standalone use add `--arm integrated --seed 977` to the
[W13 CLI](../bench/cpu/STANDALONE.md). The equivalent Python arguments are
`arm="integrated", seed=977`. Omit the arm for legacy W13. Choose a new store
per arm, seed and batch mode. Use `--paired` only to open paired stores.
Finish an interrupted update with the same digest-matched input. Keep the
K20c mode manifest with its private store. The integrated snapshot exceeds
the 256 KiB contract and requires the experimental reader.

The scored path is incremental Engine B. The read sees slots 1 through t
and a zero null slot when predicting byte t+1. Key s ends at s−1 and its
value is built from input s. Byte features are rebuilt from the committed
head on publication or rollback. KV and read prefixes reset together. The
packed switch table is the only persisted projection, with one int8 evidence
counter per bit. The derivative path uses full FP32 projections in memory.

## Filed pilot

**Diagnose-first.** The [pilot and audit pack](https://drive.google.com/drive/folders/15l6_Pc0ghks67TWl4QYcMcKes5VzJYzw)
record a one-seed development result on 4,961 previously unseen English bytes.
The panel was written after the final updates. The exact and lexical
scans found no matches against the named pools. Historical pretraining
overlap and independent custody remain unverified. The local numerical
gates passed. Gains were 0.009247686840 bpb over bare and 0.009473325159
over fixed. Watch v1.1 requires stronger provenance to call a gain clean.

| Arm | Frozen post-update bpb | Mean step vs bare | Mean FP32 forward vs bare |
|---|---:|---:|---:|
| Bare | 2.1068335432797616 | 1.000000× | 1.000000× |
| Fixed | 2.107059181598523 | 1.013009× | 1.004447× |
| Integrated | 2.0975858564399696 | 1.063175× | 1.007213× |

The mean paired integrated step ratio was 1.063677× and the native prefill
ratio was 0.991379×. The whole-pilot RSS upper bound was
2,730,921,984 bytes. All 32 integrated snapshots were 823,464 bytes
each, exactly **561,320 bytes above the 262,144-byte contract cap**.
The corresponding bare and fixed files were 133,030 bytes each.

Both preflights passed 106 pinned and 114 integration checks, including
45 new cases. The repository suite had 1,150 passes against 1,112 on
the base. All 83 existing failures, four collection errors and 21 skips
matched by test ID. A further 100 interrupted publications on clones of
the final two integrated states produced zero torn snapshots.
