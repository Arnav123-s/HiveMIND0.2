# K26 standalone adapter return · 12 December 2026

**Hold deployment.** The bounded Linux CPU adapters passed all **59 K26 tests** with zero measured reload, resume or rollback drift. The unchanged L3 suite passed **172 of 174**, up from 123. I chose bounded adapters to preserve frozen P3b bits and keep snapshots below 256 KiB. Both research mechanisms need changes to the locked contract before they can ship in full.

[Branch](https://github.com/Arnav123-s/HiveMIND0.2/tree/core/k26-l1v2-adapters) · [Runtime 0a95a7c](https://github.com/Arnav123-s/HiveMIND0.2/commit/0a95a7c249f65502b4beef10269ea9a57876e04a) · [Build and flag guide](https://github.com/Arnav123-s/HiveMIND0.2/blob/core/k26-l1v2-adapters/docs/k26-l1v2-adapters.md) · [Machine-readable results](https://github.com/Arnav123-s/HiveMIND0.2/blob/core/k26-l1v2-adapters/results/core-k26-l1v2-adapters/verification.json)

## What the flags do

One build supports all four modes. The private store binds flags to the base export and schema. Opening it with a different combination fails before mutation.

| CPU mode | Peak RSS in bytes | Snapshot in bytes | Observed effect |
|---|---:|---:|---|
| Both off | 764,100,608 | 136,810 | Reference trajectory |
| K20c | 776,175,616 | 188,268 | Learned read changed logits |
| K24 | 802,865,152 | 188,176 | Signed state changed, bare logits preserved |
| Both on | 827,072,512 | 239,634 | K20c logits preserved, signed state followed its gradients |

Each lifecycle ran in an isolated process with a deterministic six-payload fixture at full P3b geometry, 12 blocks × 768, 84,934,656 backbone switches. Peak is Linux ru_maxrss × 1,024 including import, learning, evaluation, publication, reload and rollback. Size is the first eight-window NPZ. Both the serializer and decoder enforce 262,144 bytes per object. All measured processes stayed under the stricter 2,000,000,000-byte blueprint ceiling and the requested 10 GB. The L3 timed process peaked at 1,086,455,808 bytes. These are per-process observations on one host.

**K20c.** The [pinned read](https://github.com/Arnav123-s/HiveMIND0.2/blob/4d2fed6/training/experiments/k20b/model.py) runs before the final block in training and serving. Read values and weight gradients matched the original implementation byte for byte at lengths 1, 64, 128 and 512. The external width-768 head learns all row scales and offsets plus 16 of 768 binary columns per row. Other columns regenerate from a private seed. This extends the untreated graph. Full fast evidence alone would take 589,824 bytes. The screen’s width-128 checkpoint cannot be loaded directly.

**K24.** The [pinned signed update](https://github.com/Arnav123-s/HiveMIND0.2/blob/bf153b2/training/experiments/k24/vote.py) matched bits, fast and slow evidence, governor and both RNGs at every step of a 64-update full-bank comparison with 205 crossings. The adapter computes votes from actual gradients of projections 45–47 and tracks 9,216 shadow switches, two columns per row. Fast evidence resets on crossing while slow evidence survives. **No K24 switch change reaches serving.** The [K24 design](https://github.com/Arnav123-s/HiveMIND0.2/blob/bf153b2/docs/k24-signed-evidence-retention.md) requires deployed flips to test retention. Locked v1 freezes those bits and full signed history alone needs 169,869,312 bytes. Deployment needs versioned mutable-bit storage, repacking and a separate qualification. No retention or screen result is inferred here.

## Parity and durability

* **Flags off.** Compared strict K26 with a separate build of `1e560f9` on identical inputs. All 16 losses, 17 common state digests and eight 64/512-byte logit hashes matched, covering base, fresh learning, replay and rollback. Clock values were normalized to little-endian uint64 for comparison across schemas. NPZ envelopes differ intentionally.
* **Flags on.** All 32 per-window dense and auto-dispatched states and losses matched. K20c state and logits were identical with and without K24. K24 tracked the changed gradients when stacked. K24 alone preserved baseline logits. The 64/512-byte state, logit and NLL comparisons were bit-exact on reload, interrupted replay and rollback. Exact retries returned receipts without retraining. The CLI tests started a fresh interpreter for each operation in all four modes.
* **Learning clocks.** One checked uint64 tick per 128-target window, including warmup. Tests crossed 2²⁴, advanced from 2³² and from above 2⁵³, and refused overflow before mutation. Verified migration compares old FP32 Adam clocks to integer global time through 2²⁴ and requires the original digest-matched slice. The self-contained sw9-2 envelope includes the 16,896-float overlay, clocks, moments, RNGs, replay pool, input, cursor, phase and numbered receipt, plus flag-specific state. Flag-specific fields require this reader.
* **Recovery.** Each mode completed 130 mixed fresh/replay sessions, 131 exact opens including base, 128-object retention with durable pins, and five numbered restores including BASE. All 400 forced process deaths across the ten W13 object and HEAD cuts recovered the expected generation without tears. Numbered rollback publishes a new SHA and sequence while restoring learned bytes. Tests also reject corrupted archives, wrong flags, stale writers, invalid swaps and rejected evaluations.

## Contract and unit results

| Check | Result |
|---|---|
| Native build, kernel checks, self-test, forced fallback and device checks | Passed |
| K26 unit, full-geometry parity, ABI, history, CLI and crash coverage | 59 passed, 0 failed, 0 skipped |
| All adapter and adjacent CPU tests, including K26 | 126 passed, 0 failed, 2 private-artifact skips |
| Unmodified L3, base → K26 | 123 → 172 passed, 51 → 2 failed, 0 skipped |
| L3 §4 Core–Speed | 14 passed and 6 failed on base → 20 passed |
| L3 §1 clocks and §5 parity | 8/8 and 27/27 passed |
| L3 focused Core selector and negative controls | 27/27 and 93/93 passed, both subsets of the full run |
| All repository unit files with continued collection | 1,153 passed, 83 failed, 21 skipped, 4 collection errors |
| Same suite on the base | 1,112 passed, 83 failed, 21 skipped, 4 collection errors |

The [L3 report](https://github.com/Arnav123-s/HiveMIND0.2/blob/f3ac745/CONTRACT-REPORT.md) and local base run both give **14 passes**, six failures in §4. The L3 selector checks the shared Core interface against W13. It supplies no adapter flags. The K26 matrix separately exercises both enabled mechanisms.

1. `test_empty_directory_native_startup` still fails. The native executable needs external packed, scale and shared data. The [P3b folder](https://drive.google.com/drive/folders/1F2IjY-2z-6477X4tIxVzMzrHl1GtxbHx) exposed hashes and a summary but lacked the six trained payloads. The Python CPU harness with native Engine B passed fixture tests. A self-contained native release, trained holdout quality, three-platform memory admission, paired replay and speed gates remain unverified.
2. `test_rollback_is_a_new_publication` still fails on the implicit, unnumbered W13 API. Its checkout selects the retained SHA as required by the inherited pruning and crash tests. L3 expects a fresh SHA on the same call. Explicit stores and both adapters require numbered calls and passed the fresh-publication tests.

Two further limits matter for operation. Missing or corrupt HEAD fails closed. The strict API does not yet start a new request epoch from a verified backup when numbering is lost. RSS checks include native reservations and per-phase trainer allowances, but Python and BLAS allocations still lack a proved per-platform bound.

The native thread-choice assertion at `test_device_plan.cpp:38` was intermittent. The initial and final runs passed. Two intermediate runs failed, one concurrent with other tests and one isolated. The planner must fall back to one scalar thread above 10% sample spread. No timing threshold or expected choice was changed in the tests.

The normal `python -m pytest -q tests` stopped on four missing-file collection errors. Three import the archived `grow.yml` and one imports private `work-order-cases.json`. Continued collection covered all 100 unit files in two clean archives. All 1,220 inherited outcomes matched by test ID. The 41 added unit cases passed. The repository’s exclusion list covers 80 failing cases. The other three are the two trainer golden digests and the 30-step margin-off result in `test_binary_train.py`. Both revisions failed them on this host. All controls and expected values were left intact.

## Reproduction

The base is `1e560f97c594e63ebd93582db350ea897ac914d1`. The supplied K20c SHA resolved on `core/k20c-learned-long-range`. K24 resolved on `core/k24-signed-evidence-retention`. The [Drive blueprint](https://docs.google.com/document/d/1K2RmpTYexQFIx60u5q-BRE5KE9zMXM0r/edit) matched L3’s SHA-256 `75063ee52806b5b80b4c73fc41381d84b80756a343af0b62ba57ec56f26dc175`. The pinned Git trees lack `docs/blueprint-v2.md`.

Linux x86-64, AMD EPYC 9V74, quota of four CPUs, Python 3.13.5, PyTorch 2.15.0+cpu, NumPy 2.5.5, pytest 9.2.0, GCC 14.2, zero GPUs. The comparison scripts require the pinned Git objects locally. The L3 test came directly from `lab/l3-contract-suite` at `f3ac745`. Its SHA-256 was `31dc07c96e171c0dd527dcbe1c0c9e67b14a8b78afce6463c72931b860df5ce4` before and after execution.

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MKL_CBWR=AVX2
make -C bench/cpu standalone check selftest check-engine check-device
python bench/cpu/check_k26_sources.py
python bench/cpu/check_k26_bare.py
python -m pytest -q -rs tests/test_k26_adapters.py tests/test_update_store.py tests/test_ondevice.py tests/test_simd_update.py bench/cpu
python -m pytest -q tests --continue-on-collection-errors
D=$(mktemp -d)
git archive HEAD | tar -xC "$D"
git show f3ac745:tests/test_blueprint-v2_contract.py > "$D/tests/test_blueprint-v2_contract.py"
(cd "$D" && HMB_CORE_MODULE=training.experiments.k26 python -m pytest -q -s tests/test_blueprint-v2_contract.py --tb=short)
```
