# S-W12b full-model continual CPU test

This is an opt-in benchmark. Use Linux, a CPU build of PyTorch 2.15, NumPy
and the seven verified [P3b files](S-W8.md). Keep the snapshot directory
private. The commands assume an empty scratch area outside the repository.
Use four available CPU IDs. The measured set was 0,1,2,4.

## Reproduce

Run at the repository root on the S-W12b branch. The training and scoring
drivers resolve the measured modules from separate clean Git checkouts.

```sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
git fetch origin codex/speed-w12-full48-train codex/speed-w9b-100sess
git worktree add --detach "$WORK/base" c14316f12a42271bcc71d9557eb341ff7dcc33e7
git worktree add --detach "$WORK/persistence" e30c3271fa45166f4128fac3dca6a9b0fd8dcf84
git clone --depth 1 --branch v3.13.5 --single-branch --no-checkout \
    https://github.com/python/cpython.git "$WORK/cpython"
make -C "$WORK/base/bench/cpu" check-engine
python bench/cpu/full48_streams.py "$WORK/cpython" "$P3B/p3b_eval_slice.bin" "$WORK/streams"
taskset -c 0,1,2,4 python bench/cpu/bench_full48_continual.py \
    "$WORK/base" "$P3B" "$WORK/streams" "$WORK/baseline"
taskset -c 0,1,2,4 python bench/cpu/verify_full48_continual.py \
    "$WORK/base" "$P3B" "$WORK/streams" "$WORK/baseline"
taskset -c 0,1,2,4 python bench/cpu/bench_last_block_matched.py \
    "$WORK/persistence" "$P3B" "$WORK/streams" "$WORK/matched.json"
python -m pytest -q bench/cpu/test_full48*.py tests/test_subspace_ns3.py
```

The verifier returns 1 on any failed keep line. See `verification.json`
and the full per-step and per-projection records in `sessions.json`.
To reproduce the historical comparison, run
`python bench/cpu/full48_comparison.py ORIGINAL_SESSIONS_JSON` with the
[guarded S-W9b sessions.json](https://drive.google.com/drive/folders/1vi_4f1Om7RJ6FC7hY9RrbqIVALNhxJsb).
The matched run uses that trainer unchanged with the new inputs.

## What persists

S-W12 enforces an eight-step lifetime, with two warmup steps, a check that
no bits flip during warmup, and an exact match between Adam clocks and
the window step. It cannot advance a completed checkpoint to step nine.
Each process therefore starts a new eight-step window with seed 1200 plus
the session number. All 48 installed matrices carry over exactly, including
the packed bits, FP32 alpha and beta. Row density is rebuilt from bits,
and the original P3b row means remain the anchors. Adam, evidence, governor,
RNG and window counters start fresh. This tests cumulative weight adaptation.
S-W9b instead retains Adam across windows and leaves the bits fixed.

Every cycle writes and syncs a full native NPZ and restores it into a fresh
model, comparing the complete optimizer, evidence, RNG, governor and model
fingerprint. The store keeps the latest such NPZ plus every completed
window's exact model and metadata. An old NPZ is retired only after the new
full checkpoint passes restore and the boundary and metadata have been synced.
This is a single-writer benchmark, without concurrent updates or a crash
recovery protocol for the driver. The disk gate uses the high-water mark
before rotation, including both NPZs, all saved boundaries and metadata,
taking the larger of logical and allocated bytes. Cumulative NPZ write
volume is also reported. GB and MB are decimal.

## What is scored

Each of five blocks of sessions has two documentation, two C and one
Python sample. SHA-256 order fixes both the candidate files and the order
within each block. The selector excludes all 128-byte matches with the
pinned development trees, format joins, full P3b evaluation file and other
streams. This is a check against known development material. Pretraining
membership is unknown. The first 1,024 targets train the model and the
next 1,024 measure incoming minus outgoing bpb. Only the context byte at
the split is shared. No session is omitted or clipped.

Each new process authenticates and reinstalls its predecessor. Each rollback
reconstructs the incoming model from P3b and the preceding boundary, including
rollback to P3b itself on cycle 1. Independent reads check every saved model.
Parity uses exact installed model hashes and repeated local bpb. Only after
all updates finish does the verifier score the frozen original and each
reopened boundary on 256 independent 512-byte blocks (130,816 targets).
Drift is the signed difference from that frozen score. It is never summed
from rounded step differences. No score controls updates or retention.

The cycle clock covers checked input and model load, eight training and
voting steps, durable publication, full reload, verification and rotation.
`wall_s` excludes the pre-update local probe. `wall_with_probe_s` keeps that
interval. `process_wall_s` also includes interpreter overhead, local rescoring
and rollback. Held scoring runs separately. RSS is the maximum Linux
per-process high-water mark across cycles and independent verification.
