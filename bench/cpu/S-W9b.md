# S-W9b · 100 persistent CPU sessions

Use the original [P3b export](S-W8.md) and [S-W9](S-W9.md) environment. The
Git history must include `758afd5` and `a0e8d33`. Use a clean working tree,
a new results directory and an idle cloud CPU. Leave the snapshot store private.

```sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
make -C bench/cpu check-engine
python -m pytest -q -rs -W error::DeprecationWarning tests/test_update_store.py \
    tests/test_ondevice.py tests/test_binary_train.py tests/test_equal_bytes_runner.py \
    bench/cpu/test_p3_engine.py bench/cpu/test_persistence.py
python bench/cpu/bench_persistence.py "$P3B" "$RESULTS" --threads 4 --sessions 100
```

The default remains the original 25-stream benchmark. The 100-session run
gates the **maximum** of all 100 outgoing held-out losses minus the measured
P3b loss. It reports both endpoints and the first session attaining the
maximum. A later recovery cannot erase an earlier breach. Local gain is
incoming minus outgoing loss on the same session's next 1,024 targets.
Only session 100 has a minimum gain. The improving fraction counts strictly
positive gains. Check the raw numbers in `sessions.json` before rounding.

## Stream selection

The [filed manifest](https://drive.google.com/drive/folders/1QXuL96rRJXMKkiEtBJGtaKs_zOo06gnJ)
was fixed before scoring. Both arms start with an empty store and read these
same 100 files in order. The selector first regenerates and verifies the S-W9
manifest. It walks the S-W9 Git tree in SHA-256 order of file paths and takes
one eligible 2,049-byte sample per file, starting at the midpoint of valid
offsets and backing up by 64 bytes as needed. It skips README, coordination,
benchmark, experiment and evaluation paths as specified in
`persistence_streams.py`. No loss, gain or model output enters selection.

No stream may share a 128-byte run with the full evaluation slice, README
files, S-W8 format inputs, the previous 25 files or an earlier stream.
The same exclusion holds between a stream's training and probe intervals.
They share a single boundary byte. Searching for aligned 64-byte chunks
rejects all overlaps of 128 bytes and some shorter ones. Sampled files
must match the pinned revision. The selector checks the full manifest hash,
including the offsets and separate train/probe hashes. This checks novelty
relative to documented development data. Pretraining membership is unknown.

## Guard on persisted updates

S-W8b fixes row means but its scale clamps are broad. Persistent Adam steps
can move all three scale vectors far from their original values. The store
now projects each of the three vectors separately after every moving step.
For fan-in `k`, let `d = alpha - alpha_P3b` and `R = (2 / sqrt(k)) / 8`.
If `rms(d) > R`, install `alpha_P3b + d * R / rms(d)`. Recompute beta with
the existing mean anchor. This preserves the direction of the displacement
and keeps individual scale clamps intact. The radius is fixed in units of
the trainer's initialization scale, independent of the stream and session.
This is a bound on parameter movement. The bpb limit is checked empirically.

Standalone S-W8b stays unchanged. The store still takes two moment-only
steps and six moving steps, and retains both Adam moments and clocks. The
guard needs no serialized state. Loading or rolling back a pre-guard object
reproduces it exactly. The next moving step enforces the radius.

## Checks and accounting

Each interpreter loads the last durable HEAD, performs eight updates on
fresh windows, then validates, syncs and publishes its snapshot. The timer
spans that entire cycle, including input and model checks. Startup and
offline scoring are separate. The scorer evaluates every incoming and
outgoing state on the same 256 independent 512-byte blocks, reusing just
the frozen prefix and checking against an unsplit forward. The held-out
scores never enter the optimizer or the publication decision.

The suite compares the base, each next-process load and the final reopen.
It rolls back to session 50, the peak if distinct and earlier than 100,
session 12, session 1 and P3b in descending order. Each rollback gets
another independent reopen and a packed-engine probe. The separate README
replay run checks a step-four restart. Neither its scores nor its replay
inputs contribute to the 100-session trajectory.

Exit 0 requires peak drift ≤ +0.015 bpb, session-100 gain ≥ 0.001 bpb,
reload and rollback errors ≤ 0.0005 bpb, exact state and logit digests,
P3b parity and the step-four check. The maximum cycle must be under
5 seconds and peak process RSS under 2 decimal GB, including verification
workers. The larger of logical and allocated store sizes must stay within
1 decimal GB. The store includes HEAD and all 100 snapshots. The immutable
export and temporary 402,653,184-byte scoring prefix are separate.
