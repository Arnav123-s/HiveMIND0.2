# S-W9 restart persistence

S-W9 is opt-in. It uses the verified [P3b inputs](S-W8.md) and the
[S-W8b update](S-W8b.md). The model in the original export stays immutable.
Use Python 3.13, CPU PyTorch 2.15, NumPy and pytest on Linux.

On the S-W9b branch, persisted updates also use the
[row-scale guard](S-W9b.md). To reproduce the original 25-session numbers,
use commit `758afd5`. Those historical versions used `sw9-1` snapshots.

The standalone writes `sw9-1-u64` snapshots. Global step, fresh-target
cursor, replay count and all three Adam clocks use checked unsigned 64-bit
integers. A request that would overflow fails before the first update.
Legacy snapshots must pass the usual checks and all three FP32 clocks
must exactly match a step no greater than 16,777,216. To migrate a partial
session, resubmit the original 1,025 bytes for digest validation. The
first successful save writes a new object. A hard link named `<sha>.sw9-1`
preserves the migrated source for rollback outside rolling retention.
Keep it as private as the active snapshots.

## Run an update or roll it back

Use a dedicated, private directory on a local filesystem supporting flock,
atomic rename and directory fsync. Store it on encrypted storage if the
input is sensitive. Snapshots contain up to 64 raw 129-byte replay windows
and two pending draws. Do not publish them as benchmark results.

```sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
U=training/experiments/update_store.py
first=$(python "$U" "$P3B" "$STORE" --stream "$STREAM")
python "$U" "$P3B" "$STORE" --stream "$STREAM" --offset 1024
python "$U" "$P3B" "$STORE" --rollback "$first"
python "$U" "$P3B" "$STORE" --rollback P3b
```

Each call reads 1,025 bytes at the given offset. The saved cursor counts
fresh targets across input streams. The caller supplies the source and
offset. With `--replay`, after the first session six windows are fresh
and two come uniformly from the previous reservoir. Only new windows
enter reservoir sampling. Advance continuous input by 768 targets in
these sessions. Eight fresh windows is the default.

For a partial update, call `UpdateStore(export, folder).advance(data, stop=4)`
on a store instance and then call `save()` on the same instance. Reopen the
store and pass the same input to `advance(data)` to finish the remaining
steps. A different input hash fails. The snapshot restores pending replay
draws, both CPU RNG states, Adam moments and bias-correction clocks. The
two moment-only steps start each new eight-step session. The anchor always
comes from P3b. No bit evidence crosses a session boundary.

Pass a verified `P3Model` as `engine=` to update the packed model at each
publication, reload or rollback. Swap between requests. The store owns the
trainer and CPU RNG in its process. A concurrent writer whose parent has
changed must reload. `save(evaluate=predicate)` requires a boolean pass on
the candidate model. A rejection or exception reloads the published state.
Normal opens fail closed on corruption. The explicit rollback command can
recover a retained snapshot even when the active object is unreadable.

The store validates a non-pickle NPZ, syncs it, atomically renames it by
SHA-256 and syncs the directory. It then publishes HEAD the same way.
Snapshots are self-contained relative to P3b. Retention keeps the active
snapshot and up to 127 other recent objects. Schema or base mismatches fail.
Hashes detect corruption. Anyone with write access to both HEAD and the
objects is trusted.

## Reproduce the cloud CPU checks

Use a checkout containing commit `a0e8d33`, a new results directory and the
thread settings above. Keep the CPUs free of other workloads during timing.

```sh
make -C bench/cpu check-engine
python -m pytest -q -rs tests/test_update_store.py tests/test_ondevice.py \
    tests/test_binary_train.py tests/test_equal_bytes_runner.py bench/cpu/test_p3_engine.py
python bench/cpu/bench_persistence.py "$P3B" "$RESULTS" --threads 4
```

The suite fixes 25 source paths and orders them by SHA-256 of the path.
The first eligible offset starts at the middle of the possible range and
backs up by 64 bytes on overlap. It checks the pinned file bytes and
excludes common runs of 128 bytes with the full evaluation tail, README,
previous format samples and earlier streams. This is independence from
the documented S-W8 and S-W8b streams. Pretraining membership is unknown.

Each fresh process loads the previous committed model, trains on the
first 1,024 next-byte targets in eight windows and saves. Wall time includes
thread setup, input, export verification, model and optimizer restoration,
state fingerprints, updates, validation of the serialized state and durable
publication. Interpreter startup and offline scoring are separate. The gate
uses the slowest cycle. Peak RSS is the highest Linux process high-water
mark in bytes. Both allocated and logical storage cover the whole primary
store including HEAD. Temporary validation files and the base export are
outside the snapshot store.

Local gain is the incoming score minus the outgoing score on the next
1,024 targets. The input and probe share one boundary byte. Offline scoring
streams the 256 independent 512-byte blocks through the frozen prefix once
and replays block 11 for each saved and reloaded state. An unsplit forward
checks the first block for each score. Every logit and the complete
resumable state are hashed. Drift always subtracts the original measured
P3b score. The exported score is reported separately.

The suite checks session 25 on reopening, then restores sessions 12 and 1
and P3b, reopening each in another process. It also runs a separate
fresh-only versus replay README comparison and interrupts the second replay
session at step four. The historical forgetting target is diagnostic for
this run. The primary verdict uses the requested 25-stream limits, exact
state and logit checks, and the exported P3b parity check.
