# K26 standalone CPU adapters

These opt-in adapters run in the W13 Linux process. The default graph remains the 48 P3b projections. One immutable store identity selects the flags. Use a separate private directory for each combination. Both paths use the same build.

```sh
export P3B=/absolute/path/to/speed-p3b-export
make -C bench/cpu standalone
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python bench/cpu/standalone.py "$P3B" "$STORE" --init --k20c --k24
python bench/cpu/standalone.py "$P3B" "$STORE" --infer "$PROMPT" --k20c --k24
```

Use the authenticated six-payload P3b export and its hash list. The runner in the export is data only. Use the same flags for every invocation. Omit both for the strict bare path. Inference accepts 1–512 bytes. `--learn FILE` takes 1,025 bytes at `--offset`. Mutations need `--expected-parent SHA --request-id UUID:SEQ` from the previous result, increasing the sequence by one. On an uncertain acknowledgment repeat the same operation and ID.

```python
from bench.cpu.standalone import Standalone

with Standalone(export, folder, initialize=False, k20c=True, k24=True, threads=1) as m:
    logits = m.infer(b"\x00prefix")          # validates and installs only the overlay
    s = m.attach()
    parent = s.head
    request = dict(expected_parent=parent, request_id=(s.uuid, s.sequence + 1))
    losses, key = m.learn(raw_1025, **request)
    restored = m.rollback(parent, expected_parent=key, request_id=(s.uuid, s.sequence + 1))
    assert restored != parent                # same learned state, new receipt
```

An interrupted session saved at `stop=4` continues with `m.learn(None, ...)` under its next request. `s.pending_session()` gives the source digest, phase, cumulative fresh cursor and remaining tail. After a completed fresh session the next input starts at the previous final byte. With `replay=True` subsequent sessions use six fresh windows, then two distinct pre-session reservoir entries. Carry 257 bytes into the next slice. Rollback restores the cursor, RNGs and learning clocks. The publication sequence never rewinds. Pin retained targets with `s.pin(key)` and release with `s.pin(key, False)`.

## Integration boundary

* **K20c** uses the causal lagged read from `4d2fed6:training/experiments/k20b/model.py`, at width 768 before block 11. It learns all head row scales and offsets and 16 evenly spaced binary switches per row. The other columns regenerate from seed 7. A private RNG drives the head. The committed residual is evaluated on CPU and supplied to Engine B. Generation prefills instead of reusing stale read features. This is an extended graph. It cannot import a width-128 screen checkpoint.
* **K24** follows `bf153b2:training/experiments/k24/vote.py`. The v1 path computes the full NS-3 vote on the last three active matrices, then tracks two switches per row (9,216 total) in shadow state. The int8 fast and int16 signed slow proposals both use old evidence. A crossing flips the shadow switch and resets only fast evidence. Inspect `s.adapters.shadow` or the `k24_*` state fields. Deployed P3b bits remain frozen. K24 alone must preserve bare logits. Stacking tracks gradients from the K20c path with independent randomness. This does not establish retention from deployed switch flips.

The locked overlay permits only the 4,608 anchored P3b scales to learn. Full all-layer K24 needs 169,869,312 bytes just for slow evidence. Full K20c fast evidence at width 768 takes 589,824 bytes. Each exceeds the entire 262,144-byte object allowance. Unrestricted versions need a new contract, packing and qualification.

The checked `sw9-2` NPZ stores the 16,896-float overlay, moments and unsigned 64-bit clocks, source, original bytes, phase, replay pool, RNGs, adapter fields, parent and receipt. The schema and flags must match. On Linux a directory lock covers staging, durable object and HEAD replacement, refresh and GC. A temporary hard link identifies an unpublished object after a crash. Keep the store on a filesystem with flock, hard links, atomic replacement and directory fsync. `migrate` accepts verified bare `sw9-1` clocks through 2²⁴, requires the digest-matched source slice and leaves the original intact.

Older W13 callers can omit `initialize` for implicit directory creation
and unnumbered mutations. Use `initialize=True` for a new strict store
and `False` to reopen. A strict store always requires numbered mutations.
Both rollback paths publish a fresh HEAD with the next sequence number,
the previous HEAD as parent and the selected target in `restored_from`.
Use the new HEAD for the next expected parent, even after restoring P3b.

## Verification

```sh
make -C bench/cpu standalone check selftest check-engine check-device
python bench/cpu/check_k26_sources.py
python bench/cpu/check_k26_bare.py
python -m pytest -q tests/test_k26_adapters.py tests/test_update_store.py tests/test_ondevice.py tests/test_simd_update.py bench/cpu
```

The comparison scripts read the three pinned Git revisions locally. They compare the two research mechanisms directly, then build W13 in a temporary directory and compare both flags off. The K26 tests generate independent, full-geometry data in a temporary directory for CPU and CLI checks. Production pins are unchanged.

For the contract run, put the byte-identical `tests/test_blueprint-v2_contract.py` from `f3ac745` into a separate archive of this branch. Set `HMB_CORE_MODULE=training.experiments.k26` and run that file. The L3 selector exercises the common untreated Core interface. The flag matrix, exact retries, boundary clocks, native serving and numbered crash tests exercise enabled adapters separately.
