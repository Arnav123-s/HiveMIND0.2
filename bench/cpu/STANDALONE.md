# Standalone P3b CPU engine

Use a Linux x86-64 host with Python 3.12 or 3.13, GCC 14, GNU Make and OpenMP.
Build once at the repository root. The running model needs no network or GPU.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy orjson==3.13.0 pytest
make -C bench/cpu -j4 standalone
```

Copy these files from the [P3b export](https://drive.google.com/drive/folders/1F2IjY-2z-6477X4tIxVzMzrHl1GtxbHx)
into one private directory. Each name starts with `p3b_`.

* `packed_weights.bin`, `scales.json`, `fp32_tensors.npz`, `eval_slice.bin`
* `summary.json`, `hashes.txt`, `run.py` (verified as data, never executed)

Choose a private local store with file locking, atomic rename and directory fsync.
Snapshots contain replay bytes. Keep the export immutable and the store private.

```sh
export P3B=/path/to/speed-p3b-export STORE=/path/to/private/store
export OPENBLAS_NUM_THREADS=1
cli=bench/cpu/standalone.py
printf 'A short byte prompt' > prompt.txt
python "$cli" "$P3B" "$STORE" --infer prompt.txt
python "$cli" "$P3B" "$STORE" --learn README.md --offset 4096
python "$cli" "$P3B" "$STORE" --infer prompt.txt
python "$cli" "$P3B" "$STORE" --rollback P3b
python "$cli" "$P3B" "$STORE" --infer prompt.txt
```

Inference accepts 1–512 bytes and reports the next byte, FP32 logit digest and
active snapshot. Learning takes 1,025 bytes for eight updates. Use the printed
`head` digest for rollback to a retained version. The store keeps up to 128.
Each command reopens durable HEAD. For multiple calls in one process, use
`Standalone` as a context manager and call `infer`, `learn` and `rollback`.

Engine B selects scalar, AVX-512, AVX2 or NEON and tunes decode and prefill independently.
The trainer uses the prefill thread count and W10's own SIMD resolver.
`--threads N` fixes both counts. `--backend scalar --simd scalar` forces the
native fallbacks. PyTorch still dispatches its own CPU kernels.
`--ram-cap-bytes N` can lower the 9.5 GB default. The CLI sets a Linux address
space limit for the entire process. Engine B also applies W11's admission and
RSS checks. Embedders can call `limit_process` in a dedicated worker before
loading libraries. The hard limit lasts for that process.

## W13b layout and learning

The native KV, activation, dot-product, score, packed-input and subset-sum
buffers share a 512 MiB aligned mapping. Each slice starts on a page.
The loader releases unused alignment gaps and checks page-rounded reservations
against the blueprint's 512,116,535-byte concurrent payload ceiling. This
ceiling limits native reservations. The release gate independently measures
the entire worker's RSS including PyTorch against 600 MiB. The hard address
space cap remains separate.

Frozen weights stream through W15's shared workspace. The last block keeps
the W9b anchors, eight updates and persistent Adam moments. W18 tiles the
gradient mask. The voting control also tiles RMS, random draws and evidence.
The default schedule cannot cross the flip threshold, so it skips votes and
preserves the RNG. This build has no full-model trainer. See [S-W9](S-W9.md)
for checked uint64 clocks and legacy snapshot migration.

## Cloud verification

Use an idle AVX-512 VPOPCNTDQ CPU and a full Git checkout. Choose CPU IDs
that spread workers across caches. Run timings separately. A failed keep
line returns nonzero and writes its JSON. Run all stages before the verdict.

```sh
C=bench/cpu
R=$(mktemp -d)
export OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
git worktree add --detach "$R/sources" 758afd5
git worktree add --detach "$R/reference" a49daf49014a3f252e6ce09da876cb08a22a12be
# Use the same interpreter, libraries and export in both worktrees.
for arm in base final; do
    src=$PWD
    if [ "$arm" = base ]; then src=$R/reference; fi
    mkdir "$R/$arm"
    (cd "$src"
     git rev-parse HEAD > "$R/$arm/commit"
     make -C bench/cpu -j4 standalone
     echo "build $?" > "$R/$arm/status.txt"
     make -C bench/cpu check selftest check-engine check-device
     echo "native $?" >> "$R/$arm/status.txt"
     if [ "$arm" = final ]; then
         make -C bench/cpu subset-check
         echo "subset $?" >> "$R/$arm/status.txt"
     fi
     python -m pytest -q bench/cpu --junitxml="$R/$arm/bench.xml"
     python -m pytest -q tests --continue-on-collection-errors --junitxml="$R/$arm/pytest.xml"
     python scripts/lean_tests.py > "$R/$arm/lean.log" 2>&1
    )
done
python "$C/compare_suites.py" "$R"
python "$C/standalone_startup.py" "$P3B" "$R/startup.json" --cpus 0 2 4 1
taskset -c 0,1,2,4 python "$C/p3b_gate.py" "$P3B" "$R/p3b.json" --jobs 3 \
    --baseline results/speed/w11/d5fb8f1-scalar.json
export MKL_CBWR=AVX2 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
taskset -c 0,1,2,4 python "$C/standalone_loop.py" "$P3B" "$R/loop.json"
taskset -c 0,1,2,4 python "$C/bench_persistence.py" "$P3B" "$R/run" \
    --standalone --sessions 100 --threads 4 --source-tree "$R/sources"
cp "$R/run/"*.json "$R/"
python "$C/standalone_verdict.py" "$R"
```

The W13c sweep measures unrestricted dispatch and each available ISA with
automatic threads. For each core count and mode, both the automatic rate
and every selected setting must reach 95% of the fastest eligible fixed
median. The suite comparison uses the S-W13b tip.

On the verification Xeon, `MKL_CBWR=AVX2` gives the FP32 reference the
same reduction order as W10's packed AVX-512 kernel. This setting applies
only to MKL. Keep it consistent across learning sessions. W10 verifies
the layout at runtime and falls back to dense projections on mismatch.

The [W9b protocol](S-W9b.md) fixes stream selection, 256-block FP32 scoring
and timing. The cycle spans thread setup, stream and checkpoint checks,
optimizer restore, eight updates, durable save and live overlay refresh.
Interpreter and inference startup and offline scoring are separate.
Every restart checks full state and logits plus a 64-byte Engine B probe.
The separate loop compares every update against the original W9b path
and checks 512-byte Engine B inference before and after restart and rollback.

`Standalone` accepts an `engine_factory` for another forward implementation
and a `trainer_factory` for another persistent updater. The current bridge
swaps the last block and invalidates KV. A future full-48 trainer will need
its own overlay and snapshot schema.
