# Standalone P3b CPU engine

For Windows x86-64, Linux and Apple silicon, start with the
[laptop guide](../../LAPTOP.md). It covers the self-contained ZIP, setup,
interactive chat, persistent learning, benchmarking and offline qualification.
The original CLI below still accepts the same commands.

## Linux reference build

Use a Linux x86-64 host with Python 3.12 or 3.13, GCC 14, GNU Make and OpenMP.
Build once at the repository root. The running model needs no network or GPU.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy orjson==3.13.0 pytest
```

Copy these files from the [P3b export](https://drive.google.com/drive/folders/1F2IjY-2z-6477X4tIxVzMzrHl1GtxbHx)
into one private directory. Each name starts with `p3b_`.

* `packed_weights.bin`, `scales.json`, `fp32_tensors.npz`, `eval_slice.bin`
* `summary.json`, `hashes.txt`, `run.py` (verified as data, never executed)

Set `P3B` **before** building. The build verifies all seven files and embeds
the inference data in `binary_engine`. Treat the binary and generated objects as
private. The following check runs the binary from an empty directory with
no environment variables or file arguments.

```sh
export P3B=/absolute/path/to/speed-p3b-export
make -C bench/cpu -j4 standalone
engine="$PWD/bench/cpu/binary_engine"
(cd "$(mktemp -d)" && env -i "$engine" --plan --threads 1)
```

Without an export in `P3B` or `p3b/`, a clean build supports explicit model
files only. Python commands still use the private export for validation,
training and scoring. Never commit exported data or generated binaries.

Choose a private local store with file locking, atomic rename and directory fsync.
Snapshots contain replay bytes. Keep the export immutable and the store private.

```sh
export STORE=/path/to/private/store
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
Each rollback publishes a fresh HEAD. The sequence increases, `parent` names
the previous HEAD and `restored_from` identifies the selected snapshot. The
returned `state_key` identifies the restored state. This also applies to
unnumbered rollback to P3b. For strict numbered mutations and restart after
an interrupted session see the [K26 guide](../../docs/k26-l1v2-adapters.md).
Each command reopens durable HEAD. For multiple calls in one process, use
`Standalone` as a context manager and call `infer`, `learn` and `rollback`.

Engine B selects scalar, AVX-512, AVX2 or NEON and tunes decode and prefill independently.
Training selects its own team of 1, 2 or 4 workers and uses W10's SIMD resolver.
`--threads N` fixes all three counts. `--training-threads N` separately fixes
the training count. `--backend scalar --simd scalar` forces the
native fallbacks. PyTorch still dispatches its own CPU kernels.
`--ram-cap-bytes N` can lower the resident limit of 2 GB (2.5 GB in deep mode).
Native admission always has a 2 GB ceiling. Linux also sets a separate 9.5 GB
address space limit by default. Embedders can call `limit_process` in a dedicated worker before
loading libraries. The hard limit lasts for that process.

## Default layout and learning

The native KV, activation, dot-product, score, packed-input and subset-sum
buffers share a 512 MiB aligned mapping. Each slice starts on a page.
On POSIX the loader releases unused alignment gaps and checks page-rounded reservations
against the blueprint's 512,116,535-byte concurrent payload ceiling.
Windows reserves the alignment gaps and commits only the same live slices. This
ceiling limits native reservations. The release gate independently measures
the entire worker's RSS including PyTorch against 600 MiB. The hard address
space cap remains separate.

Frozen weights stream through W15's shared workspace. The last block keeps
the W9b anchors, eight updates and persistent Adam moments. W18 tiles the
gradient mask. The voting control also tiles RMS, random draws and evidence.
The default schedule cannot cross the flip threshold, so it skips votes and
preserves the RNG. See [S-W9](S-W9.md) for checked uint64 clocks and legacy
snapshot migration.

## Guarded full-48 learning

Only `--deep-adapt` selects the S-W12b trainer in the CLI. Supply it on
every command that should use this history. The Python equivalent is
`Standalone(export, folder, deep_adapt=True)`.

```sh
python "$cli" "$P3B" "$STORE" --deep-adapt --learn README.md --offset 4096
python "$cli" "$P3B" "$STORE" --deep-adapt --infer prompt.txt
python "$cli" "$P3B" "$STORE" --deep-adapt --rollback P3b
```

The two histories share the immutable export. Deep sessions use
`STORE/.deep-adapt` with a separate lock and HEAD. They start at P3b even if
the last-block learner already has updates. Each session uses seed 1200 plus
its one-based index. Eight updates reach all 48 binary projections. At the
boundary each projection's relative scale RMS is bounded by 1/256 and its
Hamming distance from P3b by floor(bit count / 65,536). Rows retain the
original P3b mean. A new window inherits the exact bits and levels. Adam,
votes, governor and RNG restart as in S-W12b.

Publication verifies a full training snapshot in a fresh model. Engine B
rebuilds all packed layouts and clears KV before returning. Keep space for
the latest full checkpoint, a pending save and up to 128 compact model
boundaries (roughly 11 MiB each). A retained deep digest selects its own
window on rollback. Omit the flag to return to the default history.

## Local laptop check

```sh
python bench/cpu/sr3-laptop.py "$P3B" --check --out /path/to/new-check-directory
```

The S-R3 check uses ten local CLI processes and a temporary store. It
verifies both cold starts, eight updates per mode, independent saved heads,
reopen, rollback and exact recovery. It needs no sensors. The original
laptop acceptance workflow without `--check` also requires local Git
objects for 758afd5 and 1c40544, readable CPU temperature and throttle or
critical-limit data, and at least five minutes for sustained load. It uses
the integrated checkout by default and accepts an optional local candidate
commit after the export path. Both modes disable network Git transports.

## Cloud verification

Install the repository's `requirements.txt` in the same CPU environment
for the full project suites. Use an idle AVX-512 VPOPCNTDQ CPU and a full Git checkout. Choose CPU IDs
that spread workers across caches. Run timings separately. A failed keep
line returns nonzero and writes its JSON. Run all stages before the verdict.

```sh
C=bench/cpu
R=$(mktemp -d)
export OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
git worktree add --detach "$R/sources" 758afd5
git worktree add --detach "$R/reference" 1bca26003236f63ccf8411d524a5e33e3173386c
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
     make -C bench/cpu subset-check
     echo "subset $?" >> "$R/$arm/status.txt"
     python -m pytest -q bench/cpu --junitxml="$R/$arm/bench.xml"
     python -m pytest -q tests --continue-on-collection-errors --junitxml="$R/$arm/pytest.xml"
     python scripts/lean_tests.py > "$R/$arm/lean.log" 2>&1
    )
done
python "$C/compare_suites.py" "$R"
python "$C/standalone_startup.py" "$P3B" "$R/startup.json" --cpus 0 2 4 1 --repeats 12
python "$C/paired_stability.py" "$P3B" "$R/startup.json" "$R/paired.json"
taskset -c 0,1,2,4 python "$C/p3b_gate.py" "$P3B" "$R/p3b.json" --jobs 3 \
    --baseline results/speed/w11/d5fb8f1-scalar.json
export MKL_CBWR=AVX2 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
taskset -c 0,1,2,4 python "$C/standalone_loop.py" "$P3B" "$R/loop.json"
taskset -c 0,1,2,4 python "$C/bench_persistence.py" "$P3B" "$R/run" \
    --standalone --sessions 100 --threads 4 --source-tree "$R/sources"
cp "$R/run/"*.json "$R/"
python "$C/standalone_verdict.py" "$R" --default
```

The `--default` report covers the fourteen laptop gates. Running without it
also checks the blueprint's paired replay, full cold CLI and cycle evidence.
Absent required evidence prevents a positive blueprint verdict.

The W13c sweep measures unrestricted dispatch and each available ISA with
automatic threads. For each core count and mode, both the automatic rate
and every selected setting must reach 95% of the fastest eligible fixed
median. The suite comparison uses S-W13e at 1bca260. A cold tune
may take at most 2 s, and the three separate load-plus-tune trials must
finish in under 2 s.

Each trial records changes in aggregate Linux /proc/stat ticks. Steal is
100 times the steal delta divided by the total delta of the first eight
fields (user through steal). Guest ticks are already counted. A sample at
or above 5% is host-noisy. Missing, reset or sub-tick samples cannot count
as quiet. Learning eligibility uses only the cycle interval. Sweep scoring
requires a quiet process, a quiet workload interval and, for tuned probes,
a quiet load. Every eligible setting needs a quiet sample. Incomplete
timing evidence yields a null gate and cannot qualify the build. All
non-timing checks include every session, even during noise. Four-core
fixed alternatives run adjacently in alternating order. A second diagnostic
pairs auto with the measured fixed winners. Paired results stay separate
from the two release timing lines.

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
and a `trainer_factory` for another persistent updater. The default bridge
swaps the last block and invalidates KV. Deep mode always uses the guarded
full trainer.

## Verify deep mode against S-W12b

Use a clean detached reference and the authenticated S-W12b stream set.
The CPython source checkout is only for reproducing the qualification
fixtures. The local laptop check above needs neither of these checkouts.

```sh
git worktree add --detach "$R/guard" 1c40544b8681adc867870562e3099a62fc75b064
make -C "$R/guard/bench/cpu" check-engine
git clone --depth 1 --branch v3.13.5 --single-branch --no-checkout \
    https://github.com/python/cpython.git "$R/cpython"
python "$R/guard/bench/cpu/full48_streams.py" "$R/cpython" \
    "$P3B/p3b_eval_slice.bin" "$R/windows"
taskset -c 0,1,2,4 python "$C/verify_deep_adapt.py" "$P3B" "$R/guard" \
    "$R/deep.json" --streams "$R/windows"
```

The verifier compares three successive windows against independent S-W12b
runs. It checks each projection, compares local scores over 1,024 targets
and compares live packed inference against FP32 on the first 511 P3b
targets. Full model digests and training-state digests are also recorded.
Only the reference's integral Adam clock representation is converted to
uint64 for the latter comparison. The original digest remains in the
receipt. Deep cycles include engine creation, verified checkpoint save,
full restore and overlay refresh. Independent cold reopen, rollback and
offline scoring are separate. The 14.3 s deep limit applies to all cycles.
