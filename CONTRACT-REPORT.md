# L1-v2 Standalone Integration Contract · CPU compliance report

**KILL for W13 at `1e560f9`.** The clean run completed **174 cases in 78.916 s** including native compilation. **123 passed, 51 failed, 0 skipped, 0 errors**. All **93 negative controls** passed. There were no expected failures or waivers. Each of the eight L1-A corrections still has at least one failing check on this base.

The most consequential failure is a lost acknowledgment. Reopening and repeating a committed request trained steps 9–16. A failed live swap also changed durable `HEAD` on both save and rollback. All 100 process deaths recovered an intact generation, so byte-level atomicity alone cannot establish safe retries.

| Run detail | Value |
|---|---|
| Base | [`1e560f97c594e63ebd93582db350ea897ac914d1`](https://github.com/Arnav123-s/HiveMIND0.2/commit/1e560f97c594e63ebd93582db350ea897ac914d1) |
| Branch and scope | `lab/l3-contract-suite` · tests and documentation only |
| Source | Drive `hivemind-team/lab-l1-standalone-blueprint/blueprint-v2.md`, headed “Locked v1 contract”, 23,880 bytes |
| Source SHA-256 | `75063ee52806b5b80b4c73fc41381d84b80756a343af0b62ba57ec56f26dc175` |
| [Test file](tests/test_blueprint-v2_contract.py) SHA-256 | `31dc07c96e171c0dd527dcbe1c0c9e67b14a8b78afce6463c72931b860df5ce4` |
| Run | 2026-12-12 UTC · selected Linux x86-64 workspace · Xeon Platinum 8573C · CPU only · 0 GPUs · no external runners |
| Software | Python 3.12.14, PyTorch 2.15.0+cpu, NumPy 2.3.5, pytest 9.2.0, GCC 14.2.0, GNU Make, OpenMP |
| Timing and exit | 77.65 s reported by pytest, 78.916 s process wall clock under a 120 s timeout, exit 1 |
| Kernel peak | 1,180,487,680 B, Linux `ru_maxrss × 1024` for the timed run, below both 2 GB and 10 GB decimal |

## Reproduce

Use a checkout of this branch with the dependencies above. No private export, network, GPU, other checkout, prebuilt library or persistent store is needed. The first invocation builds the W13 standalone targets. To reproduce the measured CPU setup from the repository root, run

```sh
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MKL_CBWR=AVX2 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 timeout 120s python -m pytest -q -s tests/test_blueprint-v2_contract.py --tb=short --durations=10 --junitxml=contract.xml
```

The measured run used the same options with a Python subprocess timeout and a monotonic wall clock. It used a clean Git archive of the required W13 sources, fixtures and pinned W11 results, plus the byte-identical suite. The MKL setting is specific to this Xeon reference. A red run is expected until the implementation satisfies the contract.

### Check a candidate in one command

Replace `training.experiments.train` with an importable module or adapter. This focused command checks Core suitability without letting unrelated W13 release failures mask the result.

```sh
HMB_CORE_MODULE=training.experiments.train MKL_CBWR=AVX2 python -m pytest -q tests/test_blueprint-v2_contract.py -k 'core_drop_in or (D04Parity and not evaluator)'
```

The selector defaults to W13 `train`. The module must expose the W13 `Tiny(init_projections=False)` graph, checkpoint and projection layout, `next_piece`, `SequentialBatches`, `VOCAB`, `CTX`, `LOCKED["alpha_clamp"]`, `rotary_tables`, `chunked_margin_gated_loss` and `margin_loss_from_hidden`. The model must accept the existing projection hooks. The suite holds the W9b dense reference and W13 optimizer fixed. It checks one ordinary update per window, and does not run a research module's independent optimizer, extra ticks or prediction path. A winner with a different API needs an adapter to this boundary. Omit `-k` for the full contract.

The focused command selected **27 cases, all passed** with the package-qualified W13 Core. A separate importable mutant added 0.002 to the dense loss. Its interface passed and the fallback comparison failed at an observed difference of 0.00199986 versus the 0.00001 limit. Running `python -m pytest -q tests/test_blueprint-v2_contract.py -k negative` separately gave **93 passed, 81 deselected**, exit 0.

## Counts by clause

Each parametrized case appears once in each table. The last column is a subset of passes. A negative pass means a deliberately injected violation was detected. Other passes include checks on live code, independent arithmetic, synthetic evidence and archived scores. They do not certify a release. A failed case is a violated assertion against the base. Several assertions can reflect one underlying defect.

| Contract section | Pass | Fail | Negative passes |
|---|---:|---:|---:|
| §1 · Adam clock and serialization | 3 | 5 | 2 |
| §2 · Product, build and export | 3 | 1 | 2 |
| §3 · Resident memory and admission | 20 | 8 | 12 |
| §4 · Core ↔ Speed boundary | 14 | 6 | 12 |
| §5 · Numerical and training parity | 26 | 1 | 16 |
| §6 · Device plan | 5 | 4 | 4 |
| §7 · Durable learning | 20 | 20 | 19 |
| §8 · Replay qualification | 8 | 1 | 7 |
| §9 · Release gates and recovery | 24 | 5 | 19 |
| **Total** | **123** | **51** | **93** |

## Counts by L1-A defect

| Correction | Pass | Fail | Negative passes |
|---|---:|---:|---:|
| D01 · Concurrent memory accounting | 11 | 1 | 8 |
| D02 · Admission and RSS | 9 | 7 | 4 |
| D03 · ABI, model and sequence ownership | 17 | 7 | 14 |
| D04 · Numerics, schedule and evaluator | 26 | 1 | 16 |
| D05 · Device selection and tuning | 5 | 4 | 4 |
| D06 · Clocks, requests, publication and recovery | 27 | 27 | 21 |
| D07 · Replay offsets and fair comparisons | 8 | 1 | 7 |
| D08 · Binding release gates | 20 | 3 | 19 |
| **Total** | **123** | **51** | **93** |

The class prefix `TestD01` through `TestD08` identifies the defect. The per-case CSV assigns each result to its primary section. Product geometry, export verification and empty-directory startup count under §2. The clock cases count under §1. The process deaths, replay continuation, 101 reloads, 129-generation history, pins and interrupted cleanup count under §9.

## What the tests found

### D01 and D02 · Resident memory and admission

* The four-worker ledger reconstructed **96,140,188 B** for inference and **415,976,347 B** for concurrent learning, totaling **512,116,535 B**. This is 512.117 decimal MB of payload before page rounding and runtime overhead. The tests perturb readback, logits, gradients, duplicate imports, runtime JSON and the backward arena. The measured Python harness watermark is a process high-water mark. Concurrent processes are measured separately. The native port still needs its own measurements.
* [Standalone](bench/cpu/standalone.py) calls the trainer factory on inference. Both defaults are 9,500,000,000 B. The Python worker accepts 2,000,000,001 B and sets `RLIMIT_AS` from the requested cap. The tests intercepted the setter without changing the host's limits.
* A C++ probe exercised [RamBudget](bench/cpu/device_plan.cpp) with temporary procfs and cgroup inputs. The contract requires `RSS + D < C` and `4D ≤ 3 × min(host available, job remaining)`. Exact 75% availability and the incremental-only case passed. W13 admitted equality at the RSS ceiling, ignored `memory.high` and failed to include outstanding untouched reservations in a later check. A small observed peak does not guarantee admission safety.

### D03 · Native boundary and ownership

* The real scalar packers matched independently constructed MSB-to-LSB tiles, zero padding, 16 planes, a constant activation row, FP32 metadata and every AND count. The trainer's five backend IDs matched. The native CLI in an empty directory required packed weights, scales and shared tensors.
* [The native bridge](bench/cpu/engine_abi.cpp) lacks the three versioned symbols. [The Python binding](bench/cpu/engine_b.py) lacks a 40-byte request and exposes a 32-byte plan where 48 bytes are required. The generator is absent and callers can step KV directly. Under a suspended update, inference reached the engine before save. These binding tests use W13's ctypes naming convention.

### D04 · Numerical and training parity

The suite created an explicitly synthetic six-payload export with all 48 projection shapes and 84,934,656 switches. It substituted fixture digests only for these loaders and kept hash validation active. Scalar Engine B with dense FP32 learning and auto Engine B with the AVX-512 updater ran in separate stores. The optimized frozen prefix was active. The 64-byte probe crosses a 32-row tile boundary. The suite also checked 512-byte inference, invalid lengths, embedded zeros, KV reset, caches, repeated calls, reload, rollback and close.

| 64-byte probe | Maximum absolute logit difference | Absolute bpb gap |
|---|---:|---:|
| Scalar vs auto serving, base and committed | 0 | 0 |
| Dense vs candidate trainer, base and committed | 0 | 0 |
| Serving vs trainer, base | 0.000239797 | 0.000001794 |
| Serving vs trainer, committed | 0.000248715 | 0.000002186 |

All comparisons met the 0.001 within-path, 0.05 cross-path and 0.0005 bpb limits. Eight losses, α, β and moments met absolute tolerance 0.00001 at every update. Counters and RNG bytes matched exactly. The two warmup steps changed moments without moving α. The detached margin gradient and shifted windows passed. **Evaluation failed** because [save](training/experiments/update_store.py#L226) passed the FP32 model to the callback. The contract requires staged Engine B.

Reaggregating the [archived W11 results](results/speed/w11/p3b.json) gave **2.170335152392402 bpb** over 32 × 8 × 511 = 130,816 targets on scalar, AVX-512 and auto. The difference from 2.170342976457641 was 0.0000078241. This is a check of filed evidence. No fresh trained-P3b score is claimed.

### D05 · Device planning

A simulated two-CPU mask exposed one affirmative ISA probe authorizing the whole mask. The four-worker planner tried eight configurations per workload. A 1,560 ms probe exceeded the shared 1,550 ms budget and retained AVX-512. The trainer inherited three prefill threads even with one training thread requested. The same-key cache hit and changed-workload miss passed. Timing controls rejected cold, short, incomplete and noisy samples. These are Linux planner probes with simulated capabilities.

### D06 · Durability and exact clocks

* **100 deaths, zero torn states.** Ten repetitions per cut in [the W13 crash matrix](tests/test_update_store.py) recovered old state at cuts 1–7 and new state at 8–10. Four additional half-write cases covered object and HEAD, each with an exception or silent truncation. Reopen preserved the old state. Short, late-holdout, invalid-stop, corrupt, nonfinite, frozen-field and invalid-moment inputs were rejected.
* **Publication and duplicates.** [Save and rollback](training/experiments/update_store.py#L207) published HEAD before the injected engine rejected the swap. Stale writers trained all eight steps before save refused. The request ID and expected-parent contract is missing across the APIs and CLI. Learning returns only losses. Rollback reuses an old generation. A lost acknowledgment caused eight duplicate updates.
* **Validation and retention.** The store accepted an overlay at RMS s/4 where s/8 is the limit, and materialized a compressed 262,145-byte array before rejecting its shape. A missing HEAD at BASE was silently recreated, while a missing learned HEAD was rejected. There is no immutable MANIFEST, pending-session query or durable pin. A changed replay mode and edits at either end of the 257-byte overlap were accepted. A GC interruption left an expired object after reopen.
* **Recovery that worked.** The real store with a two-layer, width-32 CPU fixture passed step-four replay continuation when given the original bytes. All 101 reopens and rollbacks at 50, an earlier probe optimum, 12, 1 and BASE matched the stored state, installed weights, logits and NLL on 64- and 512-byte probes. After 129 publications 128 objects remained. The maximum of logical and allocated store bytes sampled before renames, including temporaries, was **4,235,264 B** on this fixture.
* **Clock failure.** The tests seeded [the real AdamW clocks](training/experiments/ondevice.py#L45) near the boundary. They resumed correctly below the cliff and stalled at 16,777,216 when the global step reached 16,777,217. Save at 16,777,224 failed. The decoder accepted a rehashed legacy object with global step 16,777,217 and clocks one behind. The archive uses FP32 clocks and signed int64 counters. A session crossing the uint64 cursor maximum was allowed to advance.

### D07 and D08 · Replay and release

* The replay driver lacks `--replay`. The scheduling test exercised the real store with a recording callback in place of backpropagation. It checked every input, target, Algorithm R replacement and seed-8 draw in both 100-session arms. Replay reads started at 0, 1,024 and 1,792. Fresh/replay totals were 102,400/77,056 targets, with equal 74,752-target budgets at 73/97 sessions. The +256 first offset, bad counters, short slices and mismatched or leaked probes were all detected.
* The [W13 verdict function](bench/cpu/standalone_verdict.py) returned KEEP on synthetic evidence missing paired replay and full CLI trials. It also accepted 50,000,001 allocated bytes and an interior NaN cycle. It did reject an individual 1.5 s cycle and transient +0.0151 bpb drift. Independent controls enforced paired file bootstrap bounds with 10,000 seed-7 resamples, absolute and relative throughput, SIMD speedup, selected backend, five cold trials and strict CLI times.

## Evidence boundaries

The requested regression suite ran in full. It does not qualify an actual native release. No macOS, Windows, laptop, remote machine, GPU, production corpus sweep, full trained-P3b rescore or cross-platform performance qualification was attempted. A product release still needs the complete §9 per-target evidence and passing recovery guarantees. No production code was modified.

Separately, the repository's standalone build, kernel checks, self-test, engine checks and device checks succeeded, including 15 device tests. The existing standalone, persistence and update-store Python files recorded **30 passed and 1 skipped** because the optional private P3b export was unavailable. Those outcomes are outside the 174 cases above. The Drive evidence folder contains the test file, this report, `counts.json`, `cases.csv` and the CPU logs and JUnit results in `cpu-evidence.zip`.
