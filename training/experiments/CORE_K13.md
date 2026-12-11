# Core K13 — switch-lock retention scale (CPU only)

## Preset build summary (registered before implementation)

Decide at **512 B updates**, one row per paired seed. One-sided 95% limits
are mean ± `1.894579 * sample_sd / sqrt(8)`. For constant seed rows both
limits are the observed value. Differences of proportions are absolute
percentage points (internally fractions).

| Claim | Paired statistic | Line (minimum lower limit) |
| --- | --- | --- |
| Switch recovery scales | A natural losses recovered by restoring only switches | 50% |
| Switch recovery scales | Genuine recovery minus matched sham on the same losses | +20 pp |
| On-device lock works | L retention minus max(N, H) | +3 pp |
| On-device lock works | L retention minus R retention | −1 pp |
| On-device lock works | Ordinary B bpb minus lock B bpb | −0.02 |

- **PASS** a claim when every lower limit meets its line. The lock must
  additionally have a measured per-seed L peak ≤ paired N peak + 50,000,000
  bytes, L peak < 1,000,000,000 bytes, and sum of charged L B wall times
  ≤ 1.20 times the sum of charged N B wall times.
- **KILL** when any upper limit is strictly below its line on valid data.
  A verified violation of either lock resource test independently kills
  the lock claim; 10,000,000,000 bytes is solely the outer job ceiling.
- **INCONCLUSIVE** in every remaining case. Both claims require ≥256 acquired
  A occurrences and ≥64 natural losses on **each** seed. The lock also
  requires ordinary B gain ≥0.05 bpb on each seed. A missing seed, broken
  control or exhausted budget invalidates the affected comparison. No
  replacement seed or size fallback.
- Overall **PASS** requires both passes; **KILL** requires either kill;
  otherwise **INCONCLUSIVE**. Report each claim.
- Self-falsifier: if recovery passes but the upper limit of L − max(N,H)
  is below +3 pp, switches carry recoverable information, but this rule
  fails to protect enough of it. A clear B penalty >0.02 bpb also defeats
  the practical claim.
- Pre-flight: require all tests to pass with no skips and all scored log
  probabilities finite. Benchmark ten registered-shape training updates
  and one full probe on the actual CPU; do not start full training if
  projected >3 CPU-hours. Hard caps: 4 CPU-hours, 4 wall-hours; no swap,
  single-threaded CPU, no accelerator use.
- Adversarial audit **PASS** line: 0 unresolved MAJORS. Audit **KILL** line:
  ≥1 unresolved MAJOR (any flaw that can silently confound a primary
  control, make the on-device/compute assumption vacuous or infeasible,
  leak oracle information, or break margin math). Close the resource
  harness/boundary checks too.

Base: `6ac3084f049e617dff1137cafa87e3cebab28da2`.
Trainer reference: `736ec1bec118f8e7a6153eb19014108840ae6e84`.
Notebook reference: `8068cf3bb2279e68841e68eae5b1ef3e91c77b12`.
The K1 trainer, model and manifest are preserved byte-for-byte; the K11
corpus manifest is unchanged.

## Implementation and controls

- `k13/data.py` is the one verified byte loader, occurrence sampler and
  Algorithm R bank. It verifies the archive Git blob/SHA-256, **every** text
  member, A/B/D source and stream hashes and A+B seam before exposing bytes.
  D and Emma's unused suffix never enter any batch. A and B each have 407,997
  legal starts, including 407996 but not 407997. There is no deduplication
  or filtering for conflicting labels. The A training prefix is released
  from every B arm; only held-out A data for uncharged research probes and,
  for R, the frozen nine-byte-slot reservoir remain.
- `k13/engine.py` calls the unchanged K1 Tiny and synchronous BiVote
  directly on CPU. All eight positions train with mean CE; evaluation uses
  the last position, finite log-softmax and lowest-byte argmax ties. Full
  forks preserve trainer-owned gradients, optimizer, counters, scales,
  governor and Torch/Python/NumPy and independent A/B RNG state.
- L uses signed int16 evidence support, a dedicated `Random(seed+55000)`
  across matrices and bit groups, and uniform sampling of a tied threshold
  from ascending eligibles (no index-order preference). The logged
  `tied_fraction` counts locked members at a duplicated threshold; the
  additional `randomized_tied_fraction` counts those in a cutoff tie that
  actually required a draw. L and H store exactly 73,728 packed payload
  bytes and matched group counts; actual Python object bytes and unpack/
  decision tensor bytes are reported separately. The pinned commit hook
  receives `accepted=~mask`, `rejected=False` so vetoes keep clamped
  evidence and never contribute a flip/reset/governor count. H samples
  independently (chance overlap is allowed). R trains one 68-window
  minibatch, 4 A windows plus the same 64 B windows, not a second optimizer
  update. Its 36,864 raw bank bytes come from the 25,600 actual A draws,
  and draws are independent with replacement.
- The shared A prefix is executed once per seed, then the four complete
  arms rotate cyclically. Frozen acquired IDs and their source offsets,
  exact packed panel correctness, all batch/mask hashes, top-1, bpb,
  resource measurements and paired numerators/denominators are durable.
  N's disposable true/sham diagnostic is a **separate research child**,
  not in N's arm memory accounting: restore N(h), change only switches,
  reinstall with N(h)'s current scales/offsets, check auxiliary/RNG hashes,
  matching directional Hamming counts and final densities, score on the
  exact natural-loss IDs. An empty loss set is NA. Research does not affect
  training or the clock.
- The Linux supervisor in `k13/resources.py` uses the process-tree meter
  in `k13/proc_tree.py`. Each worker starts in a fresh session and the
  supervisor adopts orphaned descendants. It samples resident bytes from
  procfs page-table accounting every 20 ms and includes the supervisor in
  the job peak. Each arm has its own worker-tree peak. The meter retains the
  kernel high-water values for live processes and from `wait4` after exit.
  RSS counts shared mappings per process. The sampled aggregate peak has
  finite time resolution, and a kernel high-water value covers a single
  process. The 10,000,000,000-byte job ceiling triggers tree termination,
  with inherited address-space limits as a kernel backstop. The supervisor
  verifies zero swap and stops if live process-tree measurement fails.
  Each arm remains single-threaded and memory is measured before Torch
  imports through worker exit. The supervisor accounts for live and
  completed descendant CPU time and tracks the same wall-hour budget.
  Shared A preparation is charged to R, with both measured peaks reported.
- `k13/worker.py` times the charged B path starting **before** boundary
  preparation, including sampling, replay staging, lock unpacking and
  all optimizer work. Shared checkpoint reads, research probes and logging
  are excluded uniformly. It measures 10 real registered-width training
  updates (2 A and 2 in each of N/L/H/R), one complete ordinary N A/B probe
  plus the corresponding two worst-case full A hybrid reads. Timing
  extrapolates explicit work counts (19,584 training updates, 152 full
  two-panel probes conservatively including A's single-panel early
  probes, 32 hybrid pairs, checkpoints, bank, mask, source verification,
  worker startup and logging) from worst observed samples, includes the
  elapsed pre-flight and a 10% reserve for other I/O. The gate is strict
  above 3 CPU-hours (or a projected hard wall overrun); full training
  is disabled if the live memory test or any unit check fails.
- `k13/verdict.py` is the single reducer for tests and real receipts.
  Independent validated resource breaches survive an otherwise missing
  statistical comparison; no other truncated or invalid comparison can
  pass or kill on a margin. The two claims and overall verdict are distinct.

## Pre-flight and timing

From the branch root, run the CPU-only Python environment against the pinned
Gutenberg archive. The `preflight` command runs all seventeen tests, then the
timing benchmark through the same supervisor used by the notebook.

```sh
python -m training.experiments.k13 preflight \
  --archive /path/to/gutenberg.zip --out runs/k13-preflight
```

The live test holds 96 MiB of touched allocations across three related
processes and verifies their simultaneous RSS and the job peak. The
read-only cgroup mount is recorded with the fixture. Test 17 releases twelve
children after enumeration and checks both open-file ESRCH and missing
PID paths. It verifies that the root and a live sibling remain measured.
The meter still stops on unreadable live process data or loss of procfs.
The `benchmark` command runs the timing check by itself.

## Full run

Open the CPU notebook and enable `RUN_EXPERIMENT` when ready. It checks out
the tested implementation, verifies the archive, and calls
`python -m training.experiments.k13 run --execute-full`. The supervisor runs
the live suite and the timing gate before writing the launch receipt.
Unmeasurable process trees yield `ABORT_RESOURCE_HARNESS`. The supervisor
supports a read-only cgroup mount. [Colab CPU notebook](core_k13_colab.ipynb)

## Child exit patch gate

**PASS** requires all seventeen pre-flight tests to pass live with zero errors
or skips, including both live probes, and a timing benchmark with zero
resource harness aborts and a projection of at most three CPU-hours.
The registered scientific and resource thresholds apply as written.

**KILL** applies when the process-tree meter cannot be verified, a pre-flight
test fails or skips, or the projection exceeds three CPU-hours. Publication
requires a PASS.

## Original build receipt at the cgroup implementation

Implementation tested at `25dc094475ec19ca5f244e6b8a8583e0a5a6c205`. Manifest, source, all three K1 files
and the archive/A+B hashes verified. CPU: Intel Xeon Platinum 8573C, PyTorch
2.15.0+cpu, deterministic, one intra-op/interop thread; 0 GPU runs, 0 Colab
units consumed in this non-Colab build.

| Check | Actual result |
| --- | --- |
| Mandatory unittest discovery | **15/16 passed**, 1 live resource-harness error, 0 skips, exit 1 |
| Live child-cgroup memory check | **BLOCKED**: /sys/fs/cgroup mounted read-only (EROFS); no delegated child creation |
| Ten registered-width timing updates / complete probe | **PASS_TIMING_GATE**, exit 0; all scored log probabilities finite |
| Projected full CPU time (incl. incurred validation and 10% reserve) | **0.6281943738484453 h** (2261.499745854403 s) < 3 h |
| Projected full wall time | **0.6234061216721551 h** (2244.2620380197586 s) < 4 h |
| Benchmark baseline / peak (self RSS, diagnostic only) | 287,719,424 / 367,611,904 bytes, **not scientific arm-cgroup peaks** |
| L tied fraction in A2 timing fixture | 0.020578699621525563 (2.05787%); not an A400 result |
| Full A400 / B512 training | **NOT RUN**; mandatory pre-flight did not qualify |
| Scientific verdicts | Recovery INCONCLUSIVE; lock INCONCLUSIVE; overall INCONCLUSIVE |

The final output follows a second measured validation invocation after a
Watch-only diagnostic clarification. Both measured iterations are preserved;
combined measured process CPU was 29.208589 seconds (0.008113497 h) and no
full experiment was started. The original supervisor failed its live cgroup test on this host and on
Colab. Its standalone timing projection used diagnostic self RSS. The
portable meter patch has its own validation receipts.

Unabridged receipts, including actual exit codes:

- [K13_PREFLIGHT_BUILD.log](K13_PREFLIGHT_BUILD.log) — every test and full live error traceback.
- [K13_TIMING_BUILD.log](K13_TIMING_BUILD.log) — full timing stdout/stderr, manifests, Watch rows and projection.
- [K13_TIMING_BUILD.json](K13_TIMING_BUILD.json) — machine-readable exact components, source pins, CPU/Torch identity, actual tensor dtypes/storage and ten updates.
- [K13_WATCH_BUILD.jsonl](K13_WATCH_BUILD.jsonl) — all 17 timing Watch rows, including all required fields.
- [K13_BUILD_RECEIPT.json](K13_BUILD_RECEIPT.json) — build status, launch gate, measured CPU/wall, verdicts and log digests.
- [K13_PREVIOUS_BUILD_ITERATION.log](K13_PREVIOUS_BUILD_ITERATION.log) — unabridged development checks and earlier measured ten-step timing invocation.

## Portable meter validation receipt

The read-only cgroup host passed **16 of 16** live pre-flight tests with
zero errors and zero skips. The allocation fixture measured a concurrent
three-process peak of **129,200,128 bytes** and a **145,297,408-byte**
job peak with its supervisor. In a separate live watchdog fixture, a
79,089,664-byte test ceiling triggered a memory stop and the supervisor
reaped the worker and its detached child. The registered job ceiling is
10,000,000,000 bytes.

The CPU-only timing benchmark at `8bad90a4bf5d6e06853f26a242d711c797e88c61`
passed with a projection of **0.6525266284304991 CPU-hours** and
**0.6485429292370056 wall-hours**. It measured a 366,080,000-byte benchmark
worker-tree peak. The combined validation job peaked at 444,833,792 bytes
and used 14.316200256 CPU-seconds. Full training remains disabled in the
notebook. Scientific verdicts are INCONCLUSIVE.

- [Full pre-flight output](K13_PORTABLE_PREFLIGHT.log)
- [Full timing benchmark output](K13_PORTABLE_TIMING.log)
- [Watch ledger](K13_PORTABLE_WATCH.jsonl)
- [Validation receipt and artifact hashes](K13_PORTABLE_RECEIPT.json)

## Child exit validation at `7ba02f8`

All **17/17** tests passed with zero errors or skips on Linux CPU with
read-only cgroups. Twelve children exited during sampling. Six open
descriptors returned ESRCH and six missing paths returned ENOENT.
The root and live sibling remained in each sample. The three-process
allocation probe peaked at 129,196,032 bytes.

The ten-update benchmark projected **0.6400416447101676 CPU-hours** and
0.6316451170752511 wall-hours with zero resource harness aborts. The
supervised validation peaked at 443,691,008 bytes with zero swap.
Full training stayed off. Scientific verdicts remain INCONCLUSIVE.

- [Live pre-flight output](K13_EXIT_PREFLIGHT.log)
- [CPU benchmark output](K13_EXIT_TIMING.log)
- [Benchmark and supervisor Watch rows](K13_EXIT_WATCH.jsonl)
- [Validation receipt and artifact hashes](K13_EXIT_RECEIPT.json)
