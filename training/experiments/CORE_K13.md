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
- `k13/resources.py` requires a real delegated Linux cgroup v2 subtree.
  The outer job has memory.max at most 10 decimal GB (rounded down to a
  kernel page), memory.swap.max=0 and a one-CPU quota. Each worker, including
  the tests, benchmark, shared A, individual arms and diagnostics, enters
  a new child **before** Python/Torch imports. The external lightweight
  watchdog reads actual kernel `memory.peak` and local OOM events, checks
  aggregate job CPU plus watchdog CPU and real wall time, stops the child
  tree before either hard time cap and reserves time for the receipt.
  Relative/absolute L peak gates operate on verified paired arm
  measurements, not the job cap or self RSS. The R preparation during
  shared A is charged to R; both measured A and R peaks are reported along
  with the maximum including R's shared-A preparation.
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

## Pre-flight and timing only

Use the CPU-only PyTorch wheel (never a CUDA build). From this branch's
root, point to the exact pinned ZIP, for example:

```sh
export K13_MANIFEST="$PWD/training/experiments/core_k11_corpus_manifest.json"
export K13_ARCHIVE=/path/to/gutenberg.zip
# URL and SHA-256 are in the pinned JSON. Download exact bytes, no NLTK rewrite.
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -p test_k13_preflight.py -v
python -m training.experiments.k13 benchmark --archive "$K13_ARCHIVE" \
  --manifest "$K13_MANIFEST" --out runs/k13-timing
```

The unit suite has a mandatory live descendant-memory allocation test, not a
mock or skip. On a nondelegated/read-only runtime the suite fails with a
resource-harness error; standalone timing is still permitted diagnostically
and marks its measured self RSS **ineligible** for the scientific RAM gate.
A standalone benchmark never starts the 400/512 training schedule.

## Later full run (explicit opt-in only)

Open [core_k13_colab.ipynb](core_k13_colab.ipynb) in a CPU runtime. It is
off by default and records the exact checked-out software commit, CPU/Torch
identity and actual Colab UI unit balances (null if not visible). It sets up
an isolated CPU-only Torch wheel, verifies the archive, then calls
`python -m training.experiments.k13 run --execute-full ...` in a fresh output
directory. If the runtime has no writable delegated cgroup v2 parent, the
driver writes `ABORT_RESOURCE_HARNESS`; it must not weaken the experiment
to an RSS-only run. A suitable authorized parent can be set in the notebook
or via `--cgroup-parent`. The driver itself runs the mandatory unit suite
with zero skips and timing gate under the job cap before it writes the
full-run launch receipt. The benchmark's local timing pass alone is never
authorization to train.

The full run was **not launched** in the build task.

## Build receipt — CPU only; no full training

Implementation tested at `25dc094475ec19ca5f244e6b8a8583e0a5a6c205`
(the notebook pins this revision). Manifest, source, all three K1 files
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
full experiment was started. This build resolves the three MAJOR code
findings and adds all three missing MINOR checks. The live cgroup check
cannot pass on this host and is deliberately not skipped. A writable
delegated cgroup v2 CPU runtime is required to authorize the later run.
Do **not** read the timing PASS as a scientific PASS or substitute the RSS
values for the relative lock RAM gate.

Unabridged receipts, including actual exit codes:

- [K13_PREFLIGHT_BUILD.log](K13_PREFLIGHT_BUILD.log) — every test and full live error traceback.
- [K13_TIMING_BUILD.log](K13_TIMING_BUILD.log) — full timing stdout/stderr, manifests, Watch rows and projection.
- [K13_TIMING_BUILD.json](K13_TIMING_BUILD.json) — machine-readable exact components, source pins, CPU/Torch identity, actual tensor dtypes/storage and ten updates.
- [K13_WATCH_BUILD.jsonl](K13_WATCH_BUILD.jsonl) — all 17 timing Watch rows, including all required fields.
- [K13_BUILD_RECEIPT.json](K13_BUILD_RECEIPT.json) — build status, launch gate, measured CPU/wall, verdicts and log digests.
- [K13_PREVIOUS_BUILD_ITERATION.log](K13_PREVIOUS_BUILD_ITERATION.log) — unabridged development checks and earlier measured ten-step timing invocation.
