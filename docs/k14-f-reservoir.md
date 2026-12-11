# K14-F · Task-boundary-aware balanced replay

Can a 4,096-slot shared history match a growing bank after four tasks at the same replay dose? This CPU screen has one candidate, F. A pass earns a longer stream test. The learner knows when a task ends. Four tasks cannot establish indefinite retention.

This is the executable revision of the [original design at 3669870](https://github.com/Arnav123-s/HiveMIND0.2/blob/36698702b6b4392add32e79c31df6a6212077dd9/docs/k14-continual-retention-spec.md) after the December 11 attack round. The [K13 meter](../training/experiments/k13/proc_tree.py) and supervisor are unchanged from `a892d07`. The [adapter](../training/experiments/k14_contract.py), [runner](../training/experiments/k14/runner.py) and [decision rule](../training/experiments/k14/stats.py) define this screen.

## Local verification

The [receipt](../training/experiments/K14_F_LOCAL_RECEIPT.json), [test output](../training/experiments/K14_F_PREFLIGHT.log) and [notebook output](../training/experiments/K14_F_PILOT.log) cover the exact harness at `37344b9` on a Xeon Platinum 8573C. All 41 tests passed with zero skips. Projected eight-seed costs were 2,699.00 CPU seconds and 2,212.13 wall seconds including setup, tests and pilot. The unscored N check lost 1,858 of 9,331 acquired A predictions and improved D by 0.78309 bpb. The local gate passed. A Colab host must measure its own throughput.

## Run

Open [the notebook](../training/experiments/core_k14_f_colab.ipynb) on a **CPU runtime**. Run all with **PILOT** for an unscored host measurement. **SCREEN** runs the same checks and pilot before the eight seeds, all under a single budget. A previous receipt cannot authorize a new host. The last cell packages the evidence even after a timing stop.

For Linux with readable procfs, zero swap, Python 3.11+, NumPy and CPU-only PyTorch, run from the repository root. Each output directory must be new. The notebook also charges setup time.

```sh
export K13_ARCHIVE=/tmp/k11-gutenberg.zip
curl -fLsS https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/gutenberg.zip -o "$K13_ARCHIVE"
python -m unittest discover -s tests -p 'test_k1[34]*preflight.py' -v
python -m training.experiments.k14 PILOT --archive "$K13_ARCHIVE" --out runs/k14-f-pilot
```

To run the guarded screen in a single job, use the following command.

```sh
python -m training.experiments.k14 SCREEN --archive "$K13_ARCHIVE" --out runs/k14-f-screen
```

Both modes require 17 K13 and 24 K14-F checks, all passing with zero skips. Fixtures cover the ESRCH/ENOENT race, live child allocations, a deliberately larger shared A peak, replay provenance, actual trainer rates, per-position scoring, alternating control differences, a refused screen, and a full seed's log sequence with simulated updates and scores. The separate timing worker uses the real model, sampler, optimizer, panels, locks and replay.

## Paired stream

| Task | K11 archive member stem | Fresh updates | End tick | Data RNG offset |
|---|---|---:|---:|---:|
| A | austen-emma | 400 | 400 | 10000 |
| B | melville-moby_dick | 112 | 512 | 20000 |
| C | bible-kjv | 112 | 624 | 70000 |
| D | edgeworth-parents | 112 | 736 | 80000 |

Verify the [manifest](../training/experiments/core_k11_corpus_manifest.json), archive, 18 shards and pinned K1 files. Each book supplies unmodified bytes `[0,408005)` for training and `[408005,466292)` for evaluation. The KJV is a collective translation. The four sources have distinct authorship. For each fresh step, call Python `Random(seed+offset).randrange(407997)` 64 times. Only the current training prefix and evaluator panels are exposed during a task.

Seeds 101, 202, 303, 404, 505, 606, 707 and 808 each get one persistent process. Train A once, then restore its full checkpoint for every arm in NRLF order rotated left by seed index. Verify state, gradients, governor and RNG digests. Only R and F restore the A bank and its insertion tape. Every step optimizes mean CE over all eight next-byte targets in every row.

The deterministic FP32 Tiny learner uses width 128, three layers, four heads, 256 bytes, 589,824 binary switches, int16 evidence, synchronous orthogonalized MuonBiVote, γ = 0.98 and τ = 64. AdamW rates stay 0.001 and 0.0003. The base vote rate follows `12 − 10.5 × tick/736` through A, then stays at the A400 value **6.293478260869565** through D. The layer governor remains active. No clock resets at task boundaries.

| Arm | Fresh + old per B/C/D update | State while training D |
|---|---|---|
| N | 64 + 0 | No replay or locks |
| R | 64 + 4 | Three frozen 4,096-slot banks plus staging |
| L | 64 + 0 | Permanent union of signed-support locks |
| F | 64 + 4 | One 4,096-slot bank plus staging |

R and F stage Algorithm R on fresh occurrences only, with a continuous insertion tape at seed + 30000. At close, R retains each bank. F adopts A, then replaces history slot j with staging slot j when `mix.randrange(t) == 0` in ascending slot order at close t, using seed + 60000. Free staging after every close, including D. Reconstruct realized shares offline. F has 36,864 bytes of persistent payload and 73,728 bytes including staging. RNGs, counters, model, float state and temporary allocations also count toward RAM.

R samples uniformly from the concatenation of all old slots. F samples from its shared bank. Each uses four independent draws with replacement at seed + 40000, giving identical B replays and 1,344 old rows per arm over B–D. L adds up to floor(group size / 8) free switches per matrix and current bit after each task. Rank by descending signed support, break cutoff ties on a continuous seed + 55000 tape and defer vetoed flips using K13's packed policy.

## Readout and decision

Each panel has 4,096 nine-byte windows starting at `408005 + floor(58279 × j / 4096)`. Score **all 32,768 labels** in window-major order with lowest-index ties and double log-softmax. Probe each incoming task at entry and 16 updates before its end, and all seen tasks at each endpoint. Verify unchanged model, tape, bank and lock hashes around each probe. The ten accuracy cells use endpoint first, then evaluated task. Also report bpb, final four-task mean, old-task mean O and per-task forgetting.

Freeze A prediction IDs wrong at entry and correct at both A384 and A400. Q is their retention at D. Analogous B and C cohorts are diagnostic. Empty cohorts have no rate. Require at least 128 acquired A IDs and 32 losses by N per seed, plus mean entry-to-exit N bpb improvement of at least 0.05 separately on B, C and D.

| Within-seed contrast | Separate bounds | Floor |
|---|---:|---:|
| O(F) − O(N) | 1 | +0.005 |
| O(F) − O(control), R and L separately | 2 | −0.005 |
| F − R accuracy on BA, CA, CB, DA, DB, DC | 6 | −0.015 |
| Q(F) − Q(N) | 1 | +0.030 |
| N − F exit bpb for B, C, D | 3 | −0.020 |
| F − N current accuracy on BB, CC, DD | 3 | −0.005 |

For each of 16 rows use the mean of eight paired effects and sample SD divided by √8. Use t₇ = 2.3646242516 for lower limits and 4.408365321180253 for Bonferroni upper limits (one-sided 0.025 / 16). No selection of the worst cell or strongest control within seed. PASS requires every lower bound to meet its floor. KILL requires any upper bound strictly below its floor or a verified F cost breach. A cost breach takes priority even after interruption. Missing pairs, invalid controls, weak signal and remaining cases are INCONCLUSIVE. No fallback candidate or seed substitution.

## Costs and launch guard

The matched B–D charge includes sampling, staging, replay, optimizer steps and closes. Compare integer wall-nanosecond sums, requiring F ≤ 1.20 × N. Charge A preparation once to replay arms only in total A–D comparisons. Probe, logging and transport costs stay in job accounting. A fresh live RSS series in the same child measures each arm. Require **F child − N child ≤ 50,000,000 bytes** and **both shared A and F below 1,000,000,000 bytes**. Lifetime high-water marks and wait4 remain in job accounting. The 20 ms sampler can miss shorter phase-local spikes. Unreadable live measurements stop execution.

PILOT runs the full unscored A→D N control on seed 101 and eight B updates on each other arm. It fills staging from the remaining fresh B tape to time real closes. N must lose at least 64 acquired A IDs and improve D by at least 0.10 bpb. The full signal check can take longer than a minute. Its time is charged. Discard pilot state before screening.

For CPU and wall independently, start with incurred time and add 1.10 times the projected components. Weight arm medians by **8,576 width-64 updates** and **5,376 width-68 updates**. Include 480 median panels, eight measured worker startups with verification and restores, and 128 closes at the slowest measured close. Include supervisor sampling overhead in the CPU projection. If CPU exceeds **5,400 s** or wall exceeds **4,200 s**, save `ABORT_TIMING` and launch no scored worker. The K13 watchdog also stops and reaps active workers at the time limit, on swap or on reaching 9,000,000,000 bytes.

The fresh run directory contains `manifest.json`, `preflight.log`, `projection.json`, `summary.json` and worker subdirectories. The [auditor](../training/experiments/k14/audit.py) reconstructs fresh and replay tapes, checks step/flip identities, validates panel bitsets and recomputes each seed's metrics from the JSONL logs before reduction. The local receipt is timing and signal evidence only.
