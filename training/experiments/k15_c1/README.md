# K15-C1 · Previous-byte shift

Only the first block's QKV projection changes. For normalized input `z`, channels
`0:d/4` at position `t>0` come from `z[t-1]`. Each row starts with its own
complete `z[0]`. All other channels, residuals, masks, RoPE, weights and updates
follow [the portfolio](../../../docs/k15-capability-portfolio.md) at `e87e659`.
The [independent review](https://docs.google.com/document/d/1OLBhR_GJP-tm7tRqH9M2t99VhdVarSvf/edit)
supersedes zero-fill, the raw component kill and inclusive timing. This experiment
does not change production defaults.

## Run on CPU

Use Linux x86-64 with glibc 2.33+, Python 3.10+, NumPy, SciPy, PyTorch,
Git, GNU patch, taskset and g++ with OpenMP. The notebook includes the four
pinned source snapshots, so it works without cloning or authenticating.
For a checkout, start at the repository root. Git fetches absent commits by
their registered branch and reads the exact revisions in `sources.py`.
Set `K13_ARCHIVE` to the pinned Gutenberg ZIP for offline use. The default
downloads that same ZIP. K13 verifies the manifest, archive, members and raw ranges.

```bash
lab=training/experiments/k15_c1/run.py
python "$lab" PREFLIGHT
python "$lab" PLAN
python "$lab" VERIFY
# Launch once when ready to spend the locked number of pairs
python "$lab" SCREEN --jobs 2
```

[Open the Colab notebook](../../../colab/HiveMIND_K15_C1_byte_shift.ipynb) on a CPU
runtime. Run all for pre-flight, sizing and verification. The checkbox for
SCREEN defaults to off. Both entry points run the same code. To regenerate the
notebook from Git, run `python training/experiments/k15_c1/notebook.py`.

All modes accept `--out DIR` (default `runs/k15-c1`). Use a fresh directory per
experiment. PLAN uses the pinned pilot. For a separate fresh experiment, standalone
CALIBRATE can replace PLAN in a new directory. VERIFY and SCREEN require a
current pre-flight and a matching sizing or calibration receipt,
including the source digest, CPU model and package versions. The runner checks
SHA-256, recomputes the lock from raw arms and refuses to overwrite an existing
`screen-plan.json`. The checksums catch stale or edited files. They are not
signatures. A failed run does not authorize substituting seeds or dropping pairs.
`--jobs` caps the number of parallel pairs at five by default, limited to available
cores. Fewer cores increase elapsed time. Each arm is a fresh process on one
pinned CPU with one Torch thread, deterministic FP32 and hidden CUDA devices.
Both elapsed wall seconds and summed process CPU seconds are reported.

## What is measured

* **Pre-flight** runs nine unit tests including all 63 suffix perturbations,
  input-gradient and row isolation, opcode preservation, 30-step stock parity
  including a reload at step 15, reserve-byte audit, 32,768 accepted examples,
  forced reversal collisions, power, verdict and receipt tests. A 50-update diagnostic
  compares zero-fill with self-copy. Its answer CE traces have no selection role.
  The small benchmark balances arm order on identical text and task batches.
* **Full width** runs five forward, backward and BiVote finish updates per
  Tiny(12,768) arm using screen batches (16 × 64). Each worker has separate
  memory and takes turns on the same core. The checks use the Linux RSS high-water
  mark and sample glibc live allocations plus mmaps every 5 ms. The latter can
  miss short spikes. Both increments must fit 16 MiB. The fixed mmap threshold
  is for both full-width workers only. This shape check uses a shorter context than the 512-byte
  training recipe.
* **Decode** uses the actual packed 84,934,656-switch five-update control and
  learned shared state from that check. Both upstream engines are compiled in
  a temporary directory with the small opt-in [patch](engines.patch). Each
  compares its own 64-token logits with 40+24 and 1+63 decoding, max error
  ≤1e-5. Fresh sequences reset context. The handoff saves the original final
  LN1 slice (768 bytes per FP32 stream at width 768). Engine B uses the scalar
  backend from the team's W2b gate to avoid its known AVX packer defect.
  Timing covers two 256-token runs per arm, alternating order in eight-token
  blocks and swapping allocations between runs. Two more isolated processes
  measure decode RSS. These tests make no claim about P3b quality or absolute
  logit agreement across different quantizers.
* **Calibration** trains five control pairs for 384 Emma updates, 384 Persuasion
  updates and 512 answer-only copy/reverse updates. Each side receives identical
  data. Initial model and vote seeds are `s` and `s+50000` to measure a
  between-initialization null.
* **Matched diagnostic** runs one additional C1 arm per seed, paired with the
  `s+50000` control on the same core. Both start from identical state and see
  the same batches and evaluation data. These model initializations are separate
  from SCREEN. The receipt reports accuracy by seed, sorted control scores and
  their largest adjacent gap, plus the paired SDs. A gap alone cannot
  establish two population modes. The expanded calibration has
  15 workers in total. The 360 s timeout applies separately to each worker.
* **Screen** uses the same schedule and a single change. Both arms initialize
  from `s` and must match the hash of the complete starting state, optimizer,
  governors and RNGs. They use the same hashed batches. Arm order alternates,
  control first at 101. Costs divide summed shifted times by control times,
  separately for text and task updates (≤1.08× each) and B-end 1×64 no-grad
  forwards (20 warmups then 200 timed, ≤1.05×). Setup, scoring, hashing and
  batch generation are outside update timing. The 360 s whole-arm timeout
  includes them. Peak RSS must be below 10 decimal GB with zero swap and
  at most 16 MiB additional RSS in every pair.

For each book the training stream begins at 0 and stops after 393,216 targets
without wrapping. Evaluation uses bytes [408005,424645) in 256 disjoint rows
of 65 bytes. Plain CE covers all 64 next-byte targets. D stays excluded. Both
books are scored again after the task. Both post-task scores guard retention.
No replay or locks are active. A positive result still requires replay-on
replication and a larger raw stream.

All arms share the same held-out payload orbits `{p, reverse(p)}`. The fixed
upstream set has one internal reversal collision. A deterministic same-opcode
redraw preserves 1,000 copy and 1,048 reverse items. The training generator
rejects both orientations under either opcode. Greedy exact match uses
`micro_lab.exact_match`. The macro result gives both components equal weight.

## Power and verdict

B compression on held-out Persuasion immediately after the B phase is the
only primary endpoint. Each observation is control bpb minus C1 bpb for
one matched seed. A positive 0.030 gain means C1 spends 0.030 fewer bits
per byte. All confidence bounds are one-sided 95% paired t limits, using the
actual SCREEN sample SD and the locked critical value.

PLAN checks the SHA-256 of the [pilot](../../../results/k15-c1-byte-shift/calibration.json)
from `33acf98`, reconstructs the raw pair differences and ignores the archived
joint lock. The independent-control B SD was 0.02302689845 bpb. The matched
C1 pilot SD was 0.01322913347 bpb. Each has only five observations. Use the
larger estimate for conservative sizing. Neither pilot arm supplies a SCREEN
observation. The matched pilot used alternate initializations.

Find the smallest eligible n (minimum five) with
`nct.sf(t.ppf(.95, n-1), n-1, .030*sqrt(n)/SD) >= .80`.
Five pairs give 77.08% detection power against zero. **Six give 86.02%**
with seeds 101, 202, 303, 404, 505 and 606. At a true gain of 0.030 the
lower bound clears 0.030 only 5% of the time under the t model. At a true
gain of 0.060 it clears 0.030 with 86.02% probability under the sizing
assumptions. The additional safeguards can lower the overall PASS rate.

* **PASS** requires the lower bound on B gain to reach 0.030, both upper
  bounds on post-task penalties (C1 minus control bpb on A and B) to be
  ≤0.020 each, and all cost checks to pass.
* **KILL** if the upper bound on B gain falls below 0.030, either post-task
  penalty lower bound exceeds 0.020, or a verified cost exceeds its cap.
* **INCONCLUSIVE** covers other complete comparisons. Missing, nonfinite,
  unpaired or over-budget measurements abort without a quality verdict.

Copy and reverse accuracy, their macro average, each arm's worst macro seed,
the worst matched macro difference, A penalty at B-end and excess forgetting
are descriptive only. Their values cannot change n or the verdict.

## CPU budget and Colab checkpoints

Twelve single-threaded arms at the 360 s timeout reserve 4,320 worker
CPU seconds (1.20 CPU-h). Two CPU lanes run three blocks of two pairs in
up to 2,160 s of worker time. SCREEN allows 5,400 CPU seconds and 4,200 s
of wall time. The reserves exclude setup and orchestration. The separate
pre-flight took 624.1 s in the previous Colab return. PLAN reuses the
archived measurements without retraining. No GPU is used.

The notebook's optional **PERSIST** setting stores the receipts and plan in
`MyDrive/k15-c1-text-results`. Enable it from the first visit if resuming.
The CPU model, software, plan and driver must match. Use one writer at a time.
`MAX_BLOCKS` limits work per visit. Zero runs the remaining plan. Without
persistence, the runtime's temporary directory disappears on reset.

The equivalent local resumable entry point after VERIFY is
`python training/experiments/k15_c1/sessions/screen.py --out runs/k15-c1 --blocks 1`.
Choose either this driver or one-shot SCREEN per directory. The driver chains
block receipts and charges interrupted blocks at their full reservation before
retrying the same seeds. It only decides after all pairs finish. Run
`python training/experiments/k15_c1/sessions/check_resume.py` for synthetic
interruption, budget, corruption and duplicate-decision tests.
