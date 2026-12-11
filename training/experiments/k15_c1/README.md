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
python "$lab" CALIBRATE
python "$lab" VERIFY
# Launch once when ready to spend the locked number of pairs
python "$lab" SCREEN
```

[Open the Colab notebook](../../../colab/HiveMIND_K15_C1_byte_shift.ipynb) on a CPU
runtime. Run all for pre-flight, calibration and verification. The checkbox for
SCREEN defaults to off. Both entry points run the same code. To regenerate the
notebook from Git, run `python training/experiments/k15_c1/notebook.py`.

All modes accept `--out DIR` (default `runs/k15-c1`). Use a fresh directory per
experiment. CALIBRATE is standalone. VERIFY and SCREEN require both matching receipts
including the source digest, CPU model and package versions. The runner checks
SHA-256, recomputes the lock from raw arms and refuses to overwrite an existing
`screen-plan.json`. The checksums catch stale or edited files. They are not
signatures. A failed run does not authorize substituting seeds or dropping pairs.
`--jobs` caps the number of parallel pairs at five by default, limited to available
cores. Fewer cores increase elapsed time. Each arm is a fresh process on one
pinned CPU with one Torch thread, deterministic FP32 and hidden CUDA devices.
Both elapsed wall seconds and summed process CPU seconds are reported.

## What is measured

* **Pre-flight** runs eight unit tests including all 63 suffix perturbations,
  input-gradient and row isolation, opcode preservation, 30-step stock parity
  including a reload at step 15, reserve-byte audit, 32,768 accepted examples,
  forced reversal collisions, power and receipt tests. A 50-update diagnostic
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
  between-initialization null. This still determines the SCREEN lock.
* **Matched diagnostic** runs one additional C1 arm per seed, paired with the
  `s+50000` control on the same core. Both start from identical state and see
  the same batches and evaluation data. These model initializations are separate
  from SCREEN. The receipt reports accuracy by seed, sorted control scores and
  their largest adjacent gap, plus the paired SDs and the same power calculation
  applied to the matched differences. The five-pair estimate is uncertain.
  A gap alone cannot establish two population modes. No pilot result sets a
  quality threshold or contributes to SCREEN. The expanded calibration has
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
books are scored again after the task. The post-task values are diagnostics.
No replay or locks are active. A positive result still requires replay-on
replication and a larger raw stream.

All arms share the same held-out payload orbits `{p, reverse(p)}`. The fixed
upstream set has one internal reversal collision. A deterministic same-opcode
redraw preserves 1,000 copy and 1,048 reverse items. The training generator
rejects both orientations under either opcode. Greedy exact match uses
`micro_lab.exact_match`. The macro result gives both components equal weight.

## Power and verdict

CALIBRATE searches integer n from 2 with the one-sided 95% noncentral t
survival probability at noncentrality `bar * sqrt(n) / sample_SD`. It reports
individual minima and locks the **first eligible n** with
`power_B + power_macro - 1 >= .80`, a conservative joint lower bound with
arbitrary endpoint dependence. Keep at least five pairs, or six when the
macro SD exceeds 1.5 pp. Seeds are positive multiples of 101. Only C1 is tested.

Power refers to detecting +0.030 bpb and +3 pp against zero. Equivalently,
the same power applies to clearing those bars with true gains twice as large.
At a true gain exactly on a bar the one-sided 95% lower limit clears it only
about 5% of the time under the t model, regardless of n. There is no finite n
giving 80% PASS probability there. Retention, components and resources impose
additional gates. Projected margins in the receipt use A/A spread. SCREEN
uses the locked t critical value and actual paired sample SD for each interval.

Positive B gain is control minus shift bpb after B. Task gains are shift minus
control in pp. A penalty is shift minus control after B. Excess forgetting
subtracts the corresponding A-end penalty. The maximum tolerable component
loss is the larger of its calibrated one-sided margin and twice the worst
single-panel SE, `2 × 100 × sqrt(.25/1000) = 3.1623 pp`. The shared panel is
fixed, so this floor does not shrink with seed count.

* **PASS** requires both gain lower bounds at or above their bars, the lower
  bound for each component above or equal to its negative tolerance, both
  A upper bounds ≤0.020 bpb and all costs within limits.
* **KILL** requires an upper bound strictly below a gain or component floor,
  an A lower bound above the ceiling, or a measured cost breach.
* **INCONCLUSIVE** covers other complete comparisons. Invalid inputs, missing
  arms, timeouts, broken matches or nonfinite scores abort without a quality verdict.

## Long Colab runs

The notebook's optional **PERSIST** setting stores the receipts and plan in
`MyDrive/k15-c1-results`. Choose it at first calibration and on each subsequent
visit. A resumed session must match the receipts' CPU model and software. Use
one writer and the same notebook version throughout. `MAX_BLOCKS` can bound the
work per visit without changing the design. The default zero runs the rest.
Without persistence, the runtime's temporary directory disappears on reset.

The equivalent local resumable entry point after VERIFY is
`python training/experiments/k15_c1/sessions/screen.py --out runs/k15-c1 --blocks 1`.
Choose either this driver or one-shot SCREEN for a given output directory.
The driver checks the same locks and uses the same workers. Each two-pair
block starts at an even index to preserve arm order. It chains receipt hashes,
repeats only interrupted blocks and calls the verdict function once after
all pairs, including an odd final seed, have completed. Run
`python training/experiments/k15_c1/sessions/check_resume.py` to exercise
interruption, corruption and duplicate-decision handling on synthetic rows.
