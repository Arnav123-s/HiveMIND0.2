# BiVote fusion: CPU verdict and Colab certification

Base: `d2504bd18a9e3daea19390fd52615a4c3f104c80`.

**S2 is the surviving candidate; S1 is rejected.** All S2 flags default off.
The experimental S1 implementation is preserved in the history at `344d804`
(`ns_dtype`/`--ns-dtype`, default `fp32` on that revision), not in the shipping
HEAD. It used CUDA `mm`/`bmm` with fp16 operands and fp32 output/accumulation
(no bf16 or reduced-precision reductions), with CPU FP16 operand rounding and
FP32 matmul to emulate the unavailable CUDA GEMM. It cleared the one-step
checks but failed the paired EM band on both seeds. Do not enable or profile
that candidate as an accepted change.

| Seed | Plain EM | S1 only EM | S2 only EM | S1+S2 EM | Verdict |
|---|---:|---:|---:|---:|---|
| 101 | .80859375 | .79296875 | .80859375 | .79296875 | S1/combined fail |
| 202 | .80078125 | .84375000 | .80078125 | .84375000 | S1/combined fail |

S2-only reproduced all 500 losses and final state digests exactly for each seed.
See `SPEED_NS_FUSE_CPU_CURVES.csv` for all losses, side by side. The actual T4 S1
behavior was not measured; the emulation failing is why the branch does not ship
it under the requested rejection rule. No GPU timing claims are made.

`--opt-compile` selects fullgraph `torch.compile` for both stages; independent
`--opt-stage-a` and `--opt-stage-b` override it with `eager`, `compile` or `triton`.
`--fast` retains its original meaning. Neither a compile failure nor a timing
miss silently selects a different implementation. Stage A receives the original
eager RNG draw and returns bits, int8 evidence and count. The original Python
governor consumes the count. Stage B writes installed weights directly, after
the unchanged AdamW and clamps. The Triton fallback uses one vote/reduction kernel
per matrix plus a zero-initialized scalar for atomic counting (and the required
eager RNG draw); stage B uses one direct-store kernel. Triton disables FP
contraction for the stochastic rounding expression. Compile Stage A passes
three FP32 scalar coefficients in a small tensor to avoid recompilation every
step; both stage variants require GPU certification.

## CPU verification notes

PyTorch 2.15.0+cpu, no CUDA devices. Fullgraph compilation exercised actual
Inductor-generated CPU code (matching Debian Python 3.13 headers extracted locally
and passed via `CPLUS_INCLUDE_PATH` because the system lacked `Python.h`).
Both stages individually and together passed one-step checks: exact flipped-bit
sets, int8 evidence, counts/governor and generator state, with float weight
agreement. The fixed synthetic evidence spans -127..127; reference flip counts
are 35,950 (normal) and 36,535 (margin compensation). CPU S1 candidate minimum
per-matrix flip-mask agreement 0.9998168948, minimum flip-set Jaccard 0.99926829,
minimum NS-direction cosine 0.9999995828. It nevertheless failed the paired EM
band (deltas -0.015625 and +0.04296875).

Default-state SHA-256 including installed weights was compared at each of 10
steps for tau=8 and tau=64 against an independent base worktree: **20/20 identical**.
Final tau=8 hash `79b45a666dd6dc36705a1b5f4c8ac7dde90bc204fb0fe2523e012a32ba8f34b4`;
tau=64 hash `8b830d4481e35c39ae221ddbec87d1f1d078726b0c0ce6796f48a1450f1c0975`.
The two new pure-tensor tests pass. Actual runner smoke with `--opt-compile
--steps 2 --dim 32 --layers 1 --ctx 32 --batch 4`, a deterministic local byte
file, returned status DONE with 2 steps and 4 flips.

Ordinary `pytest -q tests` exits 2 on both base and final HEAD due to the same
four collection errors (missing `.github/workflows/grow.yml` or retained-skills
case data). `pytest -q --continue-on-collection-errors tests` full comparison:

- Base: `83 failed, 1079 passed, 21 skipped, 45 warnings, 4 errors` (exit 1).
- Branch run begun on the evaluation candidate, with defaults off during the
  rejection edit: `84 failed, 1078 passed, 21 skipped, 45 warnings, 4 errors`
  (exit 1).
- The only additional failure ID was `test_runner_fast_flags[flags0]` (wall
  budget 3 s, completed 2 rather than ≥3 steps, while other tests ran). The
  targeted final run likewise had a transient `[flags1]` wall-budget failure.
  Both variants passed on both base and final HEAD on controlled rerun with
  `OMP_NUM_THREADS=1` (2 passed each, exit 0).
- Clean final-HEAD rerun, with no competing training jobs: `83 failed, 1081
  passed, 21 skipped, 45 warnings, 4 errors in 416.44s` (exit 1). The 87
  failed/error IDs match the base exactly (zero new, zero resolved); the two
  additional passing tests are the new pure-tensor tests. The suite is not
  green in this incomplete checkout, but the zero-new-failure gate passes.
  Final targeted checks reproduced the pre-existing binary golden failures;
  actual base-vs-final digests were identical as noted above.
- Final-HEAD paired runs repeated after removal of S1: both seeds again had
  delta EM 0, all 500 losses identical and identical final digests (exit 0).

## Colab cells (GPU only, after selecting T4 runtime)

**Cell 1 — Checkout and environment.** In a Colab notebook with your existing
repository checkout and normal GitHub access:

```python
import subprocess, sys, torch, triton
from pathlib import Path
repo = Path('/content/HiveMIND0.2')  # existing checkout; adjust only if needed
assert repo.is_dir()
def run(*args):
    subprocess.run([str(a) for a in args], cwd=repo, check=True)
run('git', 'fetch', 'origin', 'codex/speed-ns-fuse')
run('git', 'switch', '--detach', 'FETCH_HEAD')
assert torch.cuda.is_available()
print(torch.__version__, torch.cuda.get_device_name(0), triton.__version__)
check = 'training/experiments/check_speed_ns_fuse.py'
profile = 'training/experiments/profile_speed_ns_fuse.py'
```

**Cell 2 — Isolate unit gates, try compile first; explicitly test Triton candidates.**
All combinations being considered for deployment must pass. This cell reports
failures without masking them so you can choose a passing fallback. Both plain
and batched NS/fast-sync, with and without margin compensation, are checked.

```python
unit_ok = {}
for A, B in [('eager','eager'), ('compile','eager'), ('eager','compile'),
             ('compile','compile'), ('triton','eager'), ('eager','triton'),
             ('triton','triton'), ('triton','compile'), ('compile','triton')]:
    tag = f'{A}-{B}'
    rc = subprocess.run([sys.executable, check, '--device','cuda','--unit',
                         '--stage-a',A,'--stage-b',B,'--out',f'/content/unit-{tag}.json'],
                        cwd=repo).returncode
    unit_ok[A,B] = (rc == 0)
print(unit_ok)
```

**Cell 3 — Paired micro-add correctness before timing.** Frozen micro-lab model
(dim 64, 3 blocks, batch 256, 500 steps, fixed 256-item held set, seeds 101/202),
using shipping `CH.BiVote` in both arms. `losses` contains every training loss,
`curve` contains loss, fixed probe loss and EM every 100 steps. Certification is
explicit for each stage combination; under-band compile-stage candidates are
replaced by Triton alternatives only after executing this cell on them.

```python
certified = {('eager','eager')}
def certify(A,B):
    assert unit_ok[A,B], 'Unit gate failed'
    for seed in (101,202):
        run(sys.executable, check, '--device','cuda','--pair','--seed',seed,
            '--stage-a',A,'--stage-b',B,'--out',f'/content/pair-{A}-{B}-{seed}.json')
    certified.add((A,B))
for A,B in [('compile','eager'), ('eager','compile'), ('compile','compile')]:
    if unit_ok[A,B]:
        try: certify(A,B)
        except subprocess.CalledProcessError as e: print('REJECT', A,B,e)
print(certified)
```

**Cell 4 — Timing, only for candidates with both paired gates passed.** Use the
same byte stream and the same existing fast flags as the original trace.
Use the original annotation/trace analysis if available; the helper exports
Kineto traces annotated `step` and post-backward `optimizer`. Warmups are not
recorded. Compare baseline against each isolated compile stage; if its gain is
under 20 ms/step or it failed capture, certify the corresponding Triton choice
via Cells 2–3 and profile that instead. If a candidate never passes the correctness
gates, do not measure or ship it.

```python
data = '/content/bytes.u8'  # SAME raw training bytes as reference trace
assert Path(data).is_file()
old_flags = []  # populate exactly as in original trace (default = 432 GEMMs)
def trace(A,B):
    assert (A,B) in certified
    run(sys.executable, profile, '--data-file',data,'--stage-a',A,'--stage-b',B,
        '--trace',f'/content/{A}-{B}.json',*old_flags)
for A,B in sorted(certified): trace(A,B)
# Example if Stage A compile is unsuccessful, after reading the trace:
# certify('triton','eager'); trace('triton','eager')
# certify('triton','compile'); trace('triton','compile')
# If both compile stages miss their timing gates:
# certify('eager','triton'); trace('eager','triton')
# certify('triton','triton'); trace('triton','triton')
```

Compare optimizer spans (not merely summed kernel times), step spans, GEMM GPU
ms, elementwise/copy GPU ms and launch counts across the five measured steps.
Pass only at optimizer ≤250 ms/step and total ≤1270 ms/step; report S2 stage gains
separately and S1 as rejected (no measured gain). Because the reference raw
trace/annotation script was not provided, do not assume differently scoped
profiler spans are directly comparable.
