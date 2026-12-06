# NS precision and BiVote fusion certification

Base: `d2504bd18a9e3daea19390fd52615a4c3f104c80`. All speed flags default off;
`--fast` retains its prior meaning. `--ns-dtype fp16` uses CUDA `mm`/`bmm`
with fp16 operands and fp32 output/accumulation, with reduced-precision reduction
and fp16 accumulation disabled. The polynomial, normalization, state, and master
weights are fp32 as before (bits uint8, evidence int8). CPU uses fp16 operand
round-trip followed by fp32 matmul, a correctness emulation, **not** a GPU test.

`--opt-compile` selects fullgraph `torch.compile` for both stages; independent
`--opt-stage-a` and `--opt-stage-b` override it with `eager`, `compile` or `triton`.
Neither compile failure nor a timing miss silently changes the algorithm. Stage A
receives the original eager RNG draw and returns bits, int8 evidence and count.
The original Python governor consumes the count. Stage B writes installed weights
directly, after the unchanged AdamW and clamps. The Triton fallback uses a single
vote/reduction kernel per matrix plus a zero-initialized scalar for atomic counting
(and the required eager RNG draw); stage B uses a single direct-store kernel.
Triton disables FP contraction for the stochastic rounding expression.

## Colab cells (GPU only, after selecting T4 runtime)

**Cell 1 — Checkout and environment.** In a Colab notebook with your existing
repository checkout and normal GitHub access:

```python
import os, subprocess, sys, torch
from pathlib import Path
repo = Path('/content/HiveMIND0.2')  # existing checkout; adjust only if needed
assert repo.is_dir()
def run(*args):
    subprocess.run([str(a) for a in args], cwd=repo, check=True)
run('git', 'fetch', 'origin', 'codex/speed-ns-fuse')
run('git', 'switch', '--detach', 'FETCH_HEAD')
print(torch.__version__, torch.cuda.get_device_name(0))
assert torch.cuda.is_available()
# Fail explicitly if the runtime lacks supported FP16 -> FP32 GEMMs.
a = torch.randn(16, 16, device='cuda', dtype=torch.float16)
assert torch.mm(a, a, out_dtype=torch.float32).dtype == torch.float32
assert torch.bmm(a[None], a[None], out_dtype=torch.float32).dtype == torch.float32
import triton
print(triton.__version__)
check = 'training/experiments/check_speed_ns_fuse.py'
profile = 'training/experiments/profile_speed_ns_fuse.py'
```

**Cell 2 — Isolate unit gates, try compile first; explicitly test Triton candidates.**
All combinations being considered for deployment must pass. This cell reports
failures without masking them so you can choose a passing fallback.

```python
unit_ok = {}
for A, B in [('compile','eager'), ('eager','compile'), ('compile','compile'),
             ('triton','eager'), ('eager','triton'), ('triton','triton'),
             ('triton','compile'), ('compile','triton'), ('eager','eager')]:
    tag = f'{A}-{B}'
    rc = subprocess.run([sys.executable, check, '--device','cuda','--unit',
                         '--stage-a',A,'--stage-b',B,'--out',f'/content/unit-{tag}.json'],
                        cwd=repo).returncode
    unit_ok[A,B] = (rc == 0)
print(unit_ok)
```

**Cell 3 — Paired micro-add correctness before timing.** For each candidate you
want to profile, run this with `A,B` set to that pair. S1-only is `eager,eager`
and S2-only is `--ns-dtype fp32` if necessary. Frozen add micro-lab model (dim 64,
3 blocks, batch 256, 500 steps, fixed 256-item held set, seeds 101/202); uses
shipping `CH.BiVote` in both arms. `losses` contains every training loss, `curve`
contains loss, fixed probe loss and EM every 100 steps.

```python
A, B = 'compile', 'compile'
assert unit_ok[A,B]
for seed in (101,202):
    run(sys.executable, check, '--device','cuda','--pair','--seed',seed,
        '--stage-a',A,'--stage-b',B,'--out',f'/content/pair-{A}-{B}-{seed}.json')
```

**Cell 4 — Timing, only for candidates with both paired gates passed.** Use the
same byte stream and the same existing fast flags as the original trace. Disable
all old fast flags if the reference used the default unbatched 432 GEMMs. Use the
original annotation/trace analysis if you have it; the helper exports Kineto
traces annotated `step` and post-backward `optimizer`. Warmups are not recorded.
Compare baseline against each compile stage alone; if its gain is under 20
ms/step or it fails capture, run the corresponding Triton choice after certifying
it via Cells 2–3. For final combined measurement also rerun Cells 2–3 with the
selected backends. No timing results are claimed by this document.

```python
data = '/content/bytes.u8'  # SAME raw training bytes as reference trace
assert Path(data).is_file()
old_flags = []  # populate exactly as in original trace
# List only configurations that have passed the correctness gates above.
configs = [('base','fp32','eager','eager'), ('s1','fp16','eager','eager'),
           ('s2a-compile','fp32','compile','eager'), ('s2b-compile','fp32','eager','compile'),
           ('s2-compile','fp32','compile','compile'), ('combined','fp16',A,B)]
for tag, dtype, sa, sb in configs:
    assert unit_ok[sa,sb]
    run(sys.executable, profile, '--data-file',data,'--ns-dtype',dtype,
        '--stage-a',sa,'--stage-b',sb,'--trace',f'/content/{tag}.json',*old_flags)
```

Repeat with `triton` for the stages failing the 20 ms/step compile gain. Compare
optimizer spans (not just summed kernel times), overall step span, GEMM GPU ms,
elementwise/copy GPU ms and launch counts across the five measured steps. Pass
only at optimizer ≤250 ms/step and total ≤1270 ms/step. Keep S1/S2 gains separate.
Because the reference raw trace/annotation script was not provided, do not assume
that differently scoped profiler spans are directly comparable.
