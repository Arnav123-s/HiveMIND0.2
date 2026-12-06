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
