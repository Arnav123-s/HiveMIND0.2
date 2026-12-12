# S-W8 on a Linux CPU

This opt-in experiment uses the `cb3909e` trainer and the `0f5f174` packed CPU
engine. It has no dependency on Colab, a GPU, a network connection, or a
pretraining run. Nothing on the generation path selects the result.

Use Python 3.13, CPU PyTorch 2.15, NumPy and pytest. Put the original
`p3b_hashes.txt`, `p3b_summary.json`, `p3b_packed_weights.bin`, `p3b_scales.json`,
`p3b_fp32_tensors.npz`, `p3b_eval_slice.bin` and `p3b_run.py` in one directory.
The runner is only hashed. The state dict and training dataset are unnecessary.

## One standalone update

Run from the repository root. Supply at least 1,025 bytes at the requested
offset. Use a new output file. The source files stay unchanged.

```sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python training/experiments/ondevice.py "$P3B" "$STREAM" candidate.npz --threads 4 --seed 7
```

Each session starts from verified P3b with fresh AdamW state. It trains only
the two LayerNorms in block 11 and the alpha/beta rows of projections 44–47
at one quarter of their original rates. The eight 1×128 margin-gated losses
use disjoint targets. The four gradient matrices are temporary. The NPZ
contains 16,896 FP32 values (67,584 bytes) plus identification and ZIP headers.
No evidence, bit changes, optimizer state or KV cache carries over.

Use `--control` for the full last-block BiVote replay. It starts at zero
evidence, tau 64 and eta 3 → 1.5. With step fraction i/8 the first governor
increase can affect step four. The sum of worst-case integer increments is
60, including rounding. This bound only permits skipping voting for the
fixed fresh session. The shortcut uses PyTorch's functional AdamW kernel
to avoid importing the graph compiler. The control uses stock AdamW.

To read a candidate in a fresh W2 engine, build the library and pass
`last_block_path` to the constructor. Omit that argument for the original.
Keep the base until all gates pass.

```sh
make -C bench/cpu libhm_cpu.so
PYTHONPATH=bench/cpu python - "$P3B" candidate.npz <<'PY'
import sys
from checkpoint_inputs import p3b_inputs
from p3_engine import P3Model
files, summary = p3b_inputs(sys.argv[1])
with P3Model(files["packed"], files["scales"], files["shared"], threads=4,
             expected_packed_sha256=summary["packed_sha256"],
             last_block_path=sys.argv[2]) as engine:
    print(engine.generate(list(b"Hello"), 16))
PY
```

## Cloud verification

```sh
make -C bench/cpu check-engine
python -m pytest -q tests/test_ondevice.py tests/test_binary_train.py \
    tests/test_equal_bytes_runner.py bench/cpu/test_p3_engine.py
python bench/cpu/bench_device.py "$P3B" "$RESULTS" --threads 4
```

Allow about 1.1 GB of temporary disk for streaming the dense and packed
frozen prefixes. They are independent and checked against unsplit forwards.
Each of the 256 original sequences contributes 511 targets. The extra 15
samples each contribute 4,088 targets. Ten cover different topics outside
the scored prefix of the P3b evaluation tail. Five cover different byte
formats in the checkout. File order, offsets and SHA-256 are in the report.
No validation bytes enter the optimizer.

Seeds 7, 8 and 9 start independently at byte offsets 4096, 16384 and 32768
in the pinned README. Each trains on 1,024 targets, then scores the next
1,024 in eight independent windows. Five fresh-process pairs alternate
execution order. Wall time includes input checks, load, eight steps and save.
The report also records updates alone, process time including interpreter
startup and shutdown, and separate validation time. Peak RSS is the highest
Linux process high-water mark in bytes across phases and arms.

A separate replay checks exact per-step parameter and optimizer digests,
the frozen weights, unchanged bits and zero control flips. Parity uses the
first 256 logits positions, 256 greedy bytes from a 32-byte prompt and the
entire official holdout, before and after each update. Causal verification
checks every greedy decision using only its preceding bytes.

Exit 0 requires all gates. Exit 1 with a KILL report retains P3b. The median
load-through-save wall must be below 5 seconds and at least 1.5× faster
than control. Peak RSS must be below 2 decimal GB. Each local gain must be
at least 0.001 bpb and their mean at least 0.01. Absolute parity error must
be at most 0.0005 bpb, with 256/256 argmax matches, logit error at most
0.001 and identical rollout. Official drift must be at most +0.01 bpb per
seed. Both mean and maximum domain drift must be at most +0.005. Curves
include step zero. Cold drift is step 2 minus step 0. It must not exceed half
the positive final drift, or zero if the final score improved. This is
checked on the official holdout, each domain and their equal-weight mean.
Cloud measurements do not certify any laptop timing.
