# Constant exit gains — paired bench candidate

Base: `5291ed950a7463b2227ea0002678755a233b64fe`.
Actuator source: `129313fcd80a8751ed8907f39f7ce7d1d4015185`.
No 6,000-step experiment was run.

## Protocol and usage

The pinned base's native mix is MUL/ADD/SUB/COPYREV/LOGIC = 77/56/56/41/26,
with variable 1–2 digit operands for both MUL factors. That differs from
the requested bench. The default `mix_profile="legacy"` is unchanged.
Set `mix_profile="locked"` in **both** arms for ADD/SUB/MUL/LOGIC/COPYREV =
77/56/56/41/26 (approximately 30/22/22/16/10%) and MUL exactly
10–99 times 0–9. This yields 900 distinct MUL prompts, so the held panel,
optional final panel and marker probe are capped to 900 for that profile.
The other held panels retain their 2,048 rows, seed 777000, and the macro
remains equal-weight rather than training-mix-weighted. The optional final
exam is not active unless requested.

```python
from training.experiments import micro_lab as lab
import torch
torch.set_num_threads(1)
# Example invocation only; run from the Kaggle notebook for incremental JSON.
# lab.run_cell(task="mix5", trainer="bin-muonbivote", steps=6000,
#              arm="CONSTANT", mix_profile="locked", seed=101)
```

CLI: `python -m training.experiments.micro_lab --only mix5/bin-muonbivote
--steps 1 --arm CONSTANT --mix-profile locked` (writes harness results.json).
The paired notebook is `kaggle/micro_lab_constant_bench.ipynb`. Download that
file, import into a Kaggle notebook, select no accelerator (CPU), enable
Internet, and Run All. If the repository is private or Internet is disabled,
attach this revision's exact `training/experiments/micro_lab.py` as an input
dataset. The notebook verifies SHA-256 before importing the harness.
The four runs use seeds 101 and 202, PLAIN and CONSTANT, 6,000 steps, dim 64,
batch 256, gamma .98, tau 64, sync flips, raw-gradient gate off, and evaluation
every 500 steps. Each completed record is atomically written to an individual
`/kaggle/working/constant_bench_seed{seed}_{arm}.json`. Rerunning skips only
matching completed records; it rejects mismatched metadata.

## Actuator fidelity and accounting

The original gain head is kept as a zero-initialized `nn.Linear(64, 4)` with
bias, not replaced by a four-parameter optimizer. It sees an all-ones tensor
irrespective of the token values, so its effective degrees of freedom are four
shared gains in [0.5, 1.5], applied identically at every token, example and
block. The 260 parameters (1,040 bytes of FP32 parameters, excluding AdamW
states) are shared float parameters under the existing AdamW group at LR 1e-3.
There are no extra QLinear bits or context markers. This is **not** an
all-binary computation: the gain values and residual-path multiplications
are FP32 in the notebook, and BiVote already materializes its effective
weights in float. The original RGB constant arm at 129313f additionally
inserted a carry bucket byte in the sequence; that byte is intentionally
not introduced onto mix5, to isolate the context-independent gains themselves.

```python
attn = self.proj(h2)
ff = self.fc2(F.gelu(self.fc1(self.ln2(x + attn))))
gains = doses.repeat_interleave(16, dim=-1)[:, None, :]
return (x + attn * gains) + ff * gains
```

FFN sees unscaled x + attention, not the gained intermediate; the same scalar
per 16 contiguous residual channels multiplies the attention output projection
and FFN output projection, not the skip path. The gain vector is shared over
the three blocks. Gains can affect gradients and bit flips directly, but a
win cannot by itself establish that the binary weights learned better.

## Build receipts

Parent and new default/explicit PLAIN run (Torch 2.15.0+cpu, one thread,
seed 101, dim 64, batch 256, 4 steps, held_n 8, eval_every 2,
full 1,000-pair marker probe, state_digest=True):
`b886ec2283b87a8099b7b406e6893a56c749bbbfb85feef5f725b0ccc3b7e0cd`
for all three; all record fields except wall time were equal.

The harness has no finite epoch abstraction; its training data are freshly
sampled per step. One-batch/one-update smoke, CONSTANT locked profile,
seed 101, standard full held/marker exams: see
[`receipts/constant_bench_smoke.json`](receipts/constant_bench_smoke.json).
One update is a functionality check, not evidence of efficacy.
