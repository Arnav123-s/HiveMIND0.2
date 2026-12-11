# K15 capability portfolio for the binary byte model

**Run the previous-byte shift first.** Each first-layer query, key and value currently sees one byte. Give it two without adding weights. Require better compression and higher accuracy on unseen strings at equal training steps.

| Rank and change | Minimum bpb gain | Minimum exact-match gain | Max training time | Max forward time | Max extra peak RAM |
|---|---:|---:|---:|---:|---:|
| 1. Shift a quarter of the first attention input | 0.030 | 3 pp | 1.08× | 1.05× | 16 MiB |
| 2. Remove row calibration from binary votes | 0.020 | 2 pp | 1.10× | 1.03× | 32 MiB |
| 3. Predict a second future byte during training | 0.035 | 3 pp | 1.12× | 1.03× | 32 MiB |

The predictor must earn its extra training cost. Both quality thresholds are mandatory.

## What actually runs

Two baselines matter (`team/STATE-DIGEST.md` and `team/BOARD.md`, Drive, 11 December 2026). P3b **2.170343 bpb** (2.17034 rounded, packed SHA-256 prefix `6fe8152f`) is the CPU inference reference exported after 5,000 T4 updates. Wave 3 **1.9011 bpb** at 8,869 steps is the 85,169,664-parameter champion at `cb3909e`. Only its recipe and results survive. Use fresh paired controls.

Under `training/experiments/`, the champion [train.py](https://github.com/Arnav123-s/HiveMIND0.2/blob/cb3909eaee8dd3aee69f972aab0ebeba32c65287/training/experiments/train.py) is identical at `d2504bd`, whose [run_binary_chassis.py](https://github.com/Arnav123-s/HiveMIND0.2/blob/d2504bd18a9e3daea19390fd52615a4c3f104c80/training/experiments/run_binary_chassis.py) adds fixed steps. Both are outside `main`.

- `Tiny` has 12 width-768 pre-LayerNorm blocks, each with 12 rotary causal heads, a 4× GELU feed-forward and four `QLinear` tables. Input and output share the byte embedding. `BiVote.install` materializes `W = αB + β` by row. The 84,934,656 switches pack to 10,616,832 bytes. Training holds uint8 bits, int8 counters, floating weights and gradients. AdamW learns α, β and 235,008 shared embedding/norm values. Packed size cannot bound RAM.
- Wave 3 streamed FineWeb-Edu bytes (`SequentialBatches`, batch 12, context 512) with margin gate, fast sync and batched NS3. `chunked_margin_gated_loss` weights next-byte CE by detached margins. `BiVote.finish` uses raw gradients for α/β and three quintic Newton–Schulz steps, row RMS normalization and clipping for votes. The margin scale adjusts both leak (base γ = 0.98) and vote size (η from 12 toward 1.5, plus a layer governor). Stochastic rounding precedes flips at ±64 and reset to ±32. Evaluation uses plain CE divided by ln 2. Fixed steps decouple annealing from throughput.

## Ranked changes

### 1. Let attention see adjacent bytes together

Select only block zero in `Tiny.hidden`. In `Block.forward` before `qkv` (line 100), form `z = ln1(x)`. Replace the first d/4 channels at t with those of z at t−1, zero at each row start. Keep the other channels, residual, RoPE and mask unchanged. Keys can now encode adjacent pairs for compression and ordered copying. Losing current-byte features could hurt reversals.

At decode, retain the original slice per stream (768 bytes at width 768, FP32). Reset on context rebuild. Apply before projection in `bench/cpu/p3_engine.py::P3Model._forward` at `0f5f174` or `engine.cpp` at `9b43f4f` in both `forward_sequence` and `forward_step`. The delay needs no content lookup or learned link.

### 2. Separate switch votes from scale updates

α and β already move both weight levels. Voting twice on the same signal may disrupt learned associations. In `BiVote.finish` (lines 311–333), preserve `α.grad = sum(gB)` and `β.grad = sum(g)` for raw weight gradient g. For each bit class b subtract its row mean `sum(g[B==b]) / max(count_b,1)` from that class. Use the residual as input to `ns3` or the stack entering `ns3_batched`. Keep subsequent rules fixed. No extra persistent state or decode work.

This removes the span of 1 and B at NS3 input only. Every example contributes and every eligible crossing commits. Rank second because normalization could amplify tiny residuals. Track residual energy and flips by layer.

### 3. Train a disposable two-step predictor

Refactor `chunked_margin_gated_loss` (lines 164–193) to reuse its single `Tiny.hidden` result h. At t = 0, 4, 8, … with t+2 inside the row, add 0.2 times mean ordinary CE predicting byte t+2 from `F.linear(aux(h_t), tok.weight.detach())`. The auxiliary d×d `QLinear` adds 4,096 switches at d=64. Only h carries its gradient into the trunk. Two-byte supervision may teach the trunk to anticipate suffixes earlier. Conflicting targets make this the riskiest bet.

In the runner replace `trainer.step` with both trainers' `begin`, one joint backward, then both `finish(done=...)`. Use separate BiVote and initialization RNGs seeded s+10000 for the auxiliary table. Keep margin compensation on the primary trainer only. Save auxiliary state for text resumption and omit it for task adaptation, export and `eval_bpb`. Only observed bytes supervise this head.

## Exclusions and live controls

All three respect `team/LEDGER.md`, `results/revival/r1-full-ledger.md` and Rulings 24, 32 and 34 in `team/BOARD-lab-live.md`.

| Prior work | Why all three stay outside it |
|---|---|
| R24 Move 2, R34 #1–2, #4–6 | No sparse bank (K8 late coverage 0.0497% vs 16.5%), guarded addition, link switches, CMEM max calibration, PB-WGC witnesses or ATJ-OS jumps. |
| #3 and #10 | Direct byte likelihood throughout. No JEPA picture matching, EBCN tables, oracle corrections or frozen single-flip selection. R31 reopened switch storage only at width 64 over three updates (95.83% recovery). |
| R32 #7, R34 #8–9, #13 | RawGate's paired SD was 2.718 pp against a 1.8 pp ceiling. No raw-sign veto, RGB steering, confident-example write suppression or learned residual multipliers. All retain the primary margin loss. |
| #11–12, #14–15 | One decoder, unchanged switch placement and lifetime. No collective self-read, probation, retirement, static hive, overlap or escalation. Every table votes every step with full-table NS3, without rotating windows or subspace tiling. |

K9's micro replay retained 97.9–100% versus 2–6%. The digest records K11b promotion as pending and K13 lock as in flight. Isolate each change with replay and locking off. All three accept replay batches, keep weights trainable and bound persistent state independent of session count.

## Paired CPU screen

**Five pairs per candidate**, seeds 101, 202, 303, 404, 505. Alternate order, control first on seed 101. Run each arm in a fresh process on the same pinned core, one Torch thread, deterministic FP32, no GPU. Copy initial model, bits, counters, optimizer, governors and RNG states within each pair. Seed Torch and BiVote explicitly with s. Record batch hashes. Call `d2504bd` functions directly with one flag per experiment. Its CLI assumes a 2 MB held tail.

1. **Learn text.** Use `Tiny(3,64)`, four heads, context 64, batch 16, rotary, `fast_sync`, `fast_ns3`, margin gate and locked BiVote. Use `k13/data.py::verified_data` at `a892d07` for raw A (Emma) then B (Persuasion). For each, start `SequentialBatches` at 0, end 408005 exclusive, 384 updates (393,216 targets). Reset context at the seam, carry all training state. Set `done=i/768` from i=0. Score A after A and both texts after B on the first 256 disjoint 65-byte rows starting at 408005 in each reserve. Score all 64 targets without updates. Exclude D.
2. **Learn a task.** Continue from B for 512 `micro_lab.make_batch("copyrev", rng, 64)` updates with answer-only masks and the same margin loss. Restart only the schedule at `i/512`. Use `random.Random(s+20000)`. Reserve `micro_lab.held_set("copyrev", 2048)` first. Wrap training `gen_example` to redraw any payload `prompt[2:]` held under either operation. Report greedy `exact_match` on copy (1,000) and reverse (1,048) and their unweighted mean. General reasoning remains untested.
3. **Charge costs.** Divide treatment by control wall time summed across seeds, separately for text and task (include batch preparation, setup and updates). Likewise time 200 no-grad forwards on the first B test input (1×64) after 20 warmups at B-end. Enforce the table's peak increment per pair via Linux `ru_maxrss × 1024` bytes (single process). Each arm must finish within 180 seconds including probes, with peak <10 GB (decimal) and zero swap.

**Decide once.** Per seed, B gain is control minus treatment bpb after B. Task gain is treatment minus control macro score in percentage points (pp). For A, bound both the final penalty (treatment minus control bpb after B) and excess forgetting (same penalty minus the penalty at A-end). Use one-sided 95% limits `mean ± 2.132 × sample_SD / √5` per statistic.

- **PASS** when both gain lower limits meet the row minima, both A upper limits are ≤0.020 bpb, neither task component loses >1 pp on average and all costs fit.
- **KILL this configuration** if either gain upper limit falls below its minimum, either A lower limit exceeds 0.020, a component loses >1 pp on average, or a verified treatment cost breaches its cap.
- **INCONCLUSIVE** for other outcomes. Incomplete pairs, broken controls, leakage or nonfinite scores invalidate quality claims. Never substitute seeds or select the best checkpoint. A pass warrants replication with plain replay and a larger raw stream before adoption.

## Executable preflight

Run from the repository root with Bash, Python, NumPy and CPU PyTorch. The block fetches missing refs and checks Gutenberg (optional local ZIP via `K13_ARCHIVE`). Abort on failure. Before scoring a build, also require the switch-off path to match stock bits, counters, scales, optimizer and logits exactly through 30 same-host updates and a save/reload at step 15.

```bash
set -euo pipefail
git cat-file -e d2504bd^{commit} 2>/dev/null || git fetch --no-tags origin codex/chassis-steps-mode
git cat-file -e a892d07^{commit} 2>/dev/null || git fetch --no-tags origin core/k13-switch-retention
d=$(mktemp -d)
git archive d2504bd training/experiments/{train,micro_lab}.py | tar -xC "$d"
git archive a892d07 training/experiments/{k13,core_k11_corpus_manifest.json} | tar -xC "$d"
PYTHONPATH="$d/training/experiments" python - <<'PY'
import os, urllib.request, numpy as np, torch as t
import torch.nn.functional as F
import train as C, micro_lab as lab
from k13 import config, verified_data
if not __debug__:
    raise RuntimeError("enable assertions")
t.set_num_threads(1)
t.set_num_interop_threads(1)
t.use_deterministic_algorithms(True)
C.CTX = 64
held = lab.held_set("copyrev",2048)
assert len({p[2:] for p,_ in held}) == 2048
assert sum(p.startswith("C:") for p,_ in held) == 1000
path = os.getenv("K13_ARCHIVE") or urllib.request.urlretrieve(config.ARCHIVE_URL)[0]
for raw in verified_data(archive=path).streams.values():
    u = np.frombuffer(raw, np.uint8)
    stream = C.SequentialBatches(u, 408005, 16, 64)
    for _ in range(384):
        w = stream.next()
    assert stream.passes == 0 and stream.pos == 393216 < 408005
    assert u[408005:408005+256*65].size == 256*65
x, y = w[:, :-1], w[:, 1:]
def start():
    t.manual_seed(101)
    m = C.Tiny(3, 64)
    return m, C.BiVote(m, seed=101, fast_sync=True, fast_ns3=True)
def step(m, tr):
    loss, _, tr.margin_scale = C.chunked_margin_gated_loss(m, x, y)
    assert loss.isfinite()
    tr.step(loss)
    return t.cat([z.detach().flatten() for z in [*tr.bits, *tr.evid, *tr.alpha,
                  *tr.beta, *m.parameters()]])
control = step(*start())
assert t.equal(control, step(*start()))

# 1. Shift, cache parity and causality
def shift(z):
    a, b = z.split([16,48], -1)
    return t.cat([F.pad(a[:,:-1], (0,0,1,0)), b], -1)
m, tr = start()
z = m.blocks[0].ln1(m.tok(x))
q = shift(z)
assert not q[:,0,:16].any() and t.equal(q[:,1:,:16], z[:,:-1,:16])
assert t.equal(q[:,:,16:], z[:,:,16:])
prev = t.zeros_like(z[:,0,:16])
for i in range(64):
    assert t.equal(q[:,i], t.cat([prev, z[:,i,16:]], -1))
    prev = z[:,i,:16]
plain = m(x)
m.blocks[0].qkv.register_forward_pre_hook(lambda _, args: (shift(args[0]),))
p = m(x)
f = x.clone()
f[:,32:] ^= 1
assert not t.equal(plain, p)
t.testing.assert_close(p[:,:32], m(f)[:,:32], rtol=0, atol=1e-6)
assert step(m,tr).isfinite().all()

# 2. Projection and raw gradients
def residual(g, b):
    def mean(mask):
        return (g*mask).sum(-1,True) / mask.sum(-1,True).clamp_min(1)
    return g - (b*mean(b) + (1-b)*mean(1-b))
b = t.tensor([[0.,0,1,1], [1.,1,1,1], [0.,0,0,0]])
g = t.arange(12.).view_as(b)
r = residual(g,b)
assert r.any() and t.equal(r, residual(g+3+7*b,b))
assert not residual(3+7*b,b).any()
for mask in (b, 1-b):
    assert not (r*mask).sum(1).any()
assert C.ns3_batched(r[None]).isfinite().all()
m, tr = start()
old = C.ns3_batched
def projected(gs, n):
    bits = t.stack([w for w in tr.bits if w.shape == gs.shape[1:]])
    return old(residual(gs, bits.float()), n)
C.ns3_batched = projected
initial = tr.bits[0].clone()
result = step(m,tr)
C.ns3_batched = old
assert result.isfinite().all() and not t.equal(control, result)
grad = tr.layers[0].weight.grad
assert t.equal(tr.alpha[0].grad, (grad*initial).sum(1))
assert t.equal(tr.beta[0].grad, grad.sum(1))

# 3. Auxiliary alignment, gradients and RNG
class Aux(C.QLinear):
    def qlinears(self):
        return [self]
m, tr = start()
with t.random.fork_rng(devices=[]):
    t.manual_seed(10101)
    a = Aux(64,64)
at = C.BiVote(a, seed=10101)
tr.begin()
at.begin()
h = m.hidden(x)
m.hidden = lambda _: h
loss, _, tr.margin_scale = C.chunked_margin_gated_loss(m,x,y)
del m.hidden
rng = tr.rng.get_state()
before = at.evid[0].clone()
z = F.linear(a(h[:,:-1:4]), m.tok.weight.detach())
target = y[:,1::4]
assert z.shape[:2] == (16,16) and t.equal(target, w[:,2::4])
extra = .2*F.cross_entropy(z.flatten(0,1), target.flatten())
dh, = t.autograd.grad(extra,h,retain_graph=True)
assert dh.isfinite().all() and dh.abs().sum() > 0
(loss+extra).backward()
at.finish()
assert t.equal(rng,tr.rng.get_state())
assert not t.equal(at.evid[0], before) and at.evid[0].dtype == t.int8
tr.finish()
assert m(x).isfinite().all()
print("K15 preflight passed")
PY
```

**Feasibility only.** On one EPYC 9V74 thread, Torch 2.15.0+cpu, seed 977, four cyclic orders of eight warmups plus 32 timed Emma updates gave 33.94 ms/step stock and 34.53, 34.73, 34.77 ms for ranks 1–3. Combined process peak was 324,399,104 bytes. A separate stock run took 26.87 s through both texts. Paired quality and full-width costs remain unmeasured.

Three historical golden checks differed here. Against the original trainers (`05f8ea9`, `e3c9683`) on this same CPU, parameters, bits, counters and scales matched exactly at every tested step.
