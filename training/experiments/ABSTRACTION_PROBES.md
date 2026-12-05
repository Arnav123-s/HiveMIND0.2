# Abstraction Gate-0 probes (2026-12-05)

Opt-in harness only; no changes to the existing micro-lab trainer or generation
path. Run on CPU from the repository root:

```sh
python -m training.experiments.abstraction_probes --stage a
python -m training.experiments.abstraction_probes --stage b
python -m pytest -q tests/test_abstraction_probes.py
```

Both probes use one paired seed (0), identical split and minibatch order for
both arms, bias-free QLinear layers, batch size 64, and one CPU thread. Binary
uses the repository's unmodified default BiVote (Route A learned alpha/beta,
default evidence schedule); float uses Adam (lr 0.001, no weight decay).
Numbers count matrix weights, not the additional two learned scalars per
binary row.

## A — Rules vs memorisation

The 29 input bits are 3 opcode bits, 5 bits per operand, and 16 randomly
assigned unique tag bits. There are exactly 4,096 distinct rule keys, of which
2,048 are genuine training rules, 512 wrong-label training exceptions, 512
validation and 1,024 test. Every exception's label is chosen uniformly among
the 63 wrong six-bit answers. An additional 512 trivia rows use reserved opcode
4 and independently uniformly drawn six-bit labels, so no ALU rule applies.
The trivia marker discloses the task type, not the answer. All tags are sampled
without replacement; no duplicate rule keys or tags across splits.

The MLP is 29 -> 192 -> 192 -> 6, with ReLU hidden activations, 43,584 matrix
weights and six BCE-with-logits targets. Train the 3,072 training rows for
exactly 100 epochs (4,800 updates) per twin; no validation-based tuning or
early stopping. Score a row correct only when all six bits agree with the
label (threshold logit > 0). R is test accuracy; M_exc is *training* accuracy
on the planted wrong labels, not accuracy on their true ALU answers.
Kill when R_bin < .65 OR M_exc,bin >= .85 * M_exc,float.

## B — Deliberation ceiling

The input is three 25-bit planes (wall mask, start position, goal position).
Uniformly sampled wall density in [.15,.45], random distinct open endpoints,
orthogonal BFS shortest path in number of moves (no wrap); accept only lengths
5..14. Stratify equally across all ten lengths: 1,000 train, 200 validation,
500 test, with no duplicate maze/endpoints keys, including reversed endpoints.
Validation rows are not used for training or model selection. The output has
16 classes (0..15); unreachable mazes and the six out-of-band classes are
excluded from the hard-band sample.

A tied 245 -> 170 recurrent layer sees the unchanged input concatenated with a
170-bit state, zero at tick 0. A shared 170 -> 16 readout gives 44,370 matrix
weights total. Train 20 epochs (320 updates) per twin with equal cross-entropy
supervision at ticks 1 through 8. The float twin uses sigmoid recurrent
activations; binary uses hard threshold activations.

The binary **forward recurrence** is strictly Boolean state/weights and
integer accumulation/comparison, rather than float tensors rounded to 0 or 1.
For W = alpha * B + beta and input bits z, compute a per-row integer cutoff
table outside the loop: Wz > 0 iff Bz >= floor(-beta/alpha * sum(z)) + 1.
Each tick uses Boolean input and state, int32 dot products, integer popcount
and cutoff lookup, and Boolean comparison. Neither the float effective
weights nor the readout logits enter the recurrent forward. After the whole
trajectory is computed, the readout receives a float view; reverse-mode
training uses a clipped straight-through derivative in a separate backward
unroll, with shared gradients accumulated for BiVote. Boolean tensors hold
one-bit values (not physically bit-packed); integer accumulators are transient.
A dispatch-level test rejects any float tensor in the forward recurrence.

Test the same binary weights at ticks 1, 16, and 32; compare with the float
twin at tick 1. No extra training, reinitialization or test-time weight update.
Kill when Acc_bin(32) <= Acc_flt(1) + .02 OR
Acc_bin(16) - Acc_bin(1) < .10.

## Smoke (seed 0, Torch 2.15.0+cpu)

Both CLI runs completed on the prescribed Stage A protocol and the Stage B
protocol above.

| Arm | R (test) | M_exc (train exceptions) | Validation |
|---|---:|---:|---:|
| Binary | 103/1024 = .100586 | 8/512 = .015625 | 47/512 = .091797 |
| Float | 278/1024 = .271484 | 508/512 = .992188 | 132/512 = .257813 |

**A: KILL** (R_bin < .65; the exception criterion did not kill).

| Arm | K=1 | K=16 | K=32 |
|---|---:|---:|---:|
| Binary | 85/500 = .170 | 91/500 = .182 | 88/500 = .176 |
| Float | 91/500 = .182 | — | — |

**B: KILL** (both predicates: .176 <= .202 and .012 < .10).

## Disclaimer

- Assumptions: the sixth output bit is part of a six-bit exact-match answer,
  "unseen rule" means an unseen operator/operand triple, and the otherwise
  unspecified third opcode bit enables an explicit no-rule trivia type.
  Batch size, optimizer LR, initialization, activations, maze generation,
  split sizes and Stage B epoch count are fixed protocol choices, not
  optimized hyperparameters. One-bit means values in {0,1}; float training
  gradients and output logits are outside the forward recurrence.
- Rejected alternatives: repeated semantic keys with new tags would leak
  rules; wrong labels that could accidentally equal truth are not exceptions;
  random-label examples under valid ALU opcodes would contaminate D_rule.
  Float activation tensors or floating effective-weight matmuls inside the
  recurrent forward violate Stage B. Untied recurrent weights, early stopping,
  K-specific training and replacing BiVote with an STE-Adam master would
  change the claims under test.
- What could be wrong: the small training budget and optimizer timescales may
  disadvantage BiVote; one seed and a particular task encoding may be
  unrepresentative. Balanced maze length classes alter the natural length
  distribution. The hard threshold plus surrogate gradient may be difficult to
  optimize. Low memorisation can just indicate underfitting. Integer CPU
  operations and Boolean tensor storage do not establish hardware throughput
  or real one-bit storage savings.
- What would change the approach: evidence of split leakage, an incorrect
  independent BFS/ALU oracle, a float tensor inside the binary recurrence,
  mismatch of the integer threshold calculation, or unequal train/test
  protocols would invalidate these runs. A future explicitly authorised
  multi-seed, budget-matched study could separate trainer convergence from
  inductive bias; it is not licensed by these KILLs. Passing a gate would
  only license the full experiment, not prove either claim.
