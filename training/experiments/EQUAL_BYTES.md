# Binary equal-bytes runner (draft reconstruction)

This standalone experiment does not touch the HiveMIND generation path. The pasted report is a results/configuration summary, not the original implementation. The repository default branch lacks the original micro-task generators, exact decoder definition, BiVote/NS/PWM update equations, ternary and STE implementations, and FineWeb-Edu download cell/held-tail size. Consequently **this is an exploratory reconstruction, not a validated reproduction**. The command requires an explicit opt-in and must not be used to claim a replication or compare to the parked 1.8573 BPB until those details are recovered.

## Micro check before scale

From the repository root, with PyTorch installed:

```sh
python training/experiments/run_binary.py --smoke --allow-reconstruction --out smoke.jsonl
```

Defaults: dim 64, 3 layers, 4 heads, context ceiling 48, batch 256, 500 updates per task, held 256, init seed 1234, train seed 555+task index, held seed 9000+task index. Teacher-forced loss is on answer (including newline) bytes only; exact match greedily generates without padding in prompt-length buckets, stopping at newline or context limit. Expected published targets (not measured by this runner):

| Task | EM | Probe loss |
|---|---:|---:|
| add | .055 | 1.381 |
| sub | .094 | 1.371 |
| mul | .160 | 1.217 |
| logic | .551 | .284 |
| copyrev | .051 | 1.610 |

Use `--arm all` for the three trainer arms. Use `--steps 1 --batch 8` only for a wiring diagnostic, not a reproduction. Do not scale based on this diagnostic.

## Full scale (after protocol is recovered and smoke matches)

Supply the **original** FineWeb-Edu byte stream as a single raw binary file and the original held-tail length in bytes; the runner does not download, tokenize, or silently choose a different split. Set DATA and HELD_BYTES accordingly. The same immutable corpus and seeds must be used for every run.

```sh
for DIM in 768 1088; do
  python training/experiments/run_binary.py --allow-reconstruction --arm bivote --dim "$DIM" --layers 12 --batch 12 --minutes 80 --data "$DATA" --held-bytes "$HELD_BYTES" --out "bin${DIM}.jsonl"
done
# Equal-step controls (choose N beforehand, or use a common observed step count).
for DIM in 768 1088; do
  python training/experiments/run_binary.py --allow-reconstruction --arm all --dim "$DIM" --layers 12 --batch 12 --steps "$N" --data "$DATA" --held-bytes "$HELD_BYTES" --out "matched${DIM}.jsonl"
done
```

The equal-bytes comparison is **binary 1088 vs ternary 768**, with binary 768 vs ternary 768 for equal params and additional STE references. Equal-step and equal-wall-clock protocols are distinct; use individual `--arm ternary` / `--arm ste` timed runs for the latter. Defaults are context 512 and 8 heads (head count unspecified by the pasted full-scale spec). All same-width arms draw the same underlying initialization before quantization and sample the same byte windows at equal steps. Held probe windows use a reset RNG independent of training. The exact original sampling protocol remains unknown.

The reconstructed decoder has pre-LayerNorm, rotary causal attention, 4x GELU FFN and untied byte embedding/head. Linear counts match the specified 84,934,656 and 170,459,136; total counts do not necessarily match the supplied 85,645,824 and 171,466,624 because the original remaining tensor layout is unknown. Logical packed linear sizes are 10,616,832 and 21,307,392 bytes; ternary 768 is 21,233,664 bytes. The implementation stores unpacked uint8 bits and int8 counters, and materializes effective floating weights for PyTorch matmuls. **1.125 bytes/weight is the theoretical packed bit+counter state, not measured resident memory.** GPU/T4 fit and speed are unverified.

Provisional algorithm choices: He bipolar sign init, learned per-row alpha/beta with separate AdamW groups (1e-3 shared / 3e-4 alpha-beta), Muon polynomial with three Newton-Schulz iterations, RMS-normalized signed evidence with stochastic rounding, one-sided counter decay and opposite-bit preview (tau 64, gamma .95); ternary uses a direct signed counter, STE uses FP masters with binary forward projection. Exact vote gain, counter decay rounding, hysteresis/reset rules, STE quantizer, ternary scaling and task templates were not supplied. Route D is rejected rather than emulated.

Results are append-only JSONL, flushed and fsynced after every interval and at completion. Each row names arm, task, dimensions, step, loss, probe loss and EM/BPB, elapsed wall seconds, and (on start) linear size and trainable parameter count. Use a fresh output path per experiment to avoid mixing runs. Timing includes training and probes after initialization. No checkpoint/resume is implied. A sudden machine loss can still lose the disk itself; place output on persistent storage for Colab.

