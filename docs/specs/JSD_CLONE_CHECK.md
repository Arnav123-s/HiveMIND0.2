# JSD Clone-Check Spec

**Script:** `scripts/jsd_clone_check.py`  
**Notebook:** `colab/jsd_clone_check.ipynb`  
**Tests:** `tests/test_jsd_clone_check.py`

## Purpose

Before building cell-fusion machinery (SVD resonance, engram merging, etc.), verify that the four
g81 role cells (sources / code / data / words) are genuinely differentiated and not near-clones of
one another.  Near-clones waste compute on fusion and can mask training bugs.

## What is measured

For each of the 4 cells, teacher-forced next-token distributions are collected on 20 held-out prompts
(2 per held-out kind, never seen during training).  At every token position in every prompt, the cell
produces a distribution over the full vocabulary.  For each of the 6 pairwise combinations (C(4,2))
the Jensen-Shannon divergence (JSD) in bits is computed at every position and aggregated into:

| Statistic | Meaning |
| :--- | :--- |
| **median JSD (bits)** | Typical divergence across all prompt positions |
| **p90 JSD (bits)** | Divergence at the 90th percentile position |
| **argmax disagreement rate** | Fraction of positions where the two cells' top-1 predicted tokens differ |

**Headline:** mean of per-pair medians.

## Verdict

| headline\_median\_jsd\_bits | All pair medians | Verdict |
| :--- | :--- | :--- |
| < 0.02 | all < 0.02 | **CLONES** — stop, investigate why cells are identical |
| any ≥ 0.02 | — | **DIFFERENTIATED** — cells are behaviorally distinct |

The threshold 0.02 bits = 2% of the theoretical maximum (1 bit).  Numerical noise from float quantization
is typically < 0.001 bits; a genuinely differentiated LoRA on an 8B model produces 0.05–0.5 bits.

## Frozen cells and prompts

| Item | Value |
| :--- | :--- |
| Generation | g81 |
| DNA | t80 (Ternary-Bonsai-8B, `prism-ml/Ternary-Bonsai-8B-gguf`) |
| Store repo | `asrinna118/hivemind-cells` |
| Store revision | `71f3b5baad9042e785bca254e0190cbebb7de60f` |
| Cells | g81sources, g81code, g81data, g81words (primary cells only, no "2" variants) |
| Prompts | `exam.held_exam(per=2)` → 20 tasks (2 × 10 held-out kinds) |
| n\_probs | 1024 (top-1024 token probabilities per position) |

Cell SHA-256 (from `manifests/r1-files.json`):

| Cell | SHA-256 |
| :--- | :--- |
| g81sources | `2f580c35151d7bcaa69295c8779fca1a7d69612fac56f6d6350a4735945d4f4c` |
| g81code    | `21522c7a75bc71cb344c5905941e610d89b705dfa0c8ef760371746a08b9524b` |
| g81data    | `b61a50caa0fb0864989824efb52594de793945dd9a04f7f19a01769407692f44` |
| g81words   | `6aa18ea5dc23d562e5acf954532c5ec671c522e44783e05b3bb7dfb329d7a041` |

## Measurement method

Teacher-forced inference via `ik_llama.cpp /completion` (pin `7aa7e014`):

```json
{
  "prompt":        "<task order text>",
  "n_predict":     1,
  "n_probs":       1024,
  "echo":          true,
  "cache_prompt":  false,
  "temperature":   0.0
}
```

The server returns `completion_probabilities`: one entry per prompt token + one generated token.
Position 0 (BOS, no context) and the final generated token are discarded; positions 1..N-1 are used.

For each retained position:
- The entry's `probs` array gives `[{tok_str, prob}, ...]` for the top-1024 tokens.
- Remaining probability mass (`1 - sum(probs)`) is modelled as a single pseudo-token "other".

**JSD formula** (bits, using log base 2):

```
M = 0.5 * (P_A + P_B)              (mixture, token by token)
JSD(P_A, P_B) = 0.5 * KL(P_A || M) + 0.5 * KL(P_B || M)
              = H(M) - 0.5 * (H(P_A) + H(P_B))
```

where H is entropy in bits.  Range: [0, 1].  JSD = 0 means identical distributions.

## Fail-closed rules

1. **Integrity check first**: exam uses only held-out kinds; body.json is g81; store revision matches.
2. **SHA-256 every downloaded file**: mismatch → SystemExit (never silently use a wrong file).
3. **No measurement without cells**: missing adapter → RuntimeError from team.ternary.up().
4. **Never score an infrastructure failure as JSD=0**: server errors raise, not return zeros.
5. **`--dry-run`**: runs integrity + download only, no server started, no measurement.

## AGENTS.md constraints respected

- **Never `-fa` / `--flash-attn`** on pin `7aa7e014` (silently disables all LoRAs).
- **`cache_prompt=False`** on every request (required after adapter switch, AGENTS.md #2854).
- One server for all 4 cells; adapters switched via `/lora-adapters` without restart.

## Output files

```
results/jsd_clone_check/
    results.json   per-pair statistics, verdict, cell SHAs
    report.md      human-readable table + verdict
```

## How to run (Colab)

See `colab/jsd_clone_check.ipynb`.  Prerequisites:

1. `HF_TOKEN` secret set in Colab (read access to `asrinna118/hivemind-cells`)
2. Cell 1: install + build ternary runtime (~25 min on 4-core CPU)
3. Cell 2: download t80 base model + run measurement (~30–60 min depending on prompt lengths)

Alternatively from a local machine with the runtime already built:

```bash
HF_TOKEN=... python scripts/jsd_clone_check.py
```
