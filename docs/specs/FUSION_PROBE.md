# Cells-as-One Fusion Probe Spec

**Script:** `scripts/fusion_probe.py`  
**Notebook:** `colab/fusion_probe.ipynb`  
**Tests:** `tests/test_fusion_probe.py`

## Purpose

After the JSD clone-check confirms that the four g81 role cells are genuinely differentiated,
this probe answers: does fusing their outputs beat the oracle best single cell?

**Headline metric:** True Collective Emergence = S_collective_pN − S_union  (per plane)

Positive emergence means the collective outperforms what any single cell can achieve alone.
Zero or negative means fusing adds no value over picking the best cell.

## Subjects

| Item | Value |
| :--- | :--- |
| Generation | g81 |
| DNA | t80 (Ternary-Bonsai-8B, `prism-ml/Ternary-Bonsai-8B-gguf`) |
| Store repo | `asrinna118/hivemind-cells` |
| Store revision | `71f3b5baad9042e785bca254e0190cbebb7de60f` |
| Trunk | g81trunk |
| Role cells | g81sources, g81code, g81data, g81words (non-"2" variants) |

Cell SHA-256 (from `manifests/r1-files.json`):

| Cell | SHA-256 |
| :--- | :--- |
| g81trunk   | `ac8947263feb2b306ca0a3458aa15411223c00251944188e08c27e7c1e8a1175` |
| g81sources | `2f580c35151d7bcaa69295c8779fca1a7d69612fac56f6d6350a4735945d4f4c` |
| g81code    | `21522c7a75bc71cb344c5905941e610d89b705dfa0c8ef760371746a08b9524b` |
| g81data    | `b61a50caa0fb0864989824efb52594de793945dd9a04f7f19a01769407692f44` |
| g81words   | `6aa18ea5dc23d562e5acf954532c5ec671c522e44783e05b3bb7dfb329d7a041` |

## Exam sets

| Set | Builder | Tasks |
| :--- | :--- | :--- |
| body | `exam(seed=s, n=8)` for s in range(8) | 64 |
| held_out | `held_exam(per=3)` | 30 (28–30 depending on h_walk internet) |
| h_walk | `h_walk.make` with seeds `capcheck-h_walk-{0..4}` | 5 (internet required) |

All tasks filtered through `training/data/QUARANTINE.jsonl` (sha256 field).

## Arms

| Arm | Description |
| :--- | :--- |
| S_trunk | g81trunk alone, standard autoregressive decode |
| S_hive | Simplified hive protocol: trunk + 1 cell (g81code), agree on first line; else cell answer |
| S_union | Oracle: run all 4 cells independently; pass if ANY cell passes (best-achievable single cell) |
| S_collective_p1 | Plane 1: inverse-entropy-weighted logit fusion across trunk + all 4 cells |
| S_collective_p2 | Plane 2: static per-layer LoRA-delta composition (CARE-style conditional cell admission) |

## Plane 1: Token/Logit Fusion

At each decode step, all 5 members (trunk + 4 cells) each provide next-token distributions
via `ik_llama.cpp /completion` with `n_probs=N_PROBS_P1`. Distributions are fused via
**inverse-entropy weighting**:

```
w_i = 1 / H(P_i)              (inverse entropy; clamped at 1e-9)
P_fused = Σ_i (w_i / Σ_j w_j) * P_i
next_token = argmax(P_fused)
```

**Architecture note:** The design intent is "shared layers 0–21 run once, cells fork 22–35".
This is **NOT achievable** via the ik_llama.cpp HTTP API (no activation access).
This probe does 5 full forward passes per decode step instead (~5× overhead).
Stated honestly in `results.json`.

## Plane 2: Per-Layer Activation Composition

Per-layer LoRA delta Frobenius norms extracted from each cell's `.gguf` using
`training/llama_cpp_convert/gguf-py` (`GGUFReader`). Norms normalized per cell to sum-1
to form a per-layer "influence vector".

**CARE-style conditional admission:**
1. Run trunk first.
2. If trunk passes: deliver trunk answer (no cell needed).
3. If trunk fails: probe first-token entropy.
   - High entropy (> 3.0 bits): admit the cell with highest dot-product alignment to
     the layers of maximum cross-cell disagreement.
   - Low entropy: try all cells in order; take first pass.
4. If GGUF extraction fails for any cell → entire Plane 2 = **NOT_MEASURED** with named blocker.

**Architecture note:** Live per-layer activations are NOT available via the HTTP API.
The Frobenius-norm proxy is a static estimate of each cell's per-layer influence.

## Output files

```
results/fusion_probe/
    results.json   arm scores, emergence per plane, cell SHAs, store revision, ledger
```

`results.json` schema:
```json
{
  "probe": "fusion_probe",
  "generation": "g81",
  "dna": "t80",
  "trunk": "g81trunk",
  "cells": [...],
  "store_repo": "...",
  "store_revision": "...",
  "cell_shas": {...},
  "trunk_sha": "...",
  "wall_secs_total": 0,
  "exams": {
    "body": {
      "exam": "body",
      "n_tasks": 64,
      "S_trunk": 0.0,
      "S_hive": 0.0,
      "S_union": 0.0,
      "S_collective_p1": 0.0,
      "S_collective_p2": 0.0,
      "emergence_p1": 0.0,
      "emergence_p2": 0.0,
      "arms": { ... }
    },
    "held_out": { ... },
    "h_walk": { ... }
  },
  "plane_notes": { "p1": "...", "p2": "..." },
  "ledger": { ... }
}
```

A `NOT_MEASURED` result carries `"blocker": "NOT_MEASURED: <reason>"` and `"score": null`.

## Fail-closed rules

1. **Integrity check first**: exam uses only held-out kinds; store revision matches; body is g81.
2. **SHA-256 every downloaded file**: mismatch → SystemExit.
3. **Infrastructure failure = NOT_MEASURED with named blocker** — never zeros.
4. **h_walk tasks silently skipped** if `books.toscrape.com` unreachable (internet required).
5. **Plane 2 falls through to NOT_MEASURED** if GGUF extraction fails for any cell.
6. **`--dry-run`**: integrity + download only; no server started.

## AGENTS.md constraints respected

- **Never `-fa` / `--flash-attn`** on pin `7aa7e014` (silently disables all LoRAs).
- **`cache_prompt=False`** on every request (required after adapter switch, AGENTS.md #2854).
- One server for all members; adapters switched via `/lora-adapters` without restart.

## Ledger

| Item | Status |
| :--- | :--- |
| Consult `small-edit-hive-consult-2026-11-28.md` | NOT FOUND in repo or Drive; spec implemented from job description |
| Layer-split (shared 0–21, fork 22–35) | NOT IMPLEMENTED — ik_llama.cpp HTTP API does not expose per-layer activations |
| S_hive approximation | NOTED — full protocol requires 2+ member agreement (team/solo.py); probe uses trunk+1cell simplified agree rule |
| Plane 2 fallback | NOT_MEASURED with named blocker if GGUF extraction fails |
| g81trunk SHA | Confirmed from `manifests/r1-files.json` |

## How to run (Colab)

See `colab/fusion_probe.ipynb`. Run Job 14 (JSD clone-check) first.

Prerequisites:
1. `HF_TOKEN` secret set in Colab (read access to `asrinna118/hivemind-cells`)
2. Cell 1: install + build ternary runtime (~25 min)
3. Cell 2: download t80 base model
4. Cell 3: `--dry-run` integrity + download check
5. Cell 4: body exam only (~30–60 min, fastest verification)
6. Cell 5: full probe — all three exam sets (~2–4 h due to Plane 1 overhead)

Alternatively from a local machine with the runtime already built:

```bash
HF_TOKEN=... python scripts/fusion_probe.py
```
