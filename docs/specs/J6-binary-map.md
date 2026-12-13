# J6: g81 weight-distribution audit, Part 1 (the map) of SPEC-BIN-ADAPTER-SEARCH-G81-v1.0 (frozen spec)

**Objective:** map where the g81 body already lives near-binary, to aim a binary-adapter search. For every site, compute tri-state occupancy, sign purity, projection distortion and edit size, plus each cell's Pattern A / B classification as a computed fact.
**Non-Goals:** no training, no conversion, no modification of any stored file; no cell-leverage zero-out ablation (it needs the eval harness).
**Fake-Success:** fractions computed on a sample instead of the full tensors, or the base model's state fractions presented as the adapters'.

## Sources (pinned, checked)
- **Adapters:** every g81 adapter in the store `asrinna118/hivemind-cells` at revision `71f3b5baad9042e785bca254e0190cbebb7de60f`, each `.safetensors` (and the `.gguf` its α is read from) SHA-256-checked against `manifests/r1-files.json`. These are the 8 cells (`g81code`, `g81code2`, `g81data`, `g81data2`, `g81sources`, `g81sources2`, `g81words`, `g81words2`) and the trunk edit `g81trunk`.
- **The DNA** `prism-ml/Ternary-Bonsai-8B-unpacked` at revision `ac20f03fc62e872399218b659c8e949dfca05769`, the revision the R2 probe recorded. Each file's SHA-256 is checked against Hugging Face's own LFS hash at that revision.

## Sites and views (every row names its view; base and adapter fractions never mix)
| view | what | sites | states |
|---|---|---|---|
| `W0` | the DNA's frozen weights (the amendment's "trunk") | all 36 layers × 7 projections | **exact stored**: 0 where the stored value is 0, else its sign |
| `A`, `B` | an adapter's LoRA factors | each adapter's layers (22–35) × 7 projections | AbsMean threshold γ = ½·mean(\|X\|) |
| `dW` | the effective edit ΔW = (α/r)·B·A | the same | AbsMean threshold γ = ½·mean(\|X\|) |

"Organ" is the projection: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`. Every metric is computed on the **full** tensor (each row records n = numel). Blocks are 128 consecutive elements of the row-major flattened tensor. For `B` (out × r, r = 16 or 32) a block spans several rows.

## Columns (`g81_binary_map.csv`)
- **Occupancy:** `n`, `n_minus`, `n_zero`, `n_plus`, `f_-1`, `f_0`, `f_+1`, `state_method`, `gamma`.
- **Sign purity:** `psign_mean` and `psign_frac_ge_080`. P_sign per block = max(n₊, n₋)/(n₊ + n₋) over its non-zero states; blocks with none are left out.
- **Projection distortion:** `cos_tern`, `cos_aff01`, `cos_pure01`, `dcos_aff` = cos_tern − cos_aff01, `dcos_pure` = cos_tern − cos_pure01. Each is the cosine of X against its **optimal** projection, with an independent scale (and offset for aff01) per block, computed exactly:
  - **tern:** values in s·{−1, 0, +1}; the best support is the top-k by \|x\|.
  - **aff01:** values a + s·{0, 1}, a 2-level fit; the best split is contiguous in sorted order.
  - **pure01:** values s·{0, 1} with s of either sign; the best support is the top-k of x or of −x.
- **Edit size (`dW` rows):** `rel_edit_norm` = ‖ΔW‖_F / ‖W0‖_F at the same site; `sign_oppose_frac` = of W0's non-zero entries, the fraction where ΔW ≠ 0 and sign(ΔW) = −sign(W0).

## Classification (per adapter, per view; computed facts, not recommendations)
Site values are averaged weighted by n.
- **Pattern A (affine candidate):** f₀ ≤ 0.18, P_sign ∈ [0.50, 0.70], Δcos_aff ≤ 0.04.
- **Pattern B (rank-signed pure candidate):** f₀ ≥ 0.45, P_sign ≥ 0.80, Δcos_pure ≤ 0.05.
- **Pattern C ("uniform tri-modal kill pattern"):** **not computed.** The brief gives no numeric rule for it, and the spec's text is not in this repo or this session. It is reported as such, not invented.

## Re-running
`python3 scripts/binary_map.py --gen gNN` audits any generation's adapters found in `manifests/r1-files.json`.

**Where and how long:** Colab or Kaggle CPU, using `colab/binary_map.ipynb`, with a read `HF_TOKEN` from Secrets. Measured here on 4 CPUs: about 0.08 s per million values. For g81 that is about 7.0 B values in the DNA (about 10 min) and about 24 B in the 9 edits (about 35 min), plus the 16.4 GB DNA download. Outputs go to `runs/binary_map/<gen>/` (not tracked); the owner files the finished table.

**Sanity check built in:** the DNA is ternary per group-128 (`training/ternary_base.py`), so `W0` should read `cos_tern` ≈ 1. If it does not, the stored zeros or the blocks are not what this audit assumes, and the W0 fractions should not be trusted.

## Assumptions (flagged, not decided)
- The brief says "4 g81 cells". The body holds 8 g81 cells plus the `g81trunk` edit, and all 9 are audited. Their rows are separable by `adapter`.
- "Trunk" in the amendment is read as W0, the DNA's frozen weights. The `g81trunk` LoRA edit is measured as one more adapter.
- `sign_oppose_frac` compares the raw sign of ΔW (not its AbsMean state) with W0's exact sign.
- For `B`, a 128-block spans several rows (r = 16 or 32), because blocks follow row-major order as for every other view.
