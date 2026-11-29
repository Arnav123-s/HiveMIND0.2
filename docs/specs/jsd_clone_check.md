# JSD clone check

Do the four g81 role cells assign similar next-token probabilities when they start answering the same task? This probe compares the cells at every token of 20 fixed answer prefixes. The headline is the median of six pair medians in **bits**. A build or unit test supplies no measurement verdict.

## Subjects and weights

`cells/body.json` records generation 81 of `t80`, with two g81 siblings per role. The probe calls `training.lineage.members(..., few=True, steps={})` and keeps the four role members. The lineage rule prefers the latest generation, then the most studied steps, then the lexicographically first name. The registry supplies no studied-step counts. Freezing that input to `{}` gives the four subjects below and makes the choice reproducible across checkouts.

| Role | Selected cell | Same-generation sibling |
| --- | --- | --- |
| sources | `g81sources` | `g81sources2` |
| code | `g81code` | `g81code2` |
| data | `g81data` | `g81data2` |
| words | `g81words` | `g81words2` |

The store is `asrinna118/hivemind-cells` at `71f3b5baad9042e785bca254e0190cbebb7de60f`. The runner verifies each of the four cell safetensors and `shared/rows.jsonl` against the SHA-256 in `manifests/r1-files.json`. The shared base and tokenizer come from `prism-ml/Ternary-Bonsai-8B-unpacked` at `ac20f03fc62e872399218b659c8e949dfca05769`. The base load checks the revision, safetensors shard set and each shard's Hub LFS SHA-256. Each cell replaces the complete set of rank-16, alpha-32 LoRA factors on seven projections of the final 14 layers. The model stays in CPU evaluation mode with dropout and KV caching disabled.

## Fixed exam panel

The sole prompt source is `training/exam.py`, function `held_exam(per=2)`. It draws indices 0 and 1 for each of ten `HARD` and `HELD_OUT` generators. Practice excludes these kinds and the lesson registry excludes their solutions. The runner checks the ordered IDs and texts against SHA-256 `b58d13e0ad68d8cdf2e71ed0840e0df2e24aced82c4da2b6b99a8f2f15358851`. The hash covers the UTF-8 IDs and texts alternating in exam order, separated by NUL bytes.

| Prompt IDs | Task generator |
| --- | --- |
| `x_h_edit_0`, `x_h_edit_1` | `training/kinds/h_edit.py` |
| `x_h_prog_queue_0`, `x_h_prog_queue_1` | `training/kinds/h_prog_queue.py` |
| `x_h_prog_wrap_0`, `x_h_prog_wrap_1` | `training/kinds/h_prog_wrap.py` |
| `x_h_quotes_0`, `x_h_quotes_1` | `training/kinds/h_quotes.py` |
| `x_h_sim_0`, `x_h_sim_1` | `training/kinds/h_sim.py` |
| `x_h_tab_dates_0`, `x_h_tab_dates_1` | `training/kinds/h_tab_dates.py` |
| `x_h_tab_topn_0`, `x_h_tab_topn_1` | `training/kinds/h_tab_topn.py` |
| `x_h_two_0`, `x_h_two_1` | `training/kinds/h_two.py` |
| `x_h_txt_ini_0`, `x_h_txt_ini_1` | `training/kinds/h_txt_ini.py` |
| `x_h_txt_redact_0`, `x_h_txt_redact_1` | `training/kinds/h_txt_redact.py` |

The training archive serves only as an exclusion check. R1 recorded 20,000 rows in this preserved archive (`docs/r1/r1-report.json`). The runner parses every row, applies the repo's key function and `training/data/QUARANTINE.jsonl`, and counts both excluded and eligible rows. A complete exam prompt embedded in any archived message or task field blocks the run, including matches on quarantined rows. A held-out kind label among the eligible rows also blocks the run. Text matching folds case and normalizes whitespace. This check covers the preserved archive. Earlier, unarchived training data and the base model's pretraining corpus are outside its scope.

## Answer positions and statistics

All four cells receive the same independent member's first-turn chat header, with short system orders dated `2026-11-25 (Wednesday)`, the task and its usual file note. The pinned tokenizer applies the generation template with thinking disabled. Each task has a handwritten beginning of a fenced Python answer in `ANSWER_PREFIXES`. These are fixed continuations for comparing distributions. Their correctness is ungraded. The probe never executes them or calls the exam's live checkers.

The runner tokenizes the header and answer separately. To score answer token *i*, it feeds the header and answer tokens preceding *i*. The final header position predicts the first answer token. Only these answer positions contribute, including tokens of the opening code fence. All four distributions at a position cover the full common vocabulary, at temperature 1.

For a pair of distributions $P,Q$ at one position, let $M=(P+Q)/2$. The runner computes $[D_{KL}(P\|M)+D_{KL}(Q\|M)]/2$ using base-2 units and float64 log probabilities. The result ranges from 0 to 1 bit. Each pair pools the individual token observations across the 20 prompts, so longer answer prefixes contribute more observations. The reported pair median uses the usual midpoint for an even count. The p90 linearly interpolates the sorted observations at zero-based index $0.90(n-1)$. Argmax disagreement is the fraction of those same positions whose top token differs. Tied logits take the first vocabulary index.

**Verdict.** The median of the six pair medians gives every pair equal weight. A headline at or below **0.0001 bits** yields `CLONES`. A larger value yields `DIFFERENTIATED`. The cutoff is a fixed operational definition of near-zero. For a single position at that cutoff, Pinsker's inequality bounds the total variation distance by $\sqrt{2\ln(2)\times 0.0001}$, about 1.18 percentage points. The median rule describes typical behavior on this panel. The six p90s and disagreement rates expose differences that a small headline can hide. The runner prints the numeric headline with the verdict and cutoff.

## Running and reading the receipt

Use a Linux CPU runtime with readable sysfs CPU topology, permission to set process/thread affinity, compatible CPU PyTorch, and the repository's tokenizer/model dependencies (`transformers`, `accelerate`, `huggingface_hub`, `safetensors`). Provide Hub read access to the cell store via `HF_TOKEN`, access to both pinned Hub revisions, enough disk for the approximately 17 GB unpacked base plus the cells and archive, and RAM for the packed 8B model, adapter factors and logits. The CPU loader uses FP32 for inference. The Colab notebook installs its dependencies using the repository's pins and uses the runtime's PyTorch. Set `CODE_REF` to the draft's head SHA to reproduce a build.

```sh
python scripts/jsd_clone_check.py --out runs/jsd_clone_check
```

The CLI chooses one allowed hardware thread per physical package/core pair and sets Linux affinity accordingly. It sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `torch.set_num_threads` to that CPU count. PyTorch interop uses one thread. The JSON records the verified PyTorch count as `threads_used`, its named `thread_setting`, the selected `cpu_ids` and `interop_threads`.

On success, `results.json` contains `status: MEASURED`, the role-to-cell mapping and registry verification, the prompt manifest (IDs, source, generator, seeds, texts, forced answers and token counts), pinned store and base revisions, store file hashes, quarantine counts and thread settings. Each of the six `pairs` carries its cell names, `token_count`, `median_jsd_bits`, `p90_jsd_bits` and `argmax_disagreement_rate`. The top-level `headline_median_jsd_bits`, `threshold_bits`, `verdict` and null `blocker` complete the receipt.

The CLI locks the output directory and writes an atomic `NOT MEASURED` receipt before each stage. A failed stage records the blocker and exits nonzero. An interrupted process leaves the most recently named stage. An incomplete receipt has an empty pair list and a null headline. If the output directory cannot be written or locked, stderr reports the blocker. The notebook also handles setup failures before the measurement process starts.
