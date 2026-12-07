# Move 1 — consensus at commit

**INCOMPLETE: 15/60 cells.**

Base: `1cf7834734cd60b312cf216fd8cc2d02f5ba8dad`. Frozen scorer reference: `3b1df6c7f1ecba47771de0b1d8e84e6b272ccf9d`.

Standard: bin-muonbivote, dim 64, steps 2,000, batch 256, gamma 0.98, tau 64, held seed 777000, 4,096 examples. Paired seeds 101, 202, 303, 404, 505 (fallback: no five-seed micro-lab set was defined).

Pilot: subtraction seed 101, first 200 steps of the **2,000-step** schedule; median 569.5, frozen integer cap **569** (floor; no retuning). A is control, B gate, C cap, D gate then cap.

| Arm | Task | Cells / 5 | EM (%) | Paired delta (points) | Wins | Committed flips | Fresh harms / sampled | Harm (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | sub | 5 | 93.74 | 0.00 | 0/5 | 2507909 | 3744/9772 | 38.31 |
| A | add | 5 | 96.10 | 0.00 | 0/5 | 2794685 | 4339/10919 | 39.74 |
| A | mul | 5 | 53.88 | 0.00 | 0/5 | 2733405 | 4282/10440 | 41.02 |
| B | sub | 0 | — | — | 0/0 | — | 0/0 | — |
| B | add | 0 | — | — | 0/0 | — | 0/0 | — |
| B | mul | 0 | — | — | 0/0 | — | 0/0 | — |
| C | sub | 0 | — | — | 0/0 | — | 0/0 | — |
| C | add | 0 | — | — | 0/0 | — | 0/0 | — |
| C | mul | 0 | — | — | 0/0 | — | 0/0 | — |
| D | sub | 0 | — | — | 0/0 | — | 0/0 | — |
| D | add | 0 | — | — | 0/0 | — | 0/0 | — |
| D | mul | 0 | — | — | 0/0 | — | 0/0 | — |

## Predeclared bars

| Arm | Sub +3 points | Sub wins ≥4/5 | Add ≥−1 point | Verdict | Total flips | Harm / sampled |
|---|---|---|---|---|---:|---:|
| A | no | no | yes | FAIL (reference) | 8035999 | 12365/31131 |
| B | — | — | — | not evaluated | — | 0/0 |
| C | — | — | — | not evaluated | — | 0/0 |
| D | — | — | — | not evaluated | — | 0/0 |

Provisional best among evaluated arms only: A; `move1-consensus-best-completed-A-sub-101.pt`. No overall winner is established.

## Instrument and reproduction

- All crossing deltas use the same pre-commit model and four independently drawn training-generator batches of 256, disjoint from the current prompt set and each other. A strict negative sum of mean answer-token CE deltas passes; zero fails and resets evidence.
- Cap ranks accepted nominations globally by absolute evidence, then layer/row/column. Budget deferrals retain counter evidence; committed flips use the original signed reset and governor.
- A separate diagnostic RNG includes each committed event with probability 1/256. An independent 256-example fresh audit batch excludes nomination/gate prompts. Actual single-bit installed-scalar CE changes are evaluated before commit; positive is harm. Totals are checked against the original cumulative flip-window telemetry.
- `python -m training.experiments.move1_consensus --scratch /path/to/scratch --device cuda` runs all 60 cells on a GPU-equipped host (training stays CPU; only the exact scorer uses CUDA). Use `--pilot` once, then `--task`, `--seed`, and/or `--arm` for separate workers sharing the frozen pilot; `--report-only` consolidates. Checkpoints are atomic every 50 steps and carry policy RNGs and observations. Resume a cell on the same scorer backend.

## Execution and verification

- Cloud CPU used because Kaggle could not be reached (`ERR_TUNNEL_CONNECTION_FAILED`) and has no configured credential. The requested 60-cell design is unchanged, but incomplete. The interrupted B/sub/101 cell reached step 1,050 (491,325 nominations, 292,712 commits, 198,613 rejections), after roughly eight hours; it is excluded from final-cell metrics. No estimated or pilot result is used to judge a bar.
- Short control check: every one of 20 post-update SHA-256 state digests was identical to base, both gate-off and with the audit observer; 11,679 commits. See `move1-consensus-inert.json`.
- Baseline full pytest: exit 2, four collection errors. With `--continue-on-collection-errors`: baseline and initial branch both 81 failed / 1,154 passed / 21 skipped / four errors, identical failure/error node IDs. Targeted micro tests: 102 passed, one pre-existing failure. Six new tests passed, including exact loss/reinstall agreement, global cap, reset, audit inertness and gated checkpoint resume. The subsequent full core implementation suite (before the Kaggle packaging additions) exited 1 with 81 failed / 1,159 passed / 21 skipped / four collection errors; the 85 failure/error IDs were again identical to baseline. The final standard pytest invocation exited 2 with the same four collection errors. See `move1-consensus-verification.json` for counts and node IDs.
- At the owner's direction, the CPU grid was stopped. No C cell finished; its partial checkpoints are deliberately excluded from this JSON. The 15 original control cell records (including every audit sample and exact-match curve) remain unchanged.
- Focused tests after the resumable runner and notebook packaging: **13 passed**. The vectorized scorer agrees with scalar exact suffix recomputation on CPU, including a standard-shape 36-candidate check (max absolute delta difference 0, all signs matched); CUDA has not been run in this environment. The Kaggle preflight compares GPU scalar and batched losses and signs before allowing training.

## Kaggle execution handoff

Notebook: `training/experiments/move1_consensus_kaggle.ipynb`. It clones this branch and runs the branch's code, never an embedded trainer. Import into Kaggle, select a GPU accelerator, turn on Internet, review the config cell, then **Save Version → Run All**. The default reuses all 15 measured A cells and the original pilot and runs the remaining 45 standard cells. Set `REUSE_MEASURED_CONTROL = False` for a fresh 60-cell paired run on one runtime; the original CPU A records remain in the archived-control JSON and in a separate field of the fresh-run results.

For durable recovery from abrupt VM death, create a private Kaggle dataset and set `PRIVATE_CHECKPOINT_DATASET` to its `owner/slug` in the notebook. Add Kaggle API secrets as instructed in the first cell. The notebook uploads a versioned archive at startup, every 60 minutes, and at controlled stop. Without this option, only saved notebook outputs can be restored; a hard kill may lose unsaved output. Set `SESSION_HOURS` below the runtime limit (default 10 hours). Resume with the same settings and GPU type: it retrieves the private dataset's latest archive, or set `RESUME_ARCHIVE` to a prior saved `move1-state.tar.gz` attached as a Kaggle input. Keep the manifest source SHA; use `PINNED_COMMIT` if the branch moves. A different runtime/source/arm-reuse mode is rejected rather than mixed.

The CUDA path computes independent candidate matrices in batched **full affected suffix** forwards, not a gradient proxy. Each group contains the unchanged baseline, checked against the scalar cached-prefix loss, and near-zero deltas fall back to the scalar exact path. The original CPU voting and shared-parameter update are unchanged. The full grid may require multiple GPU sessions; neither runtime nor GPU quota sufficiency has been verified.

Outputs: `/kaggle/working/training/reports/move1-consensus.json`, `move1-consensus.md`, `move1-consensus-cloud-control.json` and the best weights checkpoint (provisional only until the entire grid finishes). The durable resume archive is `/kaggle/working/move1-state.tar.gz`. A missing or uncompleted cell never votes on a bar.

## Disclaimer

The gate scores isolated flips at the live pre-update model, not their interactions or later drift. Fresh samples share the finite arithmetic distribution; independently seeded does not guarantee disjointness from all past/future training examples. The diagnostic is sampled, not a census. The extra exclusion changes the small-number frequency distribution, and fixed seeds are only a screen. FP32 score comparisons may differ near zero across CPU/CUDA kernels; a CUDA preflight is mandatory. The measured Cloud control may train differently from a Kaggle CPU with different PyTorch/BLAS, so rerun all four arms on one runtime if a result is near a bar. Private-dataset backups are periodic (work after the last durable snapshot can be lost). Distrust the build if gate-off state digests differ, cached and full-forward CE disagree, audited flip totals differ from the existing telemetry, or resumed runs diverge. Distrust the result if incomplete, sensitive to seed/pilot choice, or accompanied by addition regressions. No claim of a passing consensus arm is justified without all paired cells.
