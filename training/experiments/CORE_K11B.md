# K11b build summary — fixed decision lines (written before implementation)

**Governing spec:** K12 v5, with only the authorized §3.3 L-only cap correction and matching §2.4 header/arithmetic. The attack is evidence for that one fix, not permission to amend other rules. Corpus manifest is locked at `dd2fdfc4775366a6f7d9cea56849091088f2c2961c2a7bac6a8fbb51843a120a` (SHA-256).

## Preset PASS / KILL / INCONCLUSIVE (before code)

PASS only on every seed 101/202/303 with all identified observations: (G1) half of N's full-A-panel loss recovered independently at the 16-state mean, 399+, 400- and observed minimum; (G2) `Z_R - H >= q`, `K=d*M`, `H=max(Z_C,Z_N)`, `L=K-Z_N`, `J=ceil(K/100)` (at mean `J=min(J,ceil(L/2))`), **`q=max(1,min(J,L))`**. P must detect at each summary after clipping each P state at M. Both B gain lines (mean AND worst of 17 states) >=90% of N. Charged target-CPU B-stage timing and optimizer count each <=110% of N; whole-process target-CPU peak <10,000,000,000 bytes. D §2.3 passes before training, C live and B-eligible, P detects, §3.4 floors hold. No pooling or seed substitution.

KILL on a valid miss: `no protection` (identified mean G1 miss), `transient only` (mean G1 passes but identified trough G1 miss), `not A-specific` (all G1 pass, eligible G2 miss), `cost` (B mean/worst, update count, unanimous six-block timing miss, or measured hard RAM overrun). Independently report R−N failures even when comparison is unassessed/inconclusive. A measured hard resource overrun kills the arm incurred.

INCONCLUSIVE (R−C): measured D-separation/power, C liveness or C B-eligibility failure, or P unable to detect using per-state capped counts. Near the M ceiling, do not shrink the margin to K−H; if P cannot attain H+q, attribution is INCONCLUSIVE. R−N stands. Missing observations, §3.4 unidentifiability or split/missing/invalid CPU blocks are UNASSESSED, not evidence of a miss. K12 PASS blocked if any seed's required observation remains unassessed.

## Scope

No T4 run initiated by the builder. The notebook is for the owner's signed-in Colab. Source hashes, offsets, resets, locked thresholds, D separation, positive control, and three seeds remain v5. The original §5.2 receipt covers only N/R/C on seed 101. The commissioned scope extension below leaves the frozen preset, decision rules and T4 payload intact.

## CPU certification for the completed battery

Dispatch `core-k11b-cpu.yml` on `core/k11-replay-scale` with the original `selection.json` for `k11b-20261211T181554482559Z`. The reducer accepts that exact canonical SHA-256 (`c15295750a482aa050b2f7d4f6f51367beb8e74b00581b6dcf1a8f464dafffd7`) and checks the CPU binary separately. Use the updated notebook in RECONCILE mode with the original run folder ID and the new `cpu-blocks.json` file ID. No T4 rerun is needed.

The [archived selection](../../tests/data/k11b-20261211T181554482559Z/selection.json) is the exact T4 file. `data.jbytes` includes a final newline when hashing parsed JSON. Use the file directly from the repository root to avoid transcription errors in the digest fields.

```sh
gh workflow run core-k11b-cpu.yml --ref core/k11-replay-scale -F selection_json=@tests/data/k11b-20261211T181554482559Z/selection.json
```

Each seed (101, 202, 303) has six blocks in order NRCP, PCRN, RPCN, NCPR, CNPR, RPNC. Inserting P preserves the original relative orders and reverse pairs. For each arm, `seeds["202"].cost.P` (for example) records wall and memory status and peak host bytes. RECONCILE recomputes these fields from that seed's raw blocks, using its original tapes and bank hashes. Legacy receipts retain their original scope. A split remains UNASSESSED. Confirmed hard overruns remain specific to the affected seed and arm.

A complete certificate resolves resource observations only. In the archived T4 records, the mean A loss numerators `16M − Z_N` are −14,035, −15,673 and −20,883 respectively. All fall below the §3.4 floor of 5,248. Passing CPU costs therefore leave this battery UNASSESSED. A measured R cost violation can still establish a KILL.

## Implemented paths

- `K12_V5_K11B.md`: attachment v5, only §2.4 header/example units and §3.3 corrected; all text outside those two sections byte-identical. Original attachment SHA-256 `ff62bb585c02705773533941ff1effc3a7959e7ba8b0c27a150fe3469bdbe552`; corrected copy `b52eea05c752d2a31f957922238f5d41a75a55b4d0b97106b284dc5417882a53`. The old K11 preregistration, manifest and certificate are preserved.
- `core_k11b_preset.json`, `k11b/gates.py`: exact count reducer. Trace 3 is the §2.4 0.5-point tie (N=6,000, R=8,500, C=8,450, M=10,000) with eligible P, and is KILL. The attack's near-ceiling variants (including its alternative N=5,000/C=9,950/R=10,000 witness) cannot supply eligible capped P, and are INCONCLUSIVE rather than fake PASS or an ineligible G2 KILL. All locked acceptance cases are executable.
- `k11b/data.py`, `separation.py`, `preflight.py`: actual immutable archive + package XML, ALL 18 shard hashes, exact A/B/D stream and panel offsets, per-occurrence causal reread of all eight prefix labels, full raw D pool of 588,886 starts; natural repeated payloads and genuinely ambiguous targets retained. P deliberately trains from the A panel and is discarded. Same 25,600-occurrence Algorithm R reservoir decisions and shared 25×64 slot tape across R/C/P, with independent data RNGs. Mandatory unit tests then full §2.3 Appendix A rerun before any profile or training child; fail closed on missing/changed receipts. No corpus-manifest changes.
- `k11b/trainer.py`, `lifecycle.py`: original Tiny/MuonBiVote gamma .98, tau 64, batch 64, context 8, all-position cross entropy. The authorized v5 schedule adapter computes the extra at the preceding ordinary tick, separate actual optimizer-update count (400 vs 425 B), no modification of `micro_lab.py`. The existing K1 trainer code is unchanged. Per-arm A checkpoint/restore+install, exact next-step replay, no-training churn and state-readonly probe checks, full occurrence counts at 385+..400+ and separate 400-, sentinel curves, diagnostics, bank and draw receipts; 12 isolated complete lifecycles in the prescribed order.
- `k11b/run.py`: mandatory preflight, largest-first registered widths (768,512,384,256,192,128,96,64, depth 3, heads 4, exact param formula `36*d*d+318*d`, not an asserted selected size), unscored profile with ≤3,240-second projection, 3,600-second battery deadline; score reduction and Watch ledger. Failure/insufficient observations remain unassessed. No T4 measurements or selected parameter count from the builder.
- `.github/workflows/core-k11b-cpu.yml`: manual-only target GH-hosted Ubuntu 24.04 4-vCPU/16-GB timing job, pinned Torch CPU 2.5.1 and NumPy 2.1.3. It takes the exact `selection.json` emitted by T4 (canonical content hash), re-runs preflight, executes six sequential four-arm blocks for each of the three seeds in fresh processes on one job, verifies image/version, CPU model, boot/runner/job identity, executable/thread settings, identical A full-state digests, input and bank hashes. Direct 402 nonoverlapping timestamped intervals per product bank (allocation, 400×64 insertions/verification, freeze), complete B interval, integer-ns inequalities and actual process-tree peak. No harness probes/trace I/O charged; no cross-job subtraction, repeats, extrapolation, or imputed CPU timing. `workflow_dispatch` only, no automatic trigger. If GitHub does not expose a branch-only workflow in its UI, use the same checked-in command in an authorized GH-hosted job checking out this branch; do not edit main to bypass that limitation. No job was dispatched here.
- `core_k11b_colab.ipynb`: one code cell, owner's signed-in Chrome only. Explicit RUN_T4 checks out the immutable payload commit, downloads pinned data, runs mandatory preflight, profile then 12 T4 runs, persists all outputs in a unique session subfolder; records observed UI compute-unit before/after balances (missing if unavailable), updates/steps, loss and bpb, s/step, flips_total, resource receipts, and final preset verdict. Separate RECONCILE mode, no training, accepts the genuine CPU artifact by exact Drive ID with the matching original run selection and recomputes the ledger/verdict; never reports CPU timing from T4 or other hardware. On T4 alone the CPU lines are UNASSESSED. The updated preflight also runs the full-receipt test with simulated CPU workers and planted T4 endpoints, checking both PASS and KILL.

## Builder verification (no scored training)

The actual `python -m training.experiments.k11b.run preflight --archive ... --package-xml ... --out ...` ran on the pinned bytes locally and exited 0. The exact output is `K11B_PREFLIGHT_BUILD.log`. It includes:

```
LOCKED §4.3 Trace 3 (0.5-point tie, P eligible): KILL: not A-specific
ATTACK ceiling (M=18942,N=947,C=18941,R=18942): INCONCLUSIVE; q_mean=3031, q_trough=190
CORPUS PIN: archive SHA-256 + Git blob, metadata, all 18 document shard hashes, A/B/D stream hashes and certificate: PASS
Ran 12 tests
OK
§2.3 reference match / D separation / power: True PASS True
MANDATORY K11b PREFLIGHT: PASS; no training performed
```

The full Ref8 rerun matched Appendix A including `fit_on_A=18942`, `fit_on_B=17567`, `|S|=4351`, denominator .2528 / bootstrap p5 .2234, Sense σ=.117 / upper .163, MIX50 σ=.927 / upper .992 FAIL as required. The pinned manifest SHA remains `dd2fdfc...120a` in full above. Python source compiles. An **unscored local CPU synthetic-byte adapter diagnostic** under Torch 2.5.1+cpu verified exact full-state restore and next update replay, equal ordinary/extra eta and schedule index with actual optimizer count advancing, and read-only inference; this is not target-CPU timing or K11b data training. A mock-only four-lifecycle plumbing check (no real model) checked all 17 endpoint rows, 400 sentinel readings, matched slot tapes, shared A hash and CPU bank event interval plumbing. Neither is a model result. Full unrelated pytest suite was not run. No access to Colab, no T4 run, no CPU target job, no score claimed by the builder.
