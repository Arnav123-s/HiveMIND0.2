# HiveMIND — Owner's Original Vision & Complete 14-Track Scientific Research Synthesis (Nov 22, 2026)

Live Baseline Audited: `Arnav123-s/HiveMIND` (`main` @ `de89156`, `g62`/`g63` kept, Stage 1A `--pairs` won `g65` and merged in PR #153) | Hardware Envelope: `4 vCPU Intel Xeon (AVX-512 BF16/VNNI)`, `16 GB RAM`, `14 GB` free SSD, max `20` concurrent GitHub Actions jobs, zero GPUs, zero paid APIs.

---

## 0. The Owner's Full Original Vision (Never Drift From This)
HiveMIND is designed as **ONE self-improving digital organism** built on **one tiny frozen 1.58-bit ternary neural network ("DNA")** (`t80`, `prism-ml/Ternary-Bonsai-8B`, ~2.18 GB GGUF) running entirely on free GitHub Actions CPUs.
- **Biological Cell Division (`1 -> 2 -> 4 -> 8 -> ... -> 1,000+`):** Like embryogenesis and biological evolution, when a cell divides, each child takes a tiny, smooth step from its immediate parent — barely different from its parent, yet deeply specialized many generations later. Children train on mistake-correction dreams (`--pairs`: what the parent got wrong + how the parent fixed itself), progressively harder dreams, and real-world data.
- **Immortal Parents & Smart Apoptosis:** Parents NEVER disappear or die — they stay immortalized digitally at branch points so past abilities are never lost. A child is *allowed* to get worse at some old tasks if it unlocks NEW unseen capabilities its parent lacked. Only strictly dominated, redundant child leaves die.
- **Zero-Router "One Mind" Unity:** Like cells in a human body — or all of humanity uniting against a giant threat where one person's solution immediately empowers everyone without everyone re-solving it from scratch — all immortal parents and specialized children act as **ONE unified organism** with no brittle keyword traffic-cop router (`team/engram.py`) and no 50% global trunk yank (`--pull 0.5`).
- **Layered Engrams + Safely Updating the Past:** Proven breakthroughs consolidate downward into deeper ancestral layers during sleep without overwriting past capabilities.
- **Hard Anti-Drift Rule:** HiveMIND must NEVER degrade into a hand-coded Python tool wrapper (`hive_reader.py`, `./hive exposure`, `./hive schedule`). All skill discovery, verification, and generalization must stay general and autonomous inside `grow.yml`.

---

## Executive Diagnosis: Why HiveMIND Was Stuck at `0/10` HELD_OUT and `5.3 h` Runtime
1. **The Overfitted-SFT Trap + 62-Generation Loss of Plasticity:** [SFT Memorizes, RL Generalizes (Chu et al., ICML 2025)](https://arxiv.org/html/2501.17161v2) proves (Appendix D.3, Fig. 19) that once an SFT checkpoint saturates on training tasks (`<1%` OOD), even subsequent RL fails to recover unseen generalization (`0.94` old kinds vs `0/10` `HELD_OUT`). Simultaneously, `training/grow.py:1333` runs `AdamW(params, lr=lr, weight_decay=0.0)` across 62 generations — the exact trigger for **Loss of Plasticity** ([Dohare et al., Nature 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11338828/)).
2. **Task-Diversity Starvation + Oracle Gap + Blindness to Execution:** [Self-Challenging Agents (Zhou et al., 2025)](https://arxiv.org/html/2506.01716v1) shows repeating rollouts on a small task set hurts OOD transfer. Workers ALREADY solve unseen tasks that naive 2-member agreement drops (`g55` oracle `3/10` vs `0/10` delivered; `g62` hard `23/32` vs `21/32`; `g65` member wins `53` vs `51`). On `g51`, `16/27` (`59%`) of `HELD_OUT` failures were "near" bugs (wrong output shape, pasted template, overwritten variable) caused by coding without mentally simulating execution ([Self-Execution Simulation, 2026](https://arxiv.org/html/2604.03253v1)).
3. **Destructive Global Pull, Age-Only Pruning & 4-Pass DPO Truncation:** `training/grow.py:1805` (`--pull 0.5`) erases smooth branch differentiation; `training/lineage.py:133` (`grown_body()`) retires cells strictly by oldest age; `training/grow.py:1638-1648` (`--pairs`) runs 4 forward passes per pair while discarding `276/790` (`35%`) of the longest multi-step reasoning pairs (`2*len(p)+len(t)+len(w) > 1152`).
4. **Dead-Weight RAM & Unbatched CPU Inference:** In `training/grow.py`, `_Prefix` caches frozen layers `0–21` on disk after pass 1 but never unloads them from RAM (`~4.5 GB` dead weight inside `8.1 GB`), causing heavy `MemoryGuard` skips. In `docs/KERNELS.md`, `ik_llama.cpp` applies LoRA globally (blocking 2-member parallel batching) and hits a `27.6 tok/s` 4-stream cliff because tied `token_embd` falls back to scalar SSSE3 `ggml_gemm_pq2_0_q8_K` at `>3` rows (`ggml.c:18955`).
5. **Two Active 500-Generation Collapse Bugs in Live Code:** `training/grow_record.py:92` (`union()`) returns `out[-20000:]` (a strict FIFO window that 100% evicted all `g0` real rows by `g30–g32`), and `training/hive_engram.py:87–94` (`cap_rows()`, `CAP=2000`) halves older rows each generation (`8.1e-12` survival at `g63`).

---

## Part I: Unified 6-Domain Biology + Physics + Neuroscience + ML Mechanism

Think of HiveMIND like a living coral reef built on solid bedrock. Frozen ternary DNA (`t80`) is the bedrock — it never erodes. Each dividing cell branches gently off its immediate parent (never yanked 50% back to the center). When a new problem arrives, the prompt's prefill wave naturally resonates with whichever branches point in the right direction — like tuning forks vibrating to a matching note. During sleep, verified breakthroughs crystallize into deeper ancestral layers using Pythagorean scaling so the trunk grows wiser without exploding in magnitude or erasing the past.

1. **Smooth Epigenetic Differentiation & Smart Apoptosis (Biology + QD):**
   - Replace `--pull 0.5` with immediate-parent elastic anchoring (`pull = 0.0–0.1`), mirroring Waddington's landscape ([Ferrell 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3372930/); [Del Vecchio 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12475858/)).
   - Replace flat `after >= before` gating with **ROIDS** outlier-aware down-sampled Lexicase selection ([Geiger et al., 2026](https://arxiv.org/html/2601.19477v1)), and replace age-based retirement in `training/lineage.py` with **Dominated Novelty Search (DNS)** ([Bahlous-Boldi et al., 2025](https://arxiv.org/html/2502.00593v1)) plus **Darwin Godel Machine (DGM)** stepping-stone parent weighting `w_i = sigmoid(alpha_i) / (1 + n_i)` ([Zhang et al., 2025](https://arxiv.org/html/2505.22954v3)).
2. **Resolving the "Orthogonality Dilemma" — Dual-Path Consolidation + Decoupling (Physics + Neuro + ML):**
   - Strict O-LoRA suppresses `89.0%` of reusable prior-subspace energy and hurts zero-shot forward transfer (`43.70` vs `49.45`), while naive `mode="add"` inflates trunk Frobenius norms by `~85%` over 20 generations ([CoDe-LoRA, Liu et al., Oct 2026](https://arxiv.org/html/2610.08312v1)).
   - Fix: Combine [AURA Soft Gram-Schmidt](https://arxiv.org/html/2610.05219v1) / [UG-TTT](https://arxiv.org/html/2605.11328v1) with **CoDe-LoRA factorized `B_orth` null-space projection + Pythagorean scaling** (`c_t = sqrt((t-1)/t), s_t = 1/sqrt(t) => c_t^2 + s_t^2 = 1`) in `training/hive_engram.py fold`, holding 20-gen norm drift to `1.4%` in `4.55 s` on CPU, guarded by an **STC `kept_back` verification gate** ([Bin Ibrahim et al., 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11343274/)) and **PRISM `rho`-gate** ([Lee et al., Oct 2026](https://arxiv.org/html/2610.03199v1), `0.98` collapse AUC, bypassing shrinkage when one-sided specialist drift dominates at `rho < 0.1`).
3. **Prefill-Only Zero-Router "One Mind" Resonance (Physics + ML):**
   - Combine **LoRAWeaver** ([arXiv:2611.17340v1](https://arxiv.org/html/2611.17340v1)) + **1-Step Centered Sparse Hopfield** ([Santos et al., 2024](https://arxiv.org/html/2402.13725v1); [BiSpace/HoReN, 2026](https://arxiv.org/html/2611.25861)) to route by *direction* in adapter-output space (`cos(B_a A_a h_bar, p_a)`) **once** at prefill (`393 KB` fits in L2 cache, `<0.05 ms` lookup, zero per-token CPU overhead).
4. **Reference-Free Mistake-Correction Dreams + Execution Simulation (Dreams & Generalization):**
   - Replace 4-pass RPO with **2-pass ORPO (`lambda = 0.1`)** ([Hong et al., 2024](https://arxiv.org/html/2403.07691v2)) or **SimPO+NLL** ([Meng et al., 2024](https://arxiv.org/html/2405.14734v3)), separate-sequence `encode()` to recover all `790/790` pairs, `<tool-feedback>` token masking ([ReVeal, 2025](https://arxiv.org/html/2506.11442v1)), **DAPO Dynamic Sampling & Overlong Filtering** ([Yu et al., 2025](https://arxiv.org/html/2503.14476v2)), Reset-to-Fresh-LoRA RISE replay ([Qu et al., 2024](https://arxiv.org/html/2407.18219v2)), **NLEX** `foresee_rows` execution traces ([Self-Execution Simulation, 2026](https://arxiv.org/html/2604.03253v1)), **Frozen-Proposer AZR** ([Zhao et al., 2025](https://arxiv.org/html/2505.03335v2)) in a `30–70%` solve band + BLEU dedup ([R-Zero, 2025](https://arxiv.org/html/2508.05004v2)), and a **Mistake Book JSON** with `K=3–5` white-box edge-case self-tests ([Code-A1, 2026](https://arxiv.org/html/2603.15611v1); [CodeRM, 2025](https://arxiv.org/html/2501.01054v1)). Keep strict binary 100% pass checks ([Li et al., May 2026](https://arxiv.org/html/2605.02944v1)).
5. **Sub-16GB CPU Ternary Engine (`5.3 h -> 2.63–3.00 h`):**
   - **Phase 0 Prefix Unloading** (`del layers[:22]` + cache `kept_items` so `kept_after` doesn't crash and runs 2x faster, freeing `~4.5 GB` RAM) + `HIVE_CHUNK_CE=64` ([CCE, 2025](https://arxiv.org/html/2411.09009v2)) + `-fa`.
   - **Direct AVX-512 VNNI int8 matmul** (`_mm512_dpbusd_epi32`, [Litespark, Jun 2026](https://arxiv.org/html/2605.06485v2)) + 2-row micro-batching + [LoRA+ (`lambda=4`)](https://arxiv.org/pdf/2402.12354).
   - **Per-slot LoRA batching (`--parallel 2`)** + `token_embd` 4-stream cliff fix in `ik_llama.cpp` ([ik_llama.cpp #2611](https://github.com/ikawrakow/ik_llama.cpp/issues/2611)) + 1-wave gate packing (`17–20` jobs).

---

## Part II: Across-Time First-Principles Breakthroughs (1896–2026)

1. **Zero-Retraining Oracle Unlock (`team/solo.py`):** Ship [CodeT (2022)](https://arxiv.org/html/2207.10397v2) (`candidates × self-written edge-case tests`) + [S-Star (Feb 2025)](https://arxiv.org/html/2502.14382v1) (one distinguishing input when top two candidates disagree) to unlock the `3/10` hidden worker oracle on `g62` immediately without hand-coded parsers.
2. **Diagnose & Reverse 62-Gen Plasticity Loss (`training/grow.py:1333`):** Run a 15-line `spectral_health()` audit (effective rank, stable rank, condition number, Frobenius norm) on saved `g20`, `g40`, `g62` adapters. Enable nonzero `weight_decay` (`0.01–0.05`) + [Grokfast-EMA (2024)](https://arxiv.org/html/2405.20233v2) + selective LoRA rank-1 column renewal on division + MDL shortest-program preference in ORPO pairs.
3. **Kill Raw-Loss Hammering & Cut Backward Dequant by 50%:** [Sorscher et al. (2022)](https://arxiv.org/html/2206.14486v6), [RHO-LOSS (2022)](https://arxiv.org/html/2206.07137v3), and [DoReMi (2023)](https://arxiv.org/html/2305.10429v2) prove raw-loss hammering (`HARD_MOST=32`) wastes compute on noise/boilerplate.
   - Replace `Study` (`training/grow.py:798-909`) with a [Graves et al. (2017)](https://arxiv.org/abs/1704.03003) Learning-Progress slope controller (`HARD_MOST=8`, retire when rolling slope `< 0.02`).
   - Add a two-sided boilerplate/noise token mask before `base.lm_head` in `training/lm_head_loss.py` ([Rho-1, 2024](https://arxiv.org/html/2404.07965v4)).
   - Add **LCSB residual-identity detachment (`r = 0.5`)** ([Park et al., Feb 2026](https://arxiv.org/html/2602.13073)): wrap `Qwen3DecoderLayer.forward` with `h_in + (h_out - h_in).detach()` on 50% of trained layers per step, bypassing 50% of backward ternary dequantizations (`1.40x–1.65x` faster training, `~50%` lower activation RAM).
4. **True Compositional "One Mind" & `0.2 s` Active Inference:**
   - **OSRM Null-Space Birth Init ([ACL 2025](https://arxiv.org/html/2505.22934v1)):** Initialize new child `A_t` to the 16 smallest-variance orthonormal directions of existing cells' cached prefill activations (`+9.47 pts` on 8B merging, `0 ms` inference).
   - **Signed Ridge Cell-Space Fast Weights (`24x24` Cholesky, `<0.02 ms`):** `alpha = (Phi Phi^T + lambda I)^(-1) (Phi q)` cancels shared sibling boilerplate ([Ba et al., 2016](https://arxiv.org/html/1610.06258v3); [FAAST Lemma B.2, 2026](https://arxiv.org/html/2605.04651v1); [TTMM, 2025](https://arxiv.org/html/2505.14136v1)).
   - **Single-Pass LoGo Projection Resonance ([Apr 2026](https://arxiv.org/html/2511.07129v3)):** `<0.5 ms`, lifts unseen 8B CodeXGLUE `3.8 -> 14.4 BLEU`.
   - **Active Inference Sandbox Re-Resonance ([Friston, 2010](https://www.fil.ion.ucl.ac.uk/~karl/NRN.pdf)):** Treat Python sandbox tracebacks as physical prediction error for `200 ms` re-prefill and cell re-weighting (`127x` faster than 3-step gradient TTT).

---

## Part III: Grand Unified Organism Blueprint (500-Gen Survival, Layer Localization & 1,000-Cell Scaling)

1. **Mechanistic Layer Discovery — Current `last14` (`22–35`) Sits Above the Reasoning Peak:**
   - [Jeong et al. (Sep 2026)](https://arxiv.org/html/2609.04753v1) proved on 36-layer Qwen3-8B (exact depth of `t80`) that 6 of 8 reasoning operations peak at **layers `16–22`**. Independently, [LoRA Without Regret (2025)](https://thinkingmachines.ai/blog/lora/), [Biderman et al. (2024)](https://arxiv.org/html/2405.09673v2), and [Xue & Mirzasoleiman (2025)](https://arxiv.org/html/2507.17075v2) prove **MLP-only LoRA (`gate, up, down`) at `r=8`** matches all-7 projections on code/math while preserving base attention diversity for `HELD_OUT`.
   - **Sweet spot:** Switch `t80` to **`last18` (layers `18–35`), MLP-only, `r=8` (`alpha=16`)** — enters the reasoning peak, cuts LoRA + Adam RAM by `-58%` (`17.0M -> 7.1M` params), and avoids the `+31%` backward penalty of mid-only (`14–29`).
2. **True Compositional Generalization:** Combine 2-Shot Causal Meta-ICL ([Lake & Baroni, Nature 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10620072/); [Han & Pado, 2024](https://arxiv.org/html/2403.11834v1)) + Python `ast.NodeTransformer` local variable randomization ([GSM-Symbolic, 2025](https://arxiv.org/html/2410.05229v2)) + [Group DRO](https://arxiv.org/html/1911.08731v2) paired with `weight_decay=0.05`.
3. **500-Generation Anti-Collapse Pool (`training/grow_record.py:92`, `training/hive_engram.py:87–94`):** Replace strict FIFO `out[-20000:]` and halving `cap_rows()` with a **3-Partition Stratified Pool**: **35% Immutable Real Anchor** (never evicted) + **45% Vitter Algorithm R Synthetic Reservoir** (uniform across all 500 gens) + **20% Recent Frontier**, hard synthetic cap `<= 65%` ([Shumailov et al., Nature 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11269175/); [Gerstgrasser et al., COLM 2024](https://arxiv.org/abs/2404.01413v2)).
4. **Dual-Clock Stigmergy, Allostasis & Zero-Judge Open-Endedness:**
   - Fix `dream()` (`training/grow.py:483–500`, burned `53 min` in `g63` for `11` fix rows): add fast (`keep=0.5`) + slow (`keep=0.92`) traces in `cells/body.json`, penalize dead `0%` kinds by `0.5 ** zero_streak`, write resolved tombstones ([Czaczkes et al., 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3291321/); [Boldini et al., 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11371424/)), early-exit `dream` if `0` fixes in last 6 tasks after `15m`, and add sub-5ms AST line-drop/boundary damage-recovery mutations ([Mordvintsev et al., 2020](https://distill.pub/2020/growing-ca/)).
   - Zero-judge open-endedness: keep generated tasks only if they pass executable `check()`, [POET](https://arxiv.org/abs/1901.01753v3) Minimal Criterion (`1/8` to `6/8` cells pass), **PATA-EC** new cell-ranking split ([Wang et al., ICML 2020](https://arxiv.org/abs/2003.08536v2)), and positive `t80` compression delta ([Hughes et al., ICML 2024](https://arxiv.org/html/2406.04268v1)).
   - Track 5 Homeostatic Vital Signs in `training/reads.py`: (1) Spectral Plasticity & `kept >= 0.85`, (2) Synthetic Ratio `<= 65%` & `100%` `g0` anchor, (3) `HELD_OUT` & novel-task solve rate, (4) `kept_back` Learnability Gap `>= 15 pts`, (5) Wall-Clock `<= 3.0 h` & SSD `<= 10 GB`.
5. **3-Tier Immortal Tree for 1,000+ Cells (`16 GB RAM`, `14 GB SSD`) + Optimal Test-Time Compute:**
   - **Tier 0 (RAM, `8 MB`, `<0.05 ms`):** 2-level prototype tree (`32` branch centroids -> `1,000` leaf prototypes).
   - **Tier 1 (SSD LRU + `mlock` top-32 warm in `480 MB` RAM):** Quantize frozen ancestors with [LoraQuant 3@0.8](https://arxiv.org/html/2510.26690v3) (`~2.5 bits`, `6.3x` compression, `-0.61 pts` HumanEval) or `Q4_0` (`5.9–11.7 MB`/cell), switching top-3 dynamically via `POST /lora-adapters` without restarting `llama-server`.
   - **Tier 2 (GitHub Releases Cold Archive):** Infinite capacity, `150–400 ms` page-in on miss (`training/grow.py:1776`).
   - **Hybrid Test-Time Compute:** Batched `k=4` diverse candidates + `1–2` sandbox-verified revisions (early-exit on first pass) + zero-truncation filtering ([Snell et al., ICLR 2025](https://arxiv.org/html/2408.03314v1); [s1, 2025](https://arxiv.org/html/2501.19393v3)).

---

## Complete Brutal Falsification Ledger (Killed on `4 vCPU / 16 GB RAM / t80` — NEVER Re-Propose)
- **`Bitnet.cpp` (`TL2`) / `T-MAC` LUT kernels:** Slower than AVX-512 VNNI on Intel Xeon (`6.20 ns` vs `3.77 ns`, [Bitnet.cpp App. C.2](https://arxiv.org/html/2502.11880v1); [T-SAR, 2025](https://arxiv.org/html/2511.13676v1)).
- **`TSV-M` / `Iso-C` / `WUDI` spectral flatteners:** Collapse heterogeneous 8B LLM merges (`-3.79` to `-8.84`, [Hitit et al., 2026](https://arxiv.org/html/2511.21437v2)).
- **Hypernetworks (`Text-to-LoRA`, `DnD`), Per-Token Routers (`Arrow`/`SpectR`/`LAG`), `AKOrN`:** Unfeasible on 4 vCPU or break batched CPU decode.
- **Gradient-TTT (`70.8 min/task`), `TTT-E2E`, Full `4096x4096` FAAST, 24-Pass Prompt-NLL BMA (`1.87 s/prompt`), `CMA-ES`/`ENMP`, `LISA`, `LESS`:** Too slow, mutate frozen DNA, or zero gain.
- **1-Bit LoRA (`BIN`/`RTN`), `BitDelta`/`DeltaZip`:** `-14.6` to `-58.5 pts` collapse or `30x–60x` larger dense deltas.
- **CPU Activation Sparsity (`TEAL`, `CATS`, `PowerInfer`, `TurboSparse`) & Latent Reasoning (`Coconut`, `Quiet-STaR`, `Huginn`):** `-6` to `-12 pts` drop, incompatible with `PQ2_0_R8`, or require full pretraining.
- **Mid-Only LoRA (`14–29`), `IRM`/`V-REx`, Passive Paraphrase SFT, Partial Pass-Rate Rewards, Online GRPO/DAPO, Pure SimPO, `GaLore`/`FLoRA`, Paid GPT-4/VLM Judges, and ALL Non-Backprop CPU Learners (`Oja`, `DFA`, `EqProp`, `Forward-Forward`, `LOZO`/`Infer-ZO`, `MeZO`):** Proven dead ends on 8B CPU code.
- CPU speculative decoding (PR #122: slower, `23–37s` vs `13–18s`).
- Sequential gate alone (PR #135: saved `0` jobs across `9` generations).
- Naive unaligned TIES/DARE (PR #122: lost to plain sum `24/30`; align first via Grassmannian Flag Mean / Core-Space CART, not `KnOTS`).
- Text-overlap engram routing (`team/engram.py`, PR #109, PR #111: zero gain / high misfire).
- Small-sample unconstrained LoRA (PR #135: 4 updates dropped G55 held-out `3/30 -> 2/30`).
- Straight-through ternary weight edits (`g9`: `13/64` vs `26/64` float LoRA).
- Task-specific answer keys / duration hacks (PR #122, PR #123: `0/8` on blind English orders).
- MeZO / Zeroth-Order SFT (fails 8B code) and PiSSA + LoRA-FA (drops GSM8K).

---

## Part IV: Verification Soundness & Optimizer Physics (Tracks I & J)
1. **8B Test Hallucination & Reward Hacking:** 8B models get 50%–73% of hand-computed `assert f(x)==y` outputs wrong ([TestEval](https://arxiv.org/pdf/2406.04531), [UTGen](https://arxiv.org/html/2502.01619v3), [HardTests](https://arxiv.org/html/2505.24098)); 1.2% reward-hacking traces triggers 80%–96% cheating ([Countdown-Code 2026](https://arxiv.org/html/2603.07084v3)). Draft PR #158 confirmed online 25s property-plan calls time out on 4 CPUs (17/19 timed out, 0 accepted plans) — keep mutation-filtered property checks offline for `niche_dream`.
2. **Optimizer Physics (`training/grow.py:1333`):** Replace fixed-horizon `lr_share(p)` with **Schedule-Free AdamW** ([Defazio et al., NeurIPS 2024](https://arxiv.org/html/2405.15682v4)) at zero extra RAM. Live plasticity audit (`g24 -> g43 -> g62`) confirmed NO spectral rank collapse at `weight_decay=0.0` (effective rank `12.0–12.3/16`, stable rank `1.37 -> 1.87`).

## Part V: Multiscale Interaction Laws (Quantum -> Civilization -> HiveMIND)
1. **Simon–Ando + Wilson RG ([Simon 1962](https://www.andrew.cmu.edu/course/15-440/assets/READINGS/simon-architecture-of-complexity-1962.pdf); [Wilson 1983](https://www.nobelprize.org/uploads/2018/06/wilson-lecture-2.pdf)):** Proves `--pull 0.5` erases specialist memory in 1 gen (`1 - 2(0.5) = 0`); `--pull 0.10` restores a ~10-gen timescale gap. Gate `fold(weight=0.10)` on `least_energy_kept >= 0.85` + 30s Immune "Self-Canary" `kept_loss()` ([Forrest et al. 1994](https://www.cs.unm.edu/~forrest/publications/virus.pdf)).
2. **Quorum-Sensing + Ostrom Tier-0 Fast-Solo (`team/solo.py`, `HIVE_QUORUM_K`, PR #163):** Exit after Member 1 on clean Turn-1 passes, escalating on any friction ([Waters & Bassler 2005](https://pubmed.ncbi.nlm.nih.gov/16212498/); [Ostrom 2010](https://web.pdx.edu/~nwallace/EHP/OstromPolyGov.pdf)).
3. **Discounted Hedge / Replicator-Bayes Seating (`team/ternary.py`, `<0.1 ms`):** Decaying log-score minus pairwise agreement breaks cousin echo chambers ([Harper 2009](https://arxiv.org/html/0911.1763v3); [Arora et al. 2012](https://theoryofcomputing.org/articles/v008a006/v008a006.pdf)).
4. **Offline Notch–Delta Sibling Repulsion (`training/grow.py`):** Split Twin 2's `Study.odds` away from Twin 1 + LoRA `B`-matrix *cis*-orthogonality (`<0.5%` CPU) ([Collier et al. 1996](https://pubmed.ncbi.nlm.nih.gov/9015458/); [Sprinzak et al. 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC2886601/)).
5. **`<1 s` Horizontal Gene Transfer QR-SVD Plasmid Splicing (`training/merge.py`):** Splice top `k=1–2` orthogonal directions from a newly cracked `HELD_OUT` solver sideways ([Thomas & Nielsen 2005](https://pubmed.ncbi.nlm.nih.gov/16138099/)).
6. **Price's Equation + Germinal Center Epitope-Masked Parent Selection (`training/lineage.py`):** Rank parents by unmasked marginal coverage + protect unique niches ([Price 1970](http://www0.cs.ucl.ac.uk/staff/wlangdon/ftp/papers/price_nature.pdf); [Zhang et al. 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3600904/)).

## Part VI: Zero-Simulation Native Geometry (Benchmarked on AVX-512 CPU)
1. **Grassmannian Chordal L2 Flag Mean + Projected Signed Core (`training/merge.py`, `0.55–2.83 ms/module`, `14.2x` faster than QR+SVD):** Equal geometric vote per cell so a `5x`-norm outlier cannot hijack `_cut`, handling mixed ranks (`r=8` into `r=32`) natively ([Marrinan et al. 2014](https://openaccess.thecvf.com/content_cvpr_2014/papers/Marrinan_Finding_the_Subspace_2014_CVPR_paper.pdf)).
2. **Riemannian Scaled AdamW (`0.57 ms/module`, 4 lines) + 32-Token Activation Sketch (`14.3 MB`, `0.33 ms/module`):** Fixes LoRA `GL(r)` gauge-symmetry distortion (`77.66x` clip skew; [Zhang & Pilanci 2024](https://arxiv.org/html/2402.02347v3)) and enables exact behavioral interference gating + **Woodbury Low-Rank RegMean** ([Jin et al. 2023](https://openreview.net/pdf?id=FCnohuR6AnM)).
3. **Dual-Geometry Immortal Tree (`<24 us` for `1,000` cells):** Append-only **Ultrametric LCA** (`4–7 us`) + zero-training **Lorentzian Polar Zoom** (`r_q = 6.0*(1 - H(q))`; [Khrulkov et al. 2020](https://arxiv.org/html/1904.02239v2)) so uncertain prompts zoom inward to broad immortal parents/trunk.
4. **Core-Space Residual Superposition (`<2 ms` live skill mixing, zero server restart):** Offline Core-Space CART + Modified Gram-Schmidt (`<5 s`; [Panariello et al. 2025](https://arxiv.org/html/2509.17786v4); [Choi et al. 2025](https://arxiv.org/html/2412.12153v2)), then compose `trunk (1.0) + 0.4 * active residuals` via `POST /lora-adapters`.

## Part VII: Timed & Conditional Mixing During Birth & Training
1. **Hidden `_cut` Energy Bug Caught:** Equal `0.50/0.50` mixing (`r=16` parent + `r=32` trunk cut to `r=16`) retains only **38.0%** of matrix energy, whereas **`0.80` parent + `0.10` trunk + `0.10` cross-organ donor** retains **97.6%** in `5.15 s` on CPU.
2. **Universal Mixing-to-Growth Law (`alpha_mix in [0.05, 0.20]` after full isolated growth):** Unify **Window A (At Birth)** + **Window C (Inter-Generation Stress-Triggered)** — keep healthy organs purely vertical with `--pull 0.10`, and inject a `0.10` cross-organ donor via QR-SVD ([FlexLoRA 2024](https://arxiv.org/html/2402.11505v2)) at Step 0 ONLY for organs flatlined across `>= 2` generations (PR VII-1).
3. **Zero-IPC Outer Nesterov Momentum (`training/merge.py trunk`, `3.3 s`, zero extra runners):** Captures [DiLoCo (2024)](https://arxiv.org/html/2311.08105v3) / [Charles et al. (2025)](https://arxiv.org/html/2503.09799v1) outer-step acceleration (`eta=0.7, beta=0.9`) without 2-wave mid-training runner syncs (PR VII-2).

## Additional Kills (Parts IV–VII)
- Raw 8B hand-computed `assert f(x)==y` `CodeT` tests (50%–73% wrong) and online 25s property-plan generation on 4 CPUs (PR #158: 17/19 timed out, 0 usable plans).
- Naive per-factor `Muon` on skinny LoRA, `Lion`, `Adafactor`, `Prodigy`.
- Poetic simulations (quantum-phase LoRAs, spin-glass MCMC, 2D Turing/sandpile PDEs, synchronous cross-runner ODEs, random-detector strings, static Wolpert axes, token VCG auctions, global hormonal scalars, full `4096x4096` RG SVD, multi-hop *Physarum* meshes).
- Iterative Grassmannian Karcher/Thomson packing, `KnOTS` (OOMs 16 GB RAM), full Fisher/K-FAC/Sinkhorn OTFusion, strict Sarkar hyperbolic embeddings (`float64` overflow), and per-task `.gguf` rewrites (`10–30 s` server restart).
- 2-wave mid-training cross-runner sync (wastes 25–45m rebuilding 6 GB `_Prefix` cache; CPU slices already run `<180` steps) and intra-runner mid-run plateau injection (shocks AdamW past LMC split point and breaks `merge.py join`).

---

## Part VIII: Radical CPU-Native & Bit-Level Training Frontiers (4.43x Live `t80` Speedup)
1. **From-Scratch CPU Ceiling:** On 20 free GitHub runners (`80 vCPUs`), a `50M–150M` textbook bit-brain is trainable in `<1 h` to `6.5–13 h` using Error Diffusion (`ED-int8`, [arXiv:2610.34566](https://arxiv.org/html/2610.34566v1)) + `ECO` ([arXiv:2601.22101](https://arxiv.org/html/2601.22101v1)) + `SMET` + `Loop-Grow` + `H-Net`, whereas `1.3B–8B` from-scratch pretraining still takes months/decades and OOMs `16 GB` RAM — confirming frozen 1.58-bit `t80` DNA + evolving organs is physically optimal for 8B reasoning on free CPUs.
2. **Untapped `4.43x` Live `t80` CPU Training Stack (`174 min -> ~40–60 min`):**
   - **PR VIII-1 (`training/lm_head_loss.py`, PR #167 verified!):** Vocab-outer Cut-Cross-Entropy cuts `lm_head` DRAM scans from `9–24x` to `2x` (`32–40%` faster than old 64-token chunking, `1.38 GB` less peak RAM than stock, `0` gradient misses across 5.24M values).
   - **PR VIII-2 (`training/ternary_base.py`, PR #171):** 2-bit packed DNA (`0.266 B/wt`, `18.9x` less traffic) + fused AVX-512 VNNI (`_mm512_dpbusd_epi32`, `4–8x` faster than microcoded `vdpbf16ps` on non-AMX Xeons) + `0.67 GiB` transposed `last14` backward cache (`~5.72 GiB` RAM freed, `~2.87x` standalone).
   - **PR VIII-3 (`training/grow.py`):** True `batch=4` dynamic packing once RAM is freed (`4.02x–4.82x` stacked).

## Part IX: Subconscious Multi-Cell Collaboration & Emergent Synergy (`Hive > Best Solo`)
1. **Math of Synergy:** Linear averaging `(A+B)/2` is upper-bounded by `max(A, B)` ([Hinton 2002](https://www.cs.toronto.edu/~fritz/absps/tr00-004.pdf); [Bertschinger et al. 2014](https://arxiv.org/html/1311.2852v2); [Wood et al. 2023](https://arxiv.org/pdf/2301.03962.pdf)). True `A + B > max(A, B)` synergy requires either **multiplicative constraint intersection (PoE logical AND)** or **execution-grounded sequential relay** over a shared oracle ([Hong & Page 2004](https://pmc.ncbi.nlm.nih.gov/articles/PMC528939/)).
2. **PR IX-1 (`team/solo.py`): Conditional Stigmergic Blackboard Relay + Negative Slime-Trail:** Keep Seats 1–2 isolated on agreed tasks (`0 ms` overhead); only on disagreement/stall hand a `<1,200`-char Verified Blackboard (partial code/outputs, exact tracebacks, 1-line failed dead-end trail per [Reid et al. 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3491460/)) to a cross-organ Seat 3.
3. **PR IX-2 (`team/ternary.py`): Unmerged Rank-Summed Single-Pass Weight-Space PoE:** Activate `k=2` complementary pre-orthogonalized cells simultaneously via `POST /lora-adapters` (`W_0 + s_1 B_1 A_1 + s_2 B_2 A_2`, unmerged, zero `_cut` truncation) in `1.0x` forward pass (`<2 ms`, `+0.2–0.4%` FLOPs, `0 MB` RAM).
4. **CRITICAL `ik_llama.cpp` ENGINE BUG:** Pinned `7aa7e014` (`team/ternary.py:52`) **silently disables ALL LoRAs when `-fa` / `--flash-attn` is on** ([ik_llama.cpp #2846](https://github.com/ikawrakow/ik_llama.cpp/issues/2846), fixed in `#2867`). Do NOT enable `-fa` until bumping `ik_llama.cpp` (and pass `--cache-ram 0` + `cache_prompt=False` on adapter swaps per `#2854`).

## Additional Kills (Parts VIII–IX)
- Tsetlin Machines, Weightless/LUT NNs (`BTHOWeN`/`ULEEN`/`DWN`), flat HDC/VSA, `SLIDE`/`MADDNESS` for Transformer FFNs, unstructured `SET`/`RigL`, MatMul-Free CPU backward, pure linear RNNs (`RWKV-7`/`Mamba-2/3`), `FP4` backprop on Xeon, `NoProp`/`uPC`/Target Prop, and from-scratch `1.3B–8B` CPU pretraining.
- Per-token HTTP logit-delta PoE (`3x–4x` CPU decode slowdown + KV invalidation) and enabling `-fa` on pinned `ik_llama.cpp 7aa7e014` (silently disables LoRAs).

---

## Part X: Social Growth vs. One-Brain Engrams (Partial Connectivity Beats Both Isolation and Instant Sharing)
1. **Core Law (cross-domain synthesis):** Neuroscience (engram allocation and competition, Josselyn & Tonegawa 2020; Abdou et al. 2018; Lesuis et al. 2025), cultural evolution (Derex & Boyd, PNAS 2016; Derex et al. 2018; Barkoczi & Galesic 2016) and multi-agent LLMs / LoRA composition ([Jha et al. 2026, arXiv:2609.38516](https://arxiv.org/abs/2609.38516); [Shernazarov et al. 2026, arXiv:2609.14570](https://arxiv.org/abs/2609.14570); [LoRI 2025, arXiv:2504.07448](https://arxiv.org/abs/2504.07448); [Pause Recycling LoRAs 2025, arXiv:2506.13479](https://arxiv.org/abs/2506.13479); [NP-LoRA 2026, arXiv:2511.11051](https://arxiv.org/abs/2511.11051); [Align-LoRA 2026, arXiv:2508.05078](https://arxiv.org/abs/2508.05078)) agree on three points:
   - **(a) Partial connectivity wins.** `--pull 0.1` + 4 separate organs + conditional, verified sharing only on disagreements strictly beats both isolated solo cells and instant all-to-all sharing (fully connected groups converge early on one local optimum; isolated ones never recombine).
   - **(b) Blind static LoRA stacking breaks code specialists.** Summing a `cell + engram` via `POST /lora-adapters` without protection collapses code skill (LoRI: HumanEval `63.2% -> 22.3%`; GSM-P2 `68% -> 34%`) unless the engram is protected by a frozen independent random `A` (LoRI-D) or a thin-QR soft null-space projection `P_soft = I - (mu/(1+mu)) Q Q^T` (`mu = 0.5`) + Pythagorean norm scaling (`s_c^2 + s_e^2 = 1`) + a reset at each sleep.
   - **(c) The bar for any engram-stacking PR:** it must beat an equal-rank single LoRA (the Align-LoRA control) by `>= +1` unseen `HELD_OUT` task with `0` Hard regressions, on matched seeds.

## Additional Kills (Part X)
- Blind static, unprojected `cell + engram` LoRA stacking (LoRI: HumanEval `63.2% -> 22.3%`, GSM-P2 `68% -> 34%`).
- Dense or never-reset shared engrams.
- Instant all-to-all social sharing and uncontrolled LLM copy decisions (lineage collapse; `30–52%` token inefficiency).
