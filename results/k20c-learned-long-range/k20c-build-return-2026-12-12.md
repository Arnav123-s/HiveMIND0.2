# K20c build return · 12 December 2026

**87/87 preflight checks passed. Seed 977 gained +0.040217 bpb over bare and +0.053281 bpb over frozen.** Training the switches increased the cost of shuffling distant values by +0.019802 bpb. Both timing gates and the doubled-time admission check passed. **No screen ran.** One seed provides point estimates only.

The new branch is `core/k20c-learned-long-range`. I verified the remote `core/k20b-falsifier` and fetched commit both resolved to `3dfea6b250ddceae01127f0c8f2e57677fbadfcb` before branching. The measured implementation is `1ef74103e78c4ce94a4b03efe56a051e55b946ee`. The K20b model, null-slot fix, binary trainer and engine are unchanged. The protocol is in `docs/k20c-learned-long-range.md`.

## Three matched arms

Each arm received 262,144 fresh training targets in 128 Emma updates followed by 128 Persuasion updates. The held-out score is the equal-weight mean of Persuasion and Alice after training, using 16 disjoint pilot rows per book and 256 late targets per row. Lower loss is better. All scores below are bits per byte.

| Pilot measurement | Bare | Frozen switches | Trained switches |
|---|---:|---:|---:|
| **B+C loss** | **2.943730374** | **2.956794819** | **2.903513717** |
| Persuasion after B | 2.629160541 | 2.623284698 | 2.618544993 |
| Alice after B | 3.258300206 | 3.290304940 | 3.188482440 |
| B+C with distant values shuffled | 2.943730374 | 3.000152367 | 2.966673185 |
| **Distant-shuffle cost** | **0.000000000** | **+0.043357548** | **+0.063159468** |
| Emma after A | 3.142773915 | 3.186838101 | 3.080854687 |
| Emma after B | 2.896275605 | 2.887136695 | 2.857014627 |
| Raw forgetting, after B minus after A | −0.246498310 | −0.299701406 | −0.223840060 |

| Paired contrast | Pilot bpb | Registered screen requirement |
|---|---:|---|
| Bare loss − trained loss | **+0.04021665737876212** | Lower bound ≥ +0.030 |
| Frozen loss − trained loss | **+0.05328110277340414** | Lower bound ≥ +0.030 |
| Trained shuffle cost − frozen shuffle cost | +0.019801920418935026 | Lower bound > 0 |
| Trained − bare Emma penalty after B | −0.03926097805743067 | Upper bound ≤ +0.020 |
| Excess forgetting versus bare | +0.022658249434764688 | Diagnostic only |

Positive gains favor training. In literal trained-minus-comparator order the loss differences are −0.040216657 bpb versus bare and −0.053281103 bpb versus frozen. Most of the improvement came from Alice. Emma illustrates why the final penalty matters. The trained arm's lead narrowed during B, yet it still finished 0.039261 bpb better than bare on Emma.

Shuffling reversed only values assigned to slots 1 through t−128, preserving attention mass, keys, nearby slots and null. The bare identity replay matched every intact row. Both heads reproduced the archived K20b falsifier's training losses, final bits, evaluation rows and ablations exactly. Each head trained all 128 α and 128 β entries. Frozen recorded **0 head-bit transitions in 256 steps**, with 880,660 backbone flips. Trained recorded 16,658 head-bit transitions. At the end 3,659 address bits and 3,865 value-gate bits differed from initialization.

The screen requires both primary lower bounds at the same +0.030 line. Either upper below it gives KILL, even if the other interval crosses. A crossing without a kill stops advancement. Bounds are one-sided 95% paired t bounds over 32 fixed seeds. The shuffle comparison uses a within-seed difference between separately trained arms. Raw forgetting has no veto. Seed 977 stays outside inference.

## Timing and memory

Single-thread CPU workers ran on physical cores 0 and 2 with separate L2 caches on an AMD EPYC 9V74. The two simultaneous arms were bare and trained. Frozen had a passive barrier peer in the second wave. Each worker crossed over every 32 steps and halfway through forward replay. Each active arm timed all 256 full steps and 96 single-row 512-byte forward replays after 10 warmups on each placement.

| Measurement | Bare | Frozen | Trained |
|---|---:|---:|---:|
| Mean step, ms | 187.916556 | 185.013225 | 193.515751 |
| Median step, ms | 182.273053 | 182.629146 | 188.037021 |
| Mean forward replay, ms | 21.748821 | 21.799634 | 22.996948 |
| Worker peak RSS, bytes | 419,373,056 | 421,658,624 | 421,613,568 |

| Numerator / denominator | Mean step ratio | Mean of step ratios | Median step ratio | Mean forward ratio |
|---|---:|---:|---:|---:|
| **Trained / bare** | **1.029796×** | **1.032684×** | 1.031623× | 1.057388× |
| Frozen / bare | 0.984550× | 0.993126× | 1.001954× | 1.002336× |
| Trained / frozen | 1.045956× | 1.049811× | 1.029611× | 1.054924× |

Both trained/bare step means meet the 1.08× cap. Frozen ratios are descriptive because the peer load differed. Forward-only replay is diagnostic. Pilot wall time summed to 117.089099 s and CPU time to 174.747674 s across both waves. The conservative peak was **1,081,638,912 bytes**, including the coordinator and both workers. The frozen wave peaked at 902,983,680 bytes. No swap was observed.

## Absolute screen ceilings

| Budget | Padded local projection | Padded 2× Xeon projection | Hard ceiling |
|---|---:|---:|---:|
| Wall seconds | 5,753.839 | 11,447.678 | **15,000** |
| CPU seconds | 9,201.153 | 18,342.307 | **30,000** |
| Per-arm seconds | 124.145 | 248.289 | **300 wall and 300 CPU** |
| Peak RAM | — | — | **< 10,000,000,000 bytes** |

The registered schedule has 32 simultaneous bare/trained pairs and 16 waves of two adjacent seeds' frozen arms. All 96 runs fit in 48 two-lane waves. Each wave also has a 300-second wall limit. The fixed ceilings reserve 120 EPYC seconds per full-panel arm × 1.25 padding × 2 host slowdown. The totals round up from 14,460 wall and 28,860 CPU seconds including setup.

The measured projection charges five extra pilot evaluations for sixfold panel expansion, both frozen workers, 25% padding and 60 seconds of setup per total. The read-only admission check passed on this EPYC and again restricted to two physical cores. Doubling the measured times models the Xeon 2.20 GHz margin. An actual Kaggle host was not benchmarked.

## Verification and raw evidence

| Check | Result |
|---|---|
| Full K20b + K20c preflight | **49 inherited + 38 new = 87 passed**, zero failures or skips, 69.18 s. The peer-reset traceback in the log comes from intentional worker-failure testing. |
| Training-only frozen preflight | All 256 updates checked against the initial bits. Independent backbone accounting explained every trainer flip. |
| Full-width probe on training bytes, seed 901 | Eight 12-layer width-768 updates. Step ratios 1.026120× and 1.026662×. Forward ratio 1.008267×. Combined peak 6,132,621,312 bytes. |
| Native 16-plane reader | 512/512 cached rows bit-exact. Maximum logit error 0.000034094, gap 0.0000009945 bpb. |
| Receipt verification | Recomputed summary byte-identical. Independent standard-library audit passed for rows, timings, bit counts, RAM and 2× projections. |
| Separate native and integration checks | CPU build, self-test, engine and device checks passed. Standalone group had 52 passes and one skip for the absent authenticated P3B export. |
| Separate repository-wide pytest | Exit 2 during collection. Four errors matched the archived list. The base lacks `.github/workflows/grow.yml` and `training/reports/retained-skills/work-order-cases.json`. |

Python 3.13.5, CPU torch 2.15.0, NumPy 2.5.5 and g++ 14.2.0. The 4,251,829-byte Gutenberg archive matched SHA-256 `2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611`.

The Drive archive `k20c-raw-receipts-2026-12-12.zip` has SHA-256 `6ceae7a955c1c2a2b645450280fe07326c6263f36f0f4823cde1173caf20667f`. It includes the plan, raw pilot, scale and native receipts, JUnit results, logs, audit scripts and per-file hashes. The generated checkpoint is excluded. To verify the filed evidence from the repository root without running any training, use the following commands.

```sh
R=results/k20c-learned-long-range/receipts
(cd "$R" && sha256sum --check SHA256SUMS)
python "$R/audit.py"
python -m training.experiments.k20c.run verify "$R"
python -m training.experiments.k20c.run admit "$R"
```
