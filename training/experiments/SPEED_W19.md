# S-W19 · FP16 training with fused BiVote

**CPU parity passed. The Colab race has not run.** Speed, full-size CUDA parity, held-out quality and FP16 numerical health on T4 are still open.

| Role | Git revision |
| --- | --- |
| A · plain FP16, `codex/speed-w3-fp16` | `4e8c4dad75a28b2b113fc7ec44c1207f00132073` |
| Source of the fused update, `codex/speed-w7-bivote-fuse` | `549269810c6182dcff31a1101bbd89ae2de43afc` |
| B · combined build, `codex/speed-w19-fp16-bivote` | `fdcf31ee6dd2c50f6ae8d0cd5ed959141c6c9e76` |

The [race notebook](../../colab/S-W19-T4.ipynb) pins the tested implementation. The later commit adds the notebook, proof and documentation. The worker reads each arm's training files and precision helper directly from the corresponding Git objects.

## What changed

`BiVote(..., bivote_fuse=True)` or `--bivote-fuse` opts into S-W7's one-pass counter, bit and flip-count update. The default is off, independent of `--fast` and `--tensor-cores`. No grouped NS-3 change is included. Use `--arm bivote --device-stats --margin-gate --tensor-cores` for W3 training and add `--bivote-fuse` for the combined path.

The fused call consumes the same clipped FP32 vote and one PyTorch rounding draw per active layer. Device-side margin and governor coefficients stay on the GPU and round to FP32 at the corresponding multiplies. Both native C and Triton disable multiply-add contraction. The kernel accumulates NaN and infinity flags before conversion to int8 and forwards both to the W3 precision audit. The governor widens the stacked int32 flip counts before multiplying by 100,000. Weight installation, loss scaling, optimizer, threshold and reset rules stay unchanged.

## Deterministic CPU proof

[Summary and final hashes](speed_w19_cpu_parity.json) · PyTorch 2.15.0+cpu, Python 3.13.5, one thread, AMD EPYC 9V45. Both checks used seed 0, byte fixture seed 12345, 12 blocks, 48 projections, width 64, context 32 and batch 4. This is a reduced-width FP32 comparison against the actual W3 commit. The three arms were W3, the new build with fusion omitted, and the new build with fusion enabled.

| 200 updates per arm | Default off vs W3 | Fused vs W3 | Flips in each arm |
| --- | --- | --- | ---: |
| Device governor with margin gate | 201/201 exact | 201/201 exact | 288,242 |
| Host governor without margin gate | 201/201 exact | 201/201 exact | 288,242 |

Every checkpoint matched for evidence, packed bits, cumulative flips, rounding generator state and governor. Each update also matched the SHA-256 of its actual rounding draws in layer order. Each arm consumed 117,964,800 draws per check. Each fused arm made 9,600 native calls. The direct final comparisons found zero differing counters, logical bits, packed bytes or generator bytes and a zero flip delta.

From the branch root, with the project dependencies and a C compiler, choose a new output directory for each invocation.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python training/experiments/speed_w19_race.py --candidate fdcf31ee6dd2c50f6ae8d0cd5ed959141c6c9e76 --out /tmp/sw19-cpu
python -m pytest -q tests/test_binary_train.py tests/test_binary_tensor_cores.py tests/test_bivote_fuse.py tests/test_speed_w19_race.py
# Optional offline compilation with Triton 3.5.1
python training/experiments/check_bivote_fuse_sm75.py --out /tmp/sw19-sm75.json
```

## Verification results

| Check | Result | Exit |
| --- | --- | ---: |
| CPU parity against W3 | Both checks passed | 0 |
| Cases added since W3 | 41 passed, 8 CUDA cases skipped | 0 |
| All four focused files | 68 passed, 8 CUDA cases skipped, 3 inherited failures | 1 |
| W3's two original focused files on the clean control | 27 passed, 3 identical failures | 1 |
| Full `python -m pytest -q tests`, each revision | Same 4 collection errors | 2 |
| Triton CPU interpreter and offline SM75 compile | Eager agreement on contiguous and transposed votes, 16/16 variants compiled | 0 |
| Notebook | nbformat validation and syntax checks passed, all five code cells unexecuted | 0 |

The two `test_locked_trainer_matches_micro_lab_recal_golden` hashes differed from historical values but matched each other across revisions. Both revisions reported 1,746 flips against 1,733 expected in `test_margin_gate_off_matches_base_30_steps`. Historical expected values were retained. Full collection requires two files absent from the control and this branch, `.github/workflows/grow.yml` and `training/reports/retained-skills/work-order-cases.json`. The affected tests are `test_gate_split.py`, `test_hours.py`, `test_slice_deadline.py` and `test_talk_saved.py`.

Raw receipts and logs are in `hivemind-team/speed-w19-fp16-bivote/S-W19-checks.zip` in Drive.

## Preset for a later T4 session

1. Require 200 deterministic FP16 updates at width 768, context 512, batch 12 and seed 0. Both the default-off check and the fused check must match A exactly.
2. Run AB, BA, AB on seeds 0, 1, 2. Each fresh worker performs 5 untimed warmups followed by 100 synchronized whole steps. Require the median of the three paired A/B ratios to reach 1.04×.
3. Start fresh for 2,000 updates per arm per seed on W3's sequential FineWeb-Edu stream. Require the absolute difference of the two mean held-out scores to be at most 0.01 bits per byte, using the same 131,072 held targets.
4. Stop on the first missed gate or any NaN, infinity or overflow. Only a complete passing run qualifies. All measurements use the live FP16 control.
