# Round 11 wire shuffle null — Core K5

**PASS on the pinned fixture under both indexed boundary builds.**
All 999 registered shuffled sources were encoded through the frozen
matched full-retention pipeline, without any omitted draw. This is a
conditional randomization result, not independent-training-seed inference
or a real-trainer compression verdict.

## Preset and source

- Matched-ablation base: `836a4b4d8482f58772b9dea3342c17c89b1f1df4`.
- Preregistration commit, made before executing the first seal check:
  `c8fea34b139b7e638d7d5da67692a1f7e14ed966`.
- Preset `fractal_round11_shuffle_preset.json`, SHA256
  `05b22377a194ab1bea0a0054b7f3a1b5750279861da0c18c0f5378d36e9db8b3`.
- Original and improved boundary seals independently decoded and reproduced.
  Slot order, boundary fields, modes/selectors, origin, containment and
  boundary counter history are fixed. Jagged boundary charge 309 / 240;
  total boundary including parity 805 / 736.
- Shuffle independently within each jagged 15×15 plaquette D field,
  conditional on its exact defect count. Deterministic SHA256 ranks keyed
  by preset/roll/slot/site select the actual k-subset; reconstruct the
  grid from its unchanged boundary. All parity records remain byte
  identical. Same shuffled grid feeds both arms and both builds.
- Refitting here is **prequential KT**: initialize fresh identical symmetric
  priors once per draw, then update persistent pooled or 24-context
  counters over all sixteen jagged records. Recompute causal context
  labels from the shuffled grids. No source-fitted table, post-shuffle
  context labels from the original grid, per-record reset, or allocator
  reselection. Every arm retains 160/160 scales.

## Primary charged effect triples

Statistic G = context-off bits minus context-on bits under the same
boundary. Null = mean G over 999 shuffled streams. Excess = observed G
minus that mean. All entries in bits.

| Comparison | Statistic | Null mean | Excess | Null maximum | One-sided p |
|---|---:|---:|---:|---:|---:|
| Original indexed | 895 | -63.554555 | **958.554555** | -43 | 0.001 |
| Improved indexed | 889 | -63.548549 | **952.548549** | -42 | 0.001 |
| Ideal interior, both builds | 891.217224 | -63.521294 | **954.738518** | -44.194978 | 0.001 |

The pooled ideal interior price was 2405.7193945723047 bits on the
unshuffled source and **every** null draw (max change 0.0 bits). The
richer arm pays the KT parameter-integration penalty once the D-position
dependence is removed. It is not a broken or unfairly frozen null.
Containment/rounding of canonical joint cells accounts for the small
integer-versus-ideal differences, rather than a boundary effect.

## Preset decision

The v2 spec p8 spatial form uses at least a 3% compression saving,
at least a 5% direct real-vs-shuffled cost advantage and a positive
paired lower bound. In this single pinned fixture the pooled arm is the
declared comparator, not a certified strongest real-trainer baseline.
The preregistered fixture analogue requires:
1. Observed matched saving / observed pooled indexed bill >=3%.
2. Both direct g=(mean shuffled 24-context bill - native 24-context bill) /
   mean shuffled 24-context bill and matched excess / mean shuffled
   24-context bill >=5%.
3. G_native - nearest-rank q95(G_shuffle)>0, q05(shuffled 24-context
   bill - native 24-context bill)>0, and
   (1+# null >= observed)/1000 <=0.05.
4. No failed or omitted trial; zero decode errors; boundary assertions.

| Indexed measurement | Original | Improved |
|---|---:|---:|
| Observed off / on | 3423 / 2528 | 3349 / 2460 |
| Mean shuffled off / on | 3420.439439 / 3483.993994 | 3350.058058 / 3413.606607 |
| Observed compression vs pooled | 26.1467% | 26.5452% |
| Direct g | 27.4396% | 27.9355% |
| Matched excess / mean shuffled on | 27.5131% | 27.9045% |
| 5% matched-excess threshold (bits) | 174.1997 | 170.6803 |
| Null q95 | -54 | -55 |
| G_native - null q95 | 949 | 944 |
| q05(shuffled on - native on) | 947 | 945 |
| Decision | PASS | PASS |

No independent-seed paired confidence interval exists for a single
fixture; the reported lower bounds are conditional randomization order
statistics, not a population CI.

## Secondary standalone framing

Exact B1/B2 sequential records use the same independently decoded
canonical indexed record strings and charge header, terminator and
padding. Native sequential encoder plus independent cold sequential
decode checked the observed draw and draw 1; remaining draws' sequential
charges are the exact byte framing of independently decoded canonical
records, not a separate cold sequential decode claim for every draw.

| Sequential comparison | Statistic | Null mean | Excess |
|---|---:|---:|---:|
| Original | 888 | -64.280280 | 952.280280 |
| Improved | 888 | -64.632633 | 952.632633 |

## Evidence / reproduction

- `training/fractal/round11_shuffle_null.py`: actual code.
- `training/notebooks/fractal_round11_wire_shuffle_null_t4.ipynb`: T4
  Colab-ready notebook with preset in first cell and the frozen checked
  source/seals embedded. Exact arithmetic is CPU-bound, so T4 is not
  used to round floating-point arithmetic cells.
- `fractal_round11_shuffle_summary.json`: summary, hashes and full preset.
- `fractal_round11_shuffle_null.json.gz`: full per-draw, per-arm indexed
  wire hex, SHA256, lengths, ideal price, persistent visit counts and
  assertions for all 999 null draws plus observed. Raw JSON SHA256
  `20ef5a4c2d2605dd6d6708fdce7c9c7107e328bc94df0d1ce604af4bff5330d5`.
- 128,000 boundary-component checks and 128,000 grid reconstructions
  (1,000 streams × 2 builds × 2 arms × 32), zero errors. Indexed wires
  are valid standalone *with the declared indexed external convention*;
  joint cells have no independently serialized boundary substring.
- Local execution: 59.8 s, four CPU workers. T4 Colab itself was not run.

Run at repository root:

```sh
python -m training.fractal.round11_shuffle_null --workers 4 --output /tmp/wire-null.json
python -m unittest discover -s tests -p 'test_fractal_round11_shuffle_null.py' -v
```

The statistic-minus-null excess is an effect on the conditional D-position
randomization, not an estimate of universal compression, storage budget
transfer, or behavior on the native learner.

Independent reproducibility: extracted the notebook's embedded source archive
into a clean directory, reran all 999 null draws locally (62.5 s), and
compared full raw JSON byte-for-byte. The SHA256 matched exactly. All eight
targeted shuffle-null, matched-decoder, and matched-ablation tests passed
(11.13 s). The notebook's Drive link and result packaging were completed
after preregistration; its experimental source/preset remained unchanged.

Full repository pytest stopped at collection with the same four documented
missing-artifact errors as the matched-ablation base: three tests require
`.github/workflows/grow.yml`, one requires
`training/reports/retained-skills/work-order-cases.json`. No full-suite
pass claimed. Exact run/repeat/test logs are filed with this report.
