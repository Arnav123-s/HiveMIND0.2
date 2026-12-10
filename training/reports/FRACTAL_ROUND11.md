# Round 11 — causal boundary chains and stream-persistent KT24 (S1)

**PASS.** Full exact retention is **2,528 indexed bits** (32/32 grids, **160/160** pattern-scales), saving **170 bits** against 2,698 in round 10. The 2,560-bit budget has 32 bits left. **The calibration marker of 2,450 is NOT reached: the result is 78 bits above it.** There are zero reconstruction errors.

## Pinned experiment

Base revision `bf21dc9565f2b7f59c7178a821cff3ea8a7c6c36` (round-10 attribution); branch `codex/fractal-round11-boundary-counting`. Same `round9.streams()["S1"]`: 32 16×16 binary grids, 16 parity and 16 jagged porous walk sponges, five scales each, original slot order. Canonical fixture SHA-256:

`b3723d759bb05a7ea85da38bb2705b2dd3a0f096a2e0b3a92441ae6e8f340b93`

We regenerated the unchanged legacy candidates, round-10 KT3 and all Frozen3/Frozen24 fits from their original three populations (all, round-9 survivors, nonzero-D). Every regenerated original candidate price and fitted population/table matches the recorded round-10 measurement. The reconstructed round-10 full-retention byte envelope also matches the attribution run's SHA-256 exactly.

| Arm (same fixture and indexed budget) | Minimum full-retention charge | Score at 2,560 | Charge of budget winner | Saved vs round 10 |
|---|---:|---:|---:|---:|
| Round 10 unchanged | 2,698 | 156/160 | 2,530 | 0 |
| Add boundary-chain variants only | 2,542 | 160/160 | 2,542 | 156 |
| Add boundary chains and persistent KT24 | **2,528** | **160/160** | **2,528** | **170** |

Boundary coding alone closes the 138-bit gap. The counting alternative gives another 14 bits relative to the boundary-only arm. The combined winner uses no fitted table: all 16 jagged slots are StreamKT24; 15 use a boundary chain and slot 29 uses the zero-boundary escape. All 16 parity slots keep their original 35-bit flat plaquette records, unchanged.

Exact high-score minimum-cost frontier over offered records and the nine existing fit combinations:

| Score ≥ | 156 | 157 | 158 | 159 | 160 |
|---|---:|---:|---:|---:|---:|
| Round 10 | 2,530 | 2,564 | 2,616 | 2,686 | 2,698 |
| Boundary only | 2,384 | 2,412 | 2,464 | 2,534 | 2,542 |
| Both | 2,370 | 2,392 | 2,444 | 2,514 | **2,528** |

The complete slot-level ledgers, per-fit results, decoded scores and byte envelopes are in [fractal_round11.json](fractal_round11.json).

## Two additional candidate mechanisms, no baseline change

**Boundary.** A record in the formerly reserved `00001` namespace may combine the unchanged interior model (KT3, Frozen3 or Frozen24) with an order-1 KT chain on the existing 31 boundary differences. Encode the top line as origin plus 15 horizontal differences, then the 15 vertical differences on the left. The first symbol of each line is a fair bit; subsequent symbols use a pair of KT counts indexed by the preceding symbol on that same line. Both prior-bit contexts start fresh for each line: no source-fitted or other-line probabilities. Use the same exact integer arithmetic interval as round 10; the boundary and interior are a single shortest contained dyadic cell. This is not two separately framed cells, so no hidden boundary length, delimiter, or additional arithmetic termination is required.

**Parity escape.** The original flat plaquette mode (`0010` plus 31 uncoded differences) remains available; no new boundary chain is offered for the parity family. The old raw-boundary record itself is the escape in the allocator's per-slot choice: it costs exactly the original 35 bits, not raw + 2. The new counting record also has explicit zero/raw/coded boundary escapes (1 or 2 bits); a raw nonzero boundary is exactly 31 bits plus the selector. No parity family label is used by the decoder.

**Interior counting.** StreamKT24 uses precisely the existing 24-way causal context `8*(h+v)+4*upper_right+2*north_west+previous_D`. Initialize 24 pairs of integer weights (1,1) once before the stream, increment the weight of each decoded D by 2 (KT half-counts), and carry the state unchanged across intervening parity, fitted, local-KT and fallback records. Only selected StreamKT24 records update this state. No counter reset at a pattern boundary; no visits from an unselected candidate or from future grids. Because counting candidates are alternative records rather than an all-stream special case, a selection can mix them with frozen records, while frozen tables are charged only when referenced.

Wire tags:

| Record | Prefix | Additional boundary selector |
|---|---|---|
| CodedFrozen3 | `0000100` | none (chain implicit) |
| CodedFrozen24 | `0000101` | none (chain implicit) |
| CodedKT3 | `0000110` | none (chain implicit) |
| StreamKT24 | `0000111` | `0` all-zero, `10` raw nonzero, `11` chain |

**Allocation.** Round 11 extends the same multiple-choice round-10 objective (maximize score, then full noisy-parity retention, then minimize real charged bits and tie-break deterministically) to a history state. Each slot's concrete counting record depends on the subset of earlier jagged slots chosen as counting records; cumulative counts for that subset are deterministic. Precompute all 65,535 possible earlier-subset/current-slot candidates as actual bitstrings, choose the least-length legal escape at each state, and run the outcome DP exactly over those states with every baseline and new static candidate. A noncounting option leaves history unchanged. The DP retains only the least cost and lexicographically first plan for equal outcome/history. Table availability subsets and actual referenced table fees are evaluated, including neither fee. We enumerate scores 156–160 only: the unchanged 156-score plan is feasible, so lower scores cannot win at this budget and cannot improve the full-retention minimum. This is not a cheap independent-per-slot estimate for adaptive state; it is exact on the offered menu. Exponential history enumeration is practical on these 16 jagged slots, not a claimed scalable general optimizer.

## Actual boundary statistics

Counting the literal 31 differences per pattern (including origin) gives:

| Population | Symbols | Ones | All-zero boundaries | 00 / 01 / 10 / 11 transitions (actual per-line coding order) | Separate-chain cells, all slots |
|---|---:|---:|---:|---|---:|
| Jagged | 496 | 48 | 1 | 377 / 40 / 45 / 2 | 317 bits |
| Parity | 496 | 261 | 0 | 114 / 104 / 109 / 137 | 560 bits |

Transition counts exclude each line's first fair symbol; each group has 464 transitions and 32 initial bits. Jagged nonzero boundaries have only 2–5 ones across both lines. The estimated empirical transition probabilities are 40/417 after zero and 2/47 after one. Parity is much closer to a fair bit, with 104/218 after zero and 137/246 after one. Its separate KT boundary cells cost 64 more bits than the 496 raw bits; 15 expand, one saves a single bit. Thus the raw escape avoids expansion. The jagged gain is mainly sparsity, not proof that order-1 dependence is strong. One all-zero jagged boundary is already free in round 10 and kept free; the other 15 have separate chain-cell widths totaling 309 vs 465 raw.

## Exact charge and savings split

Positive savings mean fewer charged bits; negative savings are regressions.

| Disjoint field | Round 10 | Round 11 combined | Savings |
|---|---:|---:|---:|
| Jagged boundary payload attribution | 465 | 309 | **+156** |
| Parity raw boundary payload | 496 | 496 | **0** |
| All flags, mode tags, base prefixes | 160 | 207 | **−47** |
| Interior arithmetic + shared table | 1,577 | 1,516 | **+61** |
| **Indexed total** | **2,698** | **2,528** | **+170** |

The last row of mechanisms is **120 table bits saved − 59 additional interior arithmetic bits = +61 net**. Specifically, interior arithmetic goes 1,457 → 1,516; shared tables 120 → 0. The tag/flag change is 144 → 176 mode/base-prefix bits (+32 charged), and 16 → 31 boundary flags (+15 charged). All 560 parity record bits are unchanged; jagged inclusive charge goes 2,138 → 1,968.

For a joint-cell coded boundary, the exact integer attribution is the shortest contained dyadic cell width immediately after the boundary symbols; the remaining final cell width belongs to the interior. This allocates every actual final-cell bit exactly once. There is no independently serialized boundary cell on wire, and the split can move a little termination cost between buckets; total charge is exactly the wire length, not an ideal likelihood. In the boundary-only arm the boundary and parity charges are 309 and 496, flags/tags 175, interior 1,442 and table 120 (sum 2,542). In the combined arm the boundary attribution stays fixed; saving 120 table bits costs 74 additional attributed interior bits and 32 additional flag/tag bits relative to boundary-only (+14 net).

## Effective interior parameter count

**24 active Bernoulli contexts / 48 scalar counts**, with zero transmitted parameter bits. All 24 contexts were visited, with 3,600 D visits in total (16 × 225). Counts below exclude the initial KT half-counts; the actual odds weights are 2*n+1. These are computed from the independently decoded byte streams and checked against another traversal of the reconstructed grids.

| Context index | D=0 | D=1 | Visits |
|---:|---:|---:|---:|
| 0 | 1635 | 29 | 1664 |
| 1 | 96 | 3 | 99 |
| 2 | 541 | 49 | 590 |
| 3 | 95 | 9 | 104 |
| 4 | 103 | 26 | 129 |
| 5 | 7 | 1 | 8 |
| 6 | 101 | 26 | 127 |
| 7 | 28 | 3 | 31 |
| 8 | 80 | 77 | 157 |
| 9 | 48 | 46 | 94 |
| 10 | 99 | 88 | 187 |
| 11 | 57 | 60 | 117 |
| 12 | 22 | 17 | 39 |
| 13 | 17 | 2 | 19 |
| 14 | 17 | 23 | 40 |
| 15 | 21 | 17 | 38 |
| 16 | 1 | 22 | 23 |
| 17 | 3 | 38 | 41 |
| 18 | 1 | 24 | 25 |
| 19 | 0 | 33 | 33 |
| 20 | 0 | 13 | 13 |
| 21 | 0 | 9 | 9 |
| 22 | 0 | 4 | 4 |
| 23 | 2 | 7 | 9 |

## Reconstruction and reproducibility

The stored winner's record lengths in original slot order are:

`117 35 35 174 157 93 35 35 35 112 141 35 35 123 137 35 35 35 35 35 120 102 150 95 35 132 104 35 35 76 35 135`

The winner is decoded from the immutable byte envelope, with no source/grid information, choices, family labels, fitted probabilities, or pre-trained state passed to the decoder. The decoder derives all required fitted tables from record prefixes (none in the winner), initializes KT state itself, and reconstructs each line and grid from causal decoded symbols. The score check subsequently compares 8,192 reconstructed cells and all 10,912 block counts at five scales against the pinned source: **zero errors**, 32/32 exact grids. Encode→decode→reframe yields identical bytes. All 160 nominal scales are recovered at the budget as well as full retention.

- Indexed charge: **2,528** record bits + **0** table bits.
- Standalone physical charge: **2,784 bits / 348 bytes**, including 256 directory bits and zero pad bits. Round 10's corresponding standalone charge was 2,960 bits (2,698 indexed + 256 directory + 6 padding). Comparing standalone cost against the indexed budget would be a different contract; no new framing is left out of indexed accounting.
- Winner byte SHA-256: `a0e97efee0ef83cb444f896c50a5b5f7d08a144300cf6509dd9c02da426d6abf`.
- Round-10 full-replay byte SHA-256: `81da1858b76c3f72c8bc64f275299de04e73671ec2cd96b230ecf8b8dfe90cad`.

Run from the repo root, using separate processes:

```sh
.venv/bin/python -m training.fractal.round11 --measurement /tmp/fractal11-a.json
.venv/bin/python -m training.fractal.round11 --measurement /tmp/fractal11-b.json
cmp /tmp/fractal11-a.json /tmp/fractal11-b.json
sha256sum /tmp/fractal11-{a,b}.json
.venv/bin/python -m pytest -q tests/test_fractal*.py
```

Two fresh runs, exit 0 both: **byte-identical entire measurement JSON** (including every stored stream hex, every record ledger and scenario frontier, not just a rounded score). `cmp` exit 0. Both canonical measurement SHA-256: `906f9e9996a7a2d0496d88dca20ddf0d671c9a9ebe44d4278f53444a144d57f2`. Both file SHA-256: `6860f45ee19213a48155702d8e320faf5ce17f23c5f8372c0d888e4f2510d29a`. The committed JSON is the first file unchanged.

## Tests

Independent Fraction arithmetic references, malformed input checks, separate encoder/decoder replay, cross-record state, fixed legacy envelope compatibility, table framing, an independent exhaustive allocator check with mixed modes and table charges, and re-decoding the committed measured bytes are covered by the new tests.

```text
COMMAND: .venv/bin/python -m pytest -q tests/test_fractal*.py
................................................................ [ 27%]
.......................................................... [ 51%]
........................................................................ [ 81%]
...........................................                              [100%]
237 passed, 166 subtests passed in 135.40s (0:02:15)

EXIT_CODE: 0
```

The suite above collected all 223 pre-existing fractal tests and 14 new tests. The report-replay test was then added after both measurement files matched; all 15 round-11 tests including that replay passed together:

```text
COMMAND: .venv/bin/python -m pytest -q tests/test_fractal_round11*.py
...............                                                          [100%]
15 passed in 0.55s

EXIT_CODE: 0
```

The full project test suite still has the same four collection failures documented in the round-10 report: the pinned base does not track `.github/workflows/grow.yml` or `training/reports/retained-skills/work-order-cases.json`. This is not a full-suite pass. No unrelated files were fabricated or restored to suppress the errors.

```text
COMMAND: .venv/bin/python -m pytest -q tests

==================================== ERRORS ====================================
__________________ ERROR collecting tests/test_gate_split.py ___________________
tests/test_gate_split.py:10: in <module>
    FLOW = yaml.safe_load((ROOT / ".github" / "workflows" / "grow.yml").read_text())
                          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_local.py:548: in read_text
    return PathBase.read_text(self, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_abc.py:632: in read_text
    with self.open(mode='r', encoding=encoding, errors=errors, newline=newline) as f:
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_local.py:539: in open
    return io.open(self, mode, buffering, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
E   FileNotFoundError: [Errno 2] No such file or directory: '/workspace/HiveMIND0.2/.github/workflows/grow.yml'
_____________________ ERROR collecting tests/test_hours.py _____________________
tests/test_hours.py:16: in <module>
    FLOW = yaml.safe_load((ROOT / ".github" / "workflows" / "grow.yml").read_text())
                          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_local.py:548: in read_text
    return PathBase.read_text(self, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_abc.py:632: in read_text
    with self.open(mode='r', encoding=encoding, errors=errors, newline=newline) as f:
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_local.py:539: in open
    return io.open(self, mode, buffering, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
E   FileNotFoundError: [Errno 2] No such file or directory: '/workspace/HiveMIND0.2/.github/workflows/grow.yml'
________________ ERROR collecting tests/test_slice_deadline.py _________________
tests/test_slice_deadline.py:16: in <module>
    FLOW = yaml.safe_load((ROOT / ".github" / "workflows" / "grow.yml").read_text())
                          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_local.py:548: in read_text
    return PathBase.read_text(self, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_abc.py:632: in read_text
    with self.open(mode='r', encoding=encoding, errors=errors, newline=newline) as f:
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_local.py:539: in open
    return io.open(self, mode, buffering, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
E   FileNotFoundError: [Errno 2] No such file or directory: '/workspace/HiveMIND0.2/.github/workflows/grow.yml'
__________________ ERROR collecting tests/test_talk_saved.py ___________________
tests/test_talk_saved.py:12: in <module>
    CASES = json.loads((ROOT / "training/reports/retained-skills/work-order-cases.json").read_text())
                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_local.py:548: in read_text
    return PathBase.read_text(self, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_abc.py:632: in read_text
    with self.open(mode='r', encoding=encoding, errors=errors, newline=newline) as f:
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_local.py:539: in open
    return io.open(self, mode, buffering, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
E   FileNotFoundError: [Errno 2] No such file or directory: '/workspace/HiveMIND0.2/training/reports/retained-skills/work-order-cases.json'
=========================== short test summary info ============================
ERROR tests/test_gate_split.py - FileNotFoundError: [Errno 2] No such file or...
ERROR tests/test_hours.py - FileNotFoundError: [Errno 2] No such file or dire...
ERROR tests/test_slice_deadline.py - FileNotFoundError: [Errno 2] No such fil...
ERROR tests/test_talk_saved.py - FileNotFoundError: [Errno 2] No such file or...
!!!!!!!!!!!!!!!!!!! Interrupted: 4 errors during collection !!!!!!!!!!!!!!!!!!!!
4 errors in 7.44s

EXIT_CODE: 2
```

## Disclaimer

- This pass rests on the original indexed slot-storage contract (known side, count, slot identity and framed bit lengths) and precisely the pinned S1 fixture, original slot order, candidate menu and nominal scale metric. The standalone envelope pays the actual byte-length directory and padding; it does not fit in 2,560 physical bits. Runtime counter memory, random-access checkpointing of adaptive state, addressing hardware and error correction are not part of the contract.
- The encoder knows the fixture families for candidate eligibility; the decoder does not. The KT24 state is for selected counting records only, and parity retains its deterministic no-defect law. Different stream orders or mixtures may alter adaptive cost. Boundary counters are deliberately local to each line. Jagged sparsity is an observation on this fixture, not a transferable law inferred from held-out tests.
- Exactness of the high-score DP is only over the offered finite candidates and three existing fitted populations per frozen model. It is not a lower bound on all compression methods, all table fits, or unenumerated formats. The boundary/interior split uses the incremental shortest-cell width convention; the joint record total, not the attribution between two fields, is invariant.
- Silent risks remain: a bug shared by the encoder and decoder, incorrect candidate/state enumeration, a mischarged header or implicit framing assumption, mistaken fixture identity, or misapplied scale scoring could make the result look better than it is. The independent decoder, exact interval references, exhaustive small-state allocator tests, original full-envelope hash, byte-identical reruns and decoded count checks reduce these risks but do not eliminate them. Independent implementations, larger and unseen streams, mixed/lossy or reordered records, and measurement of real indexed-memory overhead could falsify the claim. The unrelated missing fixtures prevent declaring full-project regression success.
