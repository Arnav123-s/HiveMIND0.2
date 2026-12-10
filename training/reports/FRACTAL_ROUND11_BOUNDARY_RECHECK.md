# Round 11 — persistent boundary KT recheck (S1)

**The direction of the claim holds, but its predicted total does not.**
The unchanged round-11 winner costs 2,528 indexed bits. Adding one
persistent difference-counter candidate lowers the exact full-retention
minimum to **2,460 indexed bits**, not approximately 2,437: −68 bits
(2.69%), 23 bits above the claim and 10 above the 2,450 calibration marker.
At the 2,560 indexed budget: **160/160 pattern-scales**, 100 bits spare,
32/32 exact grids, zero reconstruction errors. The equivalent actual
sequential byte log is **2,472 bits / 309 bytes**, with no directory.

## 1. Audit the original 309 bits first

Pinned base: `2027e3d38a1ec8bd418ab8f772c6a2eb6e56c091` on
`codex/fractal-round11-boundary-counting`. The fixture is the original
ordered `round9.streams()["S1"]`: 32 16×16 binary grids (16 jagged,
16 parity), exactly five nominal scales per grid. Canonical fixture SHA-256:
`b3723d759bb05a7ea85da38bb2705b2dd3a0f096a2e0b3a92441ae6e8f340b93`.

Read the committed `fractal_round11.json` combined/full byte envelope
(SHA-256 `a0e97efee0ef83cb444f896c50a5b5f7d08a144300cf6509dd9c02da426d6abf`),
decode it without the fixture, reconcile each existing record ledger and
compare the recovered grids and counts with the fixture. Relevant code:
`round7_codec.transform` defines the symbols; `round11_codec._boundary_encode`,
`_encode` and `ledger` define the boundary charge;
`round11_stream.decode_stream` defines the framing.

Each transformed boundary has 31 binary symbols:
`grid[0][0]` (one actual origin), then 15 horizontal top-border XOR
differences, then 15 vertical left-border XOR differences. No other
absolute border values are transmitted. The origin anchors both lines;
the left line omits it. Across the 16 jagged grids these are 496 symbols
with 48 ones: **16 origins with 5 ones + 480 differences with 43 ones**.

But slot **29** has all 31 symbols zero. The existing StreamKT24 zero
selector already represents them; no boundary-cell bits are charged for
this slot. The 309 attributed bits cover 15 coded boundaries, hence
**15 origins (5 ones) + 450 differences (43 ones)**, not the 480 diffs
in the claim. The other 15 slots use the existing per-line chain model:

* Top (16 symbols including the origin): first symbol fair (1 bit
  exactly); then 15 KT transitions conditioned on previous symbol.
* Left (15 differences): first difference fair (1 bit of likelihood);
  then 14 KT transitions conditioned on previous difference.
* Both contexts start from KT half-counts independently on each line.
  A fresh joint interval is used for every record.

| Component of the attributed boundary charge | Bits |
|---|---:|
| 15 origins, one fair bit each | 15 exactly |
| 15 first-left differences, fair likelihood | 15 exactly |
| 435 remaining difference symbols, conditional KT likelihood | 264.756996974894 |
| Dyadic shortest-cell containment excess over ideal likelihood | 14.243003025106 |
| **Total boundary-cell attribution** | **309 exactly** |

Equivalently the exact integer split is 15 origin bits (each fair origin
halves the interval and hence contributes precisely one bit of shortest
cell width) and 294 attributed difference-cell bits. The 15 first-left
bits and 435 transitions contribute a combined ideal difference cost of
279.756996974894 bits; the 14.243003025106 extra bits are the aggregate
integer cell-width rounding/containment charge. They are not a serialized
header. The attribution is the width of the shortest dyadic cell after
the boundary symbols; the remaining width of the single joint cell is
assigned to the interior. There is no separately stored boundary cell,
per-line length/header, per-pattern boundary-length header, table of
probabilities, raw complete border, delimiter or separately transmitted
terminator **inside the 309 bits**.

The original 16 jagged records have 112 mode-tag bits (16 × 7) and
31 boundary selectors (15 × 2 + 1 zero selector) **outside** the 309,
and 1,516 attributed interior bits. The complete arithmetic is:

| Indexed field | Original bits |
|---|---:|
| Parity (16 × 35-bit flat plaquette, including 496 raw boundary bits) | 560 |
| Jagged tags and boundary selectors | 143 |
| Jagged boundary | 309 |
| Jagged interior | 1516 |
| Shared tables | 0 |
| **Total** | **2528** |

The original physical byte envelope charges another 256 directory bits
(8 per slot) and zero padding, totaling 2,784 physical bits. That
directory is not in the indexed charge or in the 309.

## 2. Recompute the three KT prices on the actual symbols

For a binary group of length \(n\), with \(k\) ones and prior
Beta(1/2,1/2), the sequence probability telescopes to
\(B(k+1/2,n-k+1/2)/B(1/2,1/2)\). Thus its ideal cost is

```text
L(n,k) = [lgamma(n+1) + 2*lgamma(1/2)
          - lgamma(k+1/2) - lgamma(n-k+1/2)] / ln(2).
```

Use the decoded symbols in original slot/line order. For one persistent
counter the probability depends on total counts; for resets, sum this
formula on the **actual** per-pattern or per-line counts. A difference
line contains 15 symbols. These are ideal likelihood bits of an order-0
KT counter, not integer wire lengths or the current order-1 chain model.

| Population/model input | Symbols | Ones | Persistent | Restart per pattern | Restart per line |
|---|---:|---:|---:|---:|---:|
| All jagged differences (claim population) | 480 | 43 | **213.618183** | **246.382043** | **259.605192** |
| Only the coded nonzero boundaries' differences | 450 | 43 | 209.370414 | 243.096839 | 254.022765 |
| All jagged boundaries, including origins | 496 | 48 | 232.312640 | 264.434520 | 276.962381 |
| Coded nonzero boundaries, including origins | 465 | 48 | 227.557368 | 261.125856 | 271.334150 |

For the rows including origins the top line contains 16 symbols. These
last two rows are diagnostics in which even origin is assigned to the KT
counter, not the proposed wire. The persistent 213.6 arithmetic **is
correct** for 480 diffs/43 ones; the claimed 258 and 277 do not match
the ideal reset costs on that population. All three ideal prices are
below 309, but 309 is the charge for a **different symbol population**,
a different model, and integer cell widths. In particular 277 is close
to the ideal *including* all origins. The count alone suffices for the
persistent price, not for the two reset prices.

As a separate exact integer diagnostic, one global shortest dyadic cell
for the 480 origin-free differences has width 215. With counters retained
but a shortest cell for each pattern it is 230; with a fresh counter and
separate cells for each pattern or each line it is 261 or 281. For the
450 coded differences alone the corresponding widths are 210, 225, 257,
275. These are alternate framing experiments, not the actual joint
boundary/interior wire. The last two are close to the quoted reset
prices only by changing the charged population and pricing convention.

**Same-history gate before allocation:** Price the *same* 16 jagged
records (and unchanged parity), with the same interior KT24 history and
same tag/selector width for each nonzero boundary, using one fair origin
then a single persistent pair of KT counts for the remaining 30
differences. Maintain that pair even across the zero escape: its 30
zeros are known from the decoded selector so train the pair at no
additional payload cost. The nonzero records' actual conditional
difference likelihood is 209.391736396381 bits, plus 15 fair origin bits
= 224.391736396381. Their attributed shortest-cell widths sum to 240:
15.608263603619 bits of containment excess. Joint-cell interior
attribution is 1,517, one bit more than before (the partition can move
a bit of cell rounding). Headers are still 143 and parity still 560.
The exact same-history wire cost is 2,460, a material 68-bit saving, so
the extra candidate is justified. The claim predicted a 91-bit saving:
it omitted both origin and real per-record dyadic containment costs and
compared against an already-free zero boundary, so its subtraction is
not a wire comparison.

## 3. Run the one additional allocator candidate

`StreamKT24Boundary` is an equal-header-width alternative to the old
StreamKT24 coded-boundary branch: its full tag is **011000000** (9 bits,
equal to 7 + 2 on the old coded record). Prefix `0110` was impossible
as a valid round-9 hybrid: `01` hybrid, `1` gamma of 1 (zero flips),
then `0` where a valid hybrid base prefix must begin with 1. Using a
fixed nine-bit tag rather than a shorter unused tag isolates the
boundary change from tag savings. It encodes the origin fair and all
30 differences with a single adaptive KT pair, then exactly the old
24-context causal interior model in the same joint shortest contained
dyadic cell. The all-zero boundary retains the original zero escape.

The additional pair starts at (1,1) odd KT weights, updates by +2 for
each known difference in physical stream order, and is shared by all
selected counting records, old or new. Old counting chain/raw/zero
records have the same bits as before; their reconstructed differences
can train the boundary counter deterministically. Static/frozen/raw
(noncounting) and parity choices do not train it. No source-dependent
labels, counts, tables or checkpoint data are fed to the decoder. Since
all counting alternatives for one slot have identical future state and
score, only the shortest actual record at that history is needed
(ties keep old counting records). The old subset DP still enumerates
all 65,535 counting-history/current-slot combinations and all nine
existing frozen-fit scenarios without a beam; each stored history just
adds a boundary pair. No other candidate, table fit, slot order,
objective, indexed storage contract or score changes. The original
round-11 entry point continues to default to the original menu.

| Result | Round 11 | Recheck | Saving |
|---|---:|---:|---:|
| Jagged boundary attributed bits | 309 | 240 | 69 |
| Jagged interior attributed bits | 1516 | 1517 | −1 |
| Jagged tags/flags | 143 | 143 | 0 |
| Parity records | 560 | 560 | 0 |
| Shared tables | 0 | 0 | 0 |
| **Full retention indexed** | **2528** | **2460** | **68** |
| Score at 2,560 | 160/160 | 160/160 | — |
| Indexed bits unused at that budget | 32 | 100 | +68 |

The allocator (not merely the forced trial) picks all 15 new nonzero
candidates, the unchanged zero at slot 29, and the same 16 flat
parity records. Full and budget winners are identical.
All nine frozen-fit scenarios return the same combined optimum, no
fitted table transmitted. Exact high-score frontier (bits at score ≥):

| Minimum score | 156 | 157 | 158 | 159 | 160 |
|---|---:|---:|---:|---:|---:|
| Original round 11 | 2370 | 2392 | 2444 | 2514 | 2528 |
| One additional candidate | 2308 | 2327 | 2379 | 2449 | **2460** |

| Jagged slot | Origin | Top ones | Left ones | Old attributed boundary | New attributed boundary | Old record | New record |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 2 | 17 | 16 | 117 | 115 |
| 3 | 0 | 3 | 2 | 27 | 24 | 174 | 170 |
| 4 | 1 | 3 | 1 | 25 | 19 | 157 | 152 |
| 5 | 0 | 2 | 0 | 18 | 14 | 93 | 89 |
| 9 | 0 | 2 | 0 | 17 | 13 | 112 | 108 |
| 10 | 0 | 0 | 3 | 19 | 16 | 141 | 139 |
| 13 | 1 | 1 | 1 | 20 | 13 | 123 | 116 |
| 14 | 1 | 1 | 2 | 23 | 16 | 137 | 130 |
| 20 | 0 | 2 | 0 | 17 | 13 | 120 | 116 |
| 21 | 0 | 4 | 0 | 20 | 19 | 102 | 101 |
| 22 | 1 | 1 | 1 | 20 | 13 | 150 | 144 |
| 23 | 0 | 0 | 2 | 17 | 13 | 95 | 91 |
| 25 | 0 | 2 | 2 | 23 | 19 | 132 | 128 |
| 26 | 0 | 2 | 1 | 23 | 16 | 104 | 97 |
| 29 | 0 | 0 | 0 | 0 | 0 | 76 | 76 |
| 31 | 1 | 2 | 1 | 23 | 16 | 135 | 128 |

Independent reconstruction of every grid and all 10,912 block counts
at five scales succeeds (8,192 cells), zero reconstruction errors.
Decoder-side count checks: interior 3,600 visits/24 contexts, boundary
480 visits (437 zeros/43 ones), 0 parameter bits transmitted.
The new indexed winner's byte envelope is 2,720 physical bits (2,460
record bits + 256 directory + 4 pad), 340 bytes. SHA-256
`dafd3111b1dc3c491be63e093168e72c16664a0440c9ac4305c6693d7c518f4a`.

### Sequential standalone log (no per-record directory)

This is an actual independently parsed byte envelope for the selected
full-retention alphabet, not a subtraction of an existing directory.
One version byte `B1` declares the known 16×16 geometry, five complete
scales, flat plaquette and the two counting record types, no fitted
tables; records are concatenated unchanged and each begins with 0.
Flat plaquette is fixed at 35 bits. The counting shortest dyadic cells
are self-delimiting given the already-decoded state and known symbol
count: the reader extends the prefix until the cell is entirely inside
the interval for a complete decoded record. A shorter valid prefix
would overlap the true interval and violate shortest-cell minimality.
Canonical re-encoding checks that first admissible cell. One 1 bit
at a record boundary terminates the log, then necessary zero byte pad.
No slot count, per-record lengths, or family labels supplied to the
decoder. The sequential reader is for this restricted alphabet only,
not arbitrary legacy hybrid/fallback/frozen records.

| Sequential charge | Bits |
|---|---:|
| Record payload, exactly the same records | 2460 |
| Container header | 8 |
| Terminator | 1 |
| Byte padding | 3 |
| Per-record directory | 0 |
| **Total standalone physical** | **2472 / 309 bytes** |

SHA-256 `a9bd999134d381f399e0f54877bd4e69b402febf543fff7aadaa57fef34d9939`.
Sequential reader reconstructs all 32 grids, 160/160 scales, zero
errors; byte-derived record strings match indexed ones exactly, and
decode→reframe produces identical bytes. For comparison this same
restricted log format represents the original 2,528-bit winner in
2,544 physical bits (8+1+7 overhead). No per-record addressability is
claimed for the sequential log.

### Verification and reproducibility

Run from repo root, separate fresh processes:

```sh
.venv/bin/python -m training.fractal.round11_recheck --measurement /tmp/fractal11-recheck-a.json
.venv/bin/python -m training.fractal.round11_recheck --measurement /tmp/fractal11-recheck-b.json
cmp /tmp/fractal11-recheck-{a,b}.json
sha256sum /tmp/fractal11-recheck-{a,b}.json
.venv/bin/python -m pytest -q tests/test_fractal*.py
```

Both measurement commands exit 0, cmp exit 0, matching the entire
measurement JSON including both envelopes, counts, ledgers and scenario
frontiers, not merely summary values:

```text
/tmp/fractal11-recheck-a.json: 2460 indexed bits, 160/160 at 2560, 2472 sequential bits, SHA256 026d738018709f8fb2f9097e7453a0886ade42baa0bb5282966482547cf3f362
/tmp/fractal11-recheck-b.json: 2460 indexed bits, 160/160 at 2560, 2472 sequential bits, SHA256 026d738018709f8fb2f9097e7453a0886ade42baa0bb5282966482547cf3f362
cf3ec474df56fbdef520ca0607b9c0b9fc4c522a541e06877278af93730e4201  /tmp/fractal11-recheck-a.json
cf3ec474df56fbdef520ca0607b9c0b9fc4c522a541e06877278af93730e4201  /tmp/fractal11-recheck-b.json
```

The first file is committed unchanged as
[fractal_round11_boundary_recheck.json](fractal_round11_boundary_recheck.json).
It includes the audited original per-slot ledger/prices, exact score and
full/budget records, all scenarios, and actual indexed and sequential
hex. The new tests independently reconstruct the exact Fraction
probability interval, check subset histories and mixed old/new records,
exercise bad-cell transactional rejection, and compare standalone
payload and indexed replay.

Original menu compatibility check: regenerated the complete original
round-11 measurement using its unchanged default entry point, compared
to the committed file, byte identical (including all original arms and
frontiers):

```text
COMMAND: .venv/bin/python -m training.fractal.round11 --measurement /tmp/fractal11-original-replay.json
/tmp/fractal11-original-replay.json: pass, 2528 indexed bits, 160/160 at 2560, SHA256 906f9e9996a7a2d0496d88dca20ddf0d671c9a9ebe44d4278f53444a144d57f2
COMMAND: cmp training/reports/fractal_round11.json /tmp/fractal11-original-replay.json
ORIGINAL_REPLAY_CMP_EXIT:0
```

All existing and new fractal tests:

```text
COMMAND: .venv/bin/python -m pytest -q tests/test_fractal*.py
................................................................ [ 25%]
.......................................................... [ 49%]
........................................................................ [ 78%]
.....................................................                    [100%]
247 passed, 166 subtests passed in 137.34s (0:02:17)
EXIT_CODE:0
```

Entire project test invocation, as required by the repository contract:
collection fails on the same two absent, unrelated inputs as the
original round-11 report. Neither file exists in the pinned git tree
(`git ls-tree` returns no paths). No unrelated fixtures or code were
modified to mask the failures. Full-project success is not claimed.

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
4 errors in 7.23s
EXIT_CODE:2
```

## Disclaimer

This result rests on the exact S1 fixture hash, fixed geometry and order,
original menu/table populations, same nominal scoring and indexed
record-length contract. The ideal likelihood calculation uses symmetric
KT half-counts; the actual charge is an integer contained dyadic cell.
Boundary/interior attribution is a convention on a joint cell, not two
separate wire fields, and the zero selector trains only already-known
differences. The exhaustive allocator claim is only for the finite
offered candidates, scores ≥156, and existing fit populations, not a
universal compression limit or evidence of learning on unseen grids.
The sequential charge is for the explicit B1 full-retention alphabet,
not a general self-delimiting encoding of every legacy mode; the indexed
charge excludes directory/addressing and both charges exclude runtime
counter memory, random-access checkpoints, CPU, error correction,
checksums and codec/decoder program storage. A shared encoder/inverse
geometry bug, mistaken fixture or score, incorrect history enumeration
or candidate eligibility, misattributed or omitted framing, or common
assumptions in the tests could silently overstate the improvement. A
separate exact rational reference, independent count replay, full
old-menu byte match and repeated measurements reduce but cannot abolish
those risks. Different stream compositions/order, held-out patterns,
larger sizes, memory-accounting rules and corrupted logs may behave
differently; the unrelated full-project collection failure remains.
