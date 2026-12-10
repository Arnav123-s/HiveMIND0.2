# Round 11 — charged interior-context gain (S1)

**A − B = 2,528 − 3,307 = −779 indexed bits.** Context saves **779 charged bits** at full retention (23.6% of the no-context bill), and raises retention at the 2,560-bit indexed budget from **147/160 to 160/160**. These are lengths of actual selected records plus their required tables, not the earlier 639/829 likelihood-only figures. The standalone byte-envelope difference is −784 physical bits.

## Pinned experiment and hard gate

- Base: `2027e3d38a1ec8bd418ab8f772c6a2eb6e56c091` (`codex/fractal-round11-boundary-counting`). New branch: `codex/fractal-round11-interior-gain`.
- Fixture: unchanged `round9.streams()["S1"]`, 32 binary 16×16 grids (16 parity, 16 jagged porous walk sponges), original slot order and five nominal scales. Canonical SHA-256 `b3723d759bb05a7ea85da38bb2705b2dd3a0f096a2e0b3a92441ae6e8f340b93`.
- Before writing or pricing B, the unmodified round-11 measurement was regenerated: **2,528 indexed bits, 160/160 at 2,560**, 32/32 grids and zero reconstruction errors. `cmp` against the committed `fractal_round11.json` returned 0; file SHA-256 `6860f45ee19213a48155702d8e320faf5ce17f23c5f8372c0d888e4f2510d29a`. Canonical measurement SHA-256 `906f9e9996a7a2d0496d88dca20ddf0d671c9a9ebe44d4278f53444a144d57f2`. Full and budget wire SHA-256 `a0e97efee0ef83cb444f896c50a5b5f7d08a144300cf6509dd9c02da426d6abf`.
- Each new measurement reruns the entire A experiment and checks these original totals and hashes **before entering B**; any divergence stops the run.

## Single-variable control

**A:** exactly the round-11 combined arm: the legacy lossless/fallback options, original KT3/Frozen3/Frozen24 alternatives, boundary-chain alternatives and stream-persistent KT24. The winner chooses the original 16 flat parity records (35 bits each) and 16 persistent contextual records (15 chain boundaries, one zero escape). The only interior state in its chosen counting records is the original 24 causal KT pairs, initialized once and advanced by selected records alone; total 3,600 visits.

**B:** use the same round-11 pipeline and exact integer arithmetic coder; replace the interior context index by constant 0 in **all** contextual arithmetic candidates, including the local KT, frozen, boundary-coded, and stream-persistent alternatives. This follows the existing round-10 `force_single` control rather than leaving a contextual candidate to win in the purported no-context arm. The persistent rate is a single symmetric KT pair with the same +2 weight updates; its prior is initialized once, and it advances only on selected persistent records. The other 23 reserved pairs remain untouched. Frozen fits use the same three populations and five-bit quantization as A, pooled into entry 0; the format retains the original 15/120-bit table widths (unused entries stay at the original midpoint). No altered table framing or shorter control-only selector. In fact neither selected winner transmits any tables.

The mode and boundary selectors, raw/zero/chain escapes, local chain transition probabilities, joint shortest contained dyadic cell and exact termination, indexed lengths, candidate eligibility, seven legacy records per slot, scale scoring and allocator objective/tie-break are unchanged. All old B candidate prices and table populations/entries match the already committed round-10 single-state control. The two arms have separately configured encoders/decoders (`force_single=False/True`); as in round 10, this is a fixed configuration of the experiment, not a new uncharged per-record choice. Records are never mixed across A and B. The decoder receives only the wire bytes, fixed geometry/count and configured coder; it is not given source grids, selected histories, families, fits or source-side counts.

B is offered its **own** entire candidate menu in each of the nine original fit scenarios, and the same stateful allocator reselects records. There is no forced one-to-one match of selected modes or greedy updating from an unselected candidate. The earlier-subset history costs are recomputed as actual bitstrings for each of the 65,535 jagged history/slot combinations. The table fees are charged when referenced. The A high-score cutoff of 156 is not valid in B: an exact static solve establishes a feasible B score of 147 (2,549 bits), so the unchanged history DP enumerates 147–160. Any lower score cannot win the budget, nor affect full retention. The minimum frontier across the nine scenarios is:

| Score ≥ | 147 | 148 | 149 | 150 | 151 | 152 | 153 | 154 | 155 | 156 | 157 | 158 | 159 | 160 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B indexed bits | 2,548 | 2,600 | 2,656 | 2,708 | 2,766 | 2,818 | 2,876 | 2,928 | 2,996 | 3,048 | 3,118 | 3,174 | 3,244 | 3,307 |

## Charged results

| Configuration | Full retention | Score at 2,560 | Indexed bits used at budget | Full exact grids | Exact grids at budget |
|---|---:|---:|---:|---:|---:|
| A — persistent context | **2,528** | **160/160** | 2,528 | 32/32 | 32/32 |
| B — no interior context | **3,307** | **147/160** | 2,548 | 32/32 | 26/32 |
| A − B | **−779** | **+13 scales** | −20 | 0 | +6 |

Zero reconstruction errors in either full-retention stream and for every recoverable cell/count in either budget stream. B at budget has one fallback1 and five fallback2 records: the 13 omitted nominal scales are unretained, not erroneous reconstructions. Both configurations keep all 16 original flat parity records.

Full retention charge split (bits):

| Disjoint field | A | B | A − B |
|---|---:|---:|---:|
| Boundary payload (parity + jagged) | 805 | 745 | +60 |
| Interior arithmetic cells, including termination | 1,516 | 907 | +609 |
| Shared probability tables | 0 | 0 | 0 |
| Flags/tags (mode, base, boundary, defect selectors) | 207 | 172 | +35 |
| Other legacy interior fields (non-arithmetic; detailed below) | 0 | 1,483 | −1,483 |
| **Indexed total** | **2,528** | **3,307** | **−779** |
| Standalone length directory | 256 | 256 | 0 |
| Standalone zero padding | 0 | 5 | −5 |
| **Actual physical envelope** | **2,784 (348 bytes)** | **3,568 (446 bytes)** | **−784** |

At the indexed-budget optimum:

| Disjoint field | A | B |
|---|---:|---:|
| Boundary payload | 805 | 623 |
| Interior arithmetic cells | 1,516 | 334 |
| Shared tables | 0 | 0 |
| Flags/tags | 207 | 144 |
| Other legacy payload and parameter fields | 0 | 1,447 |
| **Indexed total** | **2,528** | **2,548** |
| Standalone directory | 256 | 256 |
| Standalone padding | 0 | 4 |
| **Actual physical envelope** | **2,784 (348 bytes)** | **2,808 (351 bytes)** |

`Other legacy` is necessary because B **does not** choose an arithmetic record in every jagged slot. At full retention, B selects 18 plaquette (16 flat parity, 2 jagged), 8 hybrid, 4 persistent single-rate KT and 2 coded local single-rate KT records. The full B legacy field bill is 508 defect payload + 626 exception payload + 62 flip-count + 257 Rice-gap payload + 30 Rice-parameter + 0 defect-count = 1,483 bits. At budget it is 460 defect payload + 493 exception payload + 51 flip-count + 422 fallback payload + 21 Rice-parameter + 0 defect-count = 1,447 bits. Defect-selector bits (8 full, 7 budget) are included in flags/tags. The B full persistent rate advances on slots 4, 14, 22, 31 only, giving (709 zero, 191 one) visits in context 0, no visits elsewhere. At budget it advances on slots 0, 23, 29 only, giving (604 zero, 71 one). These counts are independently checked from decoded grids.

For a joint boundary/interior cell, the integer boundary attribution is the shortest contained cell width immediately after boundary symbols, as in round 11; the remaining width (including final termination) is interior arithmetic. No second boundary cell or delimiter is serialized. B's different selected encodings move some bits among buckets; the invariant result is the **total** optimized indexed charge. In particular A's actual arithmetic field is *larger* than B's, while eliminating B's legacy interior bill; the 779-bit advantage is the net fully charged menu advantage, not a 779-bit reduction of the arithmetic column in isolation.

The original indexed budget treats slot identity and bit-length framing as externally supplied. The physical rows explicitly account for the unchanged 32×8-bit directory and byte padding; neither full stream fits a literal 2,560-bit standalone byte envelope. No new framing is excluded from the indexed contract.

## Reproduction and checks

The complete [measurement JSON](fractal_round11_interior_gain.json) includes each winner's byte envelope (hex and SHA-256), exact per-record widths and disjoint ledgers, decoded per-slot scores and scale-count coverage, table charges, context visits, all nine B scenarios/frontiers, and the signed full-retention delta.

Wire hashes:

- A full/budget: `a0e97efee0ef83cb444f896c50a5b5f7d08a144300cf6509dd9c02da426d6abf`.
- B full: `92bf5c56010f04804561ea6be474517225138cc451bea10702f68542a0e163e1`.
- B budget: `8b740d05e06530814cf5cc839f8fa1f52226556e6af2f078c03e3fce468f7cad`.

Independent exhaustive subset check: enumerate all 2^16 possible counting-selected subsets, sum the actual history-conditioned counting prices, min-plus-convolve the static score-loss alternatives for their complements, and check all nine fit scenarios/four table allowances with table charges. This reproduces B's full and budget optima and every 147–160 frontier entry above without calling the history optimizer DP.

From the repository root:

```sh
.venv/bin/python -m training.fractal.round11_interior_gain --measurement /tmp/fractal11-interior-gain-final-a.json
.venv/bin/python -m training.fractal.round11_interior_gain --measurement /tmp/fractal11-interior-gain-final-b.json
cmp /tmp/fractal11-interior-gain-final-a.json /tmp/fractal11-interior-gain-final-b.json
sha256sum /tmp/fractal11-interior-gain-final-{a,b}.json
.venv/bin/python -m pytest -q tests/test_fractal*.py
```

Both fresh measurement commands exited 0 and emitted the same result (verbatim):

```text
A: 2528 indexed full-retention bits; 160/160 at 2560; budget charge 2528
B: 3307 indexed full-retention bits; 147/160 at 2560; budget charge 2548
A minus B: -779 bits; measurement SHA256 fe17ec8d492951db95994754ca6113ee4e184037e5f386ebb729157774559096
```

`cmp` exited 0. Both file SHA-256: `612ddb281df0ea62babde10622f457d3698c685c20e3ac92b825cab43fed29bc`. Both entire measurement files (including all winner bytes, exact ledgers and scenario frontiers) were byte-identical. The committed JSON is the first file unchanged.

New tests cover independent Fraction reference cells for all boundary selectors and arithmetic modes, perturbation of unused contexts, selected-only KT persistence, mixed shared-table envelopes, exhaustive small history replay, pooled table fits, all nine repriced candidate menus, and independent replay of both configurations' committed full and budget bytes. The old round-11 report replay remains unchanged.

All 238 pre-existing fractal tests and seven new tests passed. Verbatim output:

```text
COMMAND: .venv/bin/python -m pytest -q tests/test_fractal*.py
................................................................ [ 26%]
................................ [ 39%]
.......................... [ 49%]
........................................................................ [ 79%]
...................................................                      [100%]
245 passed, 166 subtests passed in 137.85s (0:02:17)
EXIT_CODE: 0
```

Full-project regression attempt (`.venv/bin/python -m pytest -q tests`) exited 2 with the same four collection errors documented for the pinned round-11 base: `test_gate_split.py`, `test_hours.py` and `test_slice_deadline.py` require the untracked `.github/workflows/grow.yml`; `test_talk_saved.py` requires the untracked `training/reports/retained-skills/work-order-cases.json`. They were not modified/restored. This is not a full-project pass. The full-suite collection summary (verbatim):

```text
=========================== short test summary info ============================
ERROR tests/test_gate_split.py - FileNotFoundError: [Errno 2] No such file or...
ERROR tests/test_hours.py - FileNotFoundError: [Errno 2] No such file or dire...
ERROR tests/test_slice_deadline.py - FileNotFoundError: [Errno 2] No such fil...
ERROR tests/test_talk_saved.py - FileNotFoundError: [Errno 2] No such file or...
!!!!!!!!!!!!!!!!!!! Interrupted: 4 errors during collection !!!!!!!!!!!!!!!!!!!!
4 errors in 7.48s
EXIT_CODE: 2
```

## Disclaimer

This result rests on the pinned S1 fixture, its original order and nominal scale metric, round-11's indexed-slot storage contract, separate fixed A/B coder configurations, and the exact offered candidate menu (including unchanged legacy records and original table widths). The no-context counting state learns only from its selected records, not from the whole source or future grids; the fitted alternatives retain the same in-sample fit populations. The byte envelopes explicitly include the directory and padding; the 2,560-bit score is on the original indexed budget, not standalone transport, runtime state memory, addressing, adaptive random-access checkpoints or error correction. The gain is an optimized menu ablation, not a universal compression bound or guaranteed out-of-sample saving. Changing format or allowing another no-context model could change the result. The joint-cell boundary split is an attribution convention; the final wire length is not.

Silent failure risks include a shared encoder/decoder or fixture/scoring error, a missing or undercharged candidate/selector/table, unintended context leakage, a history enumeration or fit error, an unseen framing assumption (including the external A/B decoder configuration), or correlated implementation bugs surviving same-process checks. The exact A hash gate, source-independent wire inverse, independent Fraction references, exhaustive subset/frontier cross-check, actual known-count checks, per-field reconciliation, replayed persistent visits, and fresh byte-identical reruns reduce those risks but cannot eliminate them. Larger or unseen fixtures, independent implementation and real indexed-memory costs may falsify the result. The missing unrelated project fixtures prevent a full-project regression claim.
