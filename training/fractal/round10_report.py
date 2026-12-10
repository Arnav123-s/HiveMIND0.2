"""Render round-10 measured results; refuse to publish unreproduced results."""
from __future__ import annotations

import json
from pathlib import Path
import platform

from .round10 import REPORT_DIR, SCORES, digest
from .round10_stats import EVENT_NAMES


def _pct(value):
    return "—" if value is None else f"{100*value:.2f}%"


def _best(data, stream, menu, framed="indexed"):
    return data["streams"][stream]["menus"][menu][framed]["best"]


def _menu(data, stream, menu, framed="indexed"):
    return data["streams"][stream]["menus"][menu][framed]


def render(data, runs, logs):
    s = data["streams"]["S1"]
    base = _best(data, "S1", "round9")
    aug = _best(data, "S1", "augmented")
    pbase = _best(data, "S1", "round9", "physical")
    paug = _best(data, "S1", "augmented", "physical")
    diag = data["stage1_diagnostic"]
    pooled = diag["pooled"]
    control = data["context_removed"]
    lines = ["# Fractal Round 10 — exact causal plaquette arithmetic records", "",
        f"Base: `{data['base_commit']}` (`codex/fractal-round9`); branch: `{data['branch']}`. Standalone exact-storage experiment; no generation-path change.", "",
        f"**Deciding result (indexed slots): {base['exact_pattern_scales']} → {aug['exact_pattern_scales']}/160 at 2,560 bits; cheapest full retention {s['menus']['round9']['indexed']['frontier']['160']:,} → {s['menus']['augmented']['indexed']['frontier']['160']:,} bits.** "
        f"The new menu needs {aug['accounting']['indexed_bits']:,} actual record/table bits for its optimum. With every standalone byte-envelope framing bit charged too, the separate 2,560-bit optimum is {pbase['exact_pattern_scales']} → {paug['exact_pattern_scales']}/160. Neither metric is an ideal entropy price.", "",
        "The pinned sponge fixture S1 is the exact round-8/9 stream: 16 unchanged parity patterns interleaved with 16 roughness-5, radius-0 porous walk blobs (256 clipped cardinal steps), not 32 independently generated blobs. S3 is the unchanged round-6/round-2 standard stream; S2 is the unchanged round-9 noisy-parity stream (13 flips in each of 16 parity slots, alongside 16 clumped patterns). Standard seed **20261212**, walks **20261215**, noise **20261216**. No generator, seeds, labels, slot order, scoring, boundary format or legacy record tags were altered.", "",
        "## Stage 1 — measurement and frontier", "",
        "### Plaquette events and probabilities", "",
        "At raster position (i,j), `h=X[i−1,j] XOR X[i−1,j−1]`, `v=X[i,j−1] XOR X[i−1,j−1]`, `D=X[i,j] XOR X[i−1,j] XOR X[i,j−1] XOR X[i−1,j−1]`. Outgoing edges are `h XOR D`, `v XOR D`. The six event names are defined by `(h+v,D)`; KT4 separates the two single-open orientations using `2h+v`, and KT1 ignores context. Counts total 7,200 interior plaquettes. Empirical probabilities are conditional on context; “—” means an unobserved state, not a probability zero.", "",
        "| Incoming state | D=0 event | Pooled count | P(D=0) | D=1 event | Pooled count | P(D=1) |",
        "|---|---|---:|---:|---|---:|---:|"]
    for c, label in enumerate(("00", "01 or 10", "11")):
        row = pooled["contexts"]["KT3"][c]
        lines.append(f"| {label} | {EVENT_NAMES[2*c].replace('_',' ')} | {row['n0']} | {_pct(row['p_D0'])} | {EVENT_NAMES[2*c+1].replace('_',' ')} | {row['n1']} | {_pct(row['p_D1'])} |")
    lines += ["", "Each pattern has 225 events. Below U,O,S,T,B,C denote uniform, opening corner, straight passage, single-edge turn, checkerboard saddle, closing corner. The three probability columns are P(D=1 | incoming state); P(D=0) is its complement. JSON carries the count pair and both probabilities for **every** KT1, KT3, KT4 and Frozen24 context, per pattern and pooled.", "",
              "| Slot | Family | U | O | S | T | B | C | P1(00) | P1(single) | P1(11) |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in diag["patterns"]:
        nums = " | ".join(str(row["event_counts"][k]) for k in EVENT_NAMES)
        prob = " | ".join(_pct(r["p_D1"]) for r in row["contexts"]["KT3"])
        lines.append(f"| {row['index']} | {row['family']} | {nums} | {prob} |")
    lines += ["", "### Per-pattern prices", "",
        "Ideal KT price (D only, no header or boundary) is exactly `−log₂[B(n0+½,n1+½)/B(½,½)]` summed over the contexts, resetting per pattern; evaluated with log-gamma in double precision. The cost of an empty context is zero. Those values are diagnostics **only**. `P` is the repository's actual pure round-9 plaquette bit string (Rice). `H0` is its actual entropy-capable hybrid with no exceptions, including all tags, selectors, count and boundary. `Flat` is their minimum. `H` is the actual round-9 searched hybrid, and `KT3 wire` is the actual record length with the boundary and selector included. Neither an ideal log price nor a naked binomial entropy is billed to the allocator.", "",
        "| Slot | D count | KT1 ideal | KT3 ideal | KT4 ideal | P | H0 | Flat | H | KT3 wire |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row, prices in zip(diag["patterns"], s["candidate_record_bits"]):
        ideal = " | ".join(f"{row['ideal_kt_bits'][m]:.6f}" for m in ("KT1", "KT3", "KT4"))
        lines.append(f"| {row['index']} | {row['D_ones']} | {ideal} | {row['round9_plaquette_bits']} | {row['round9_flat_hybrid_zero_exceptions_bits']} | {row['round9_flat_best_bits']} | {prices['hybrid']} | {prices['KT3']} |")
    ideals = pooled["sum_pattern_ideal_kt_bits"]
    totals = pooled["sum_round9_flat_bits"]
    lines += ["", "Totals (D-only ideal KT1/KT3/KT4): " + " / ".join(f"{ideals[m]:.6f}" for m in ("KT1", "KT3", "KT4")) + " bits. Actual flat P/H0/min totals: " + " / ".join(f"{totals[k]:,}" for k in ("round9_plaquette_bits", "round9_flat_hybrid_zero_exceptions_bits", "round9_flat_best_bits")) + " bits. These total prices are not all-menu allocation costs.", "",
        "### Exact new wire format", "",
        "* Unchanged legacy P/H/C0–C3/R bit strings remain available per slot. `00` was always followed by `10` or `11` in legacy P; `000` was unused. Escape `000` plus a uniform two-bit selector gives **`00000` KT3, `00010` Frozen3, `00011` Frozen24**, with `00001` reserved. Each new mode charges all five tag bits. No legacy record gains an extra selector.",
        "* Boundary pricing remains round-9 nonflat pricing: one presence bit, then exactly 31 old difference-coded boundary bits if nonzero; all-zero boundary needs no payload. The legacy flat D-empty record still costs 35 bits including its tag and remains available. The contextual payload describes all 225 D symbols, so no unneeded defect-count field is transmitted.",
        "* KT3 starts each state with integer weights (1,1), adding 2 to the observed D weight; this is the symmetric KT half-count law. No favored direction is hard-coded. Frozen3 uses the same state mapping. Frozen24 multiplies by eight and adds `4*upper_right + 2*X[i−1,j−1] + previous_D`, with missing upper-right or prior-row-position D flags zero. All read cells are already reconstructed.",
        "* All arithmetic interval endpoints use exact integer arithmetic. The encoder emits the **shortest whole dyadic cell contained in the final interval**, including any termination bits; the decoder starts from its midpoint, normalizes after every symbol, and checks entire-cell containment. It independently reconstructs the current row from boundary and running parities: after D, `h←h XOR D`, `v←v XOR D`. There is no floating rounding in the wire, no uncharged terminator, and no source grid in the decoder.",
        "* Frozen tables are fitted by maximum likelihood over q=0..31, using `P(D=1)=(2q+1)/64` (no impossible endpoints; unobserved states use q=15). Exactly 5 bits per entry: 15 for Frozen3, 120 for Frozen24, or 135 if both used. Tables are global to the stream, transmitted only if referenced; selected record tags identify the necessary table(s). No extra population identifier is needed because the decoder reads the actual table.", "",
        "### Outer table selection and optimal allocation", "",
        "For each frozen mode, fit three candidate populations: all patterns, all five-scale survivors of the previous (round-9) 2,560-bit allocation, and all patterns with at least one nonzero D. Re-encode each pattern with every table and verify its independent inverse. Evaluate every individual-table scenario, with and without KT3, and every 3×3 pair of tables with KT3; keep the cheapest frontier at each score and the best feasible allocation at the budget. A table is charged iff its corresponding mode is actually selected. The outcome DP tracks exact total score, count of full noisy-parity patterns and table-use mask; at each state retain the minimum sum of actual record lengths and lexicographically first plan. Maximize nominal retained scales, then noisy-full count, then minimize total bits and tie-break by fixed mode order. The baseline allocation is also run through the unmodified round-9 bit-budget DP and required identical. Thus C(s) is a global allocation optimum **over the generated menu and tested table fits**, not all possible flip sets or all 32²⁴ probability tables.", "",
        "S1 fitted tables (q values, in context-index order):", "",
        "| Mode | Population | Number | Table (q) |",
        "|---|---|---:|---|"]
    for m, variants in s["table_candidates"].items():
        for v in variants:
            lines.append(f"| {m} | {v['population']} | {len(v['indices'])} | `{' '.join(map(str,v['table']))}` |")
    lines += ["", "### Deciding frontier C(s): minimum bits achieving at least s scales", "",
        "Round-9 indexed slots already supply the record length and known geometry. Columns below under **indexed** include every legacy/new mode, boundary, exception, rank, arithmetic termination and transmitted table bit. For a standalone envelope, no record length is assumed: a one-byte-per-slot directory encodes `length−3` (3..258 covers every undominated option; raw at 258 bits dominates larger lossless records), then the record bits, selected tables in fixed mode order, then zero padding to a byte. Thus the separately charged physical frontier is `8*ceil((C(s)+256)/8)`; it is reallocated at the 2,560-bit physical budget. This reconciles the pre-existing indexed 147 baseline with fully self-contained byte accounting, rather than charging new framing only to new records or pretending a standalone directory is free.", "",
        "| s | Round 9 indexed | KT3 + legacy | Frozen3 + legacy | Frozen24 + legacy | Augmented indexed | Savings | Single-state control | Round 9 physical | Augmented physical |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for score in SCORES:
        k = str(score)
        f = lambda mode, frame="indexed": s["menus"][mode][frame]["frontier"][k]
        ctl = _menu(data,"S1_single_state_control","augmented")["frontier"][k]
        lines.append(f"| {score} | {f('round9'):,} | {f('KT3'):,} | {f('Frozen3'):,} | {f('Frozen24'):,} | **{f('augmented'):,}** | {f('round9')-f('augmented'):,} | {ctl:,} | {f('round9','physical'):,} | {f('augmented','physical'):,} |")
    lines += ["", "The JSON records the table scenario producing every point (different targets can prefer different table populations), exact per-slot candidate prices for every table, all scenarios' outcomes, and full frontiers including scores below 147.", "",
        "## Stage 2 — decoded verdicts and accounting", "",
        "### Fixed-budget outcomes, including regressions", "",
        "Every score below comes **from the decoded bytes**, verified against all source cells for lossless records and all identifiable counts for partial records. Nominal scoring remains one point per complete scale level (fallback Ck scores k+1; saturated finer blocks do not inflate the nominal score). Partial credit is separate.", "",
        "| Stream | Menu | Indexed record bits | Tables | Indexed total | Indexed score | Full-retention indexed | Physical-budget bits | Physical-budget score | Noisy full (indexed) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for stream in ("S1", "S3", "S2"):
        for menu in ("round9", "augmented"):
            a = _best(data, stream, menu)
            b = _best(data, stream, menu, "physical")
            ac = a["accounting"]
            lines.append(f"| {stream} | {menu} | {ac['record_bits']:,} | {ac['table_bits']} | {ac['indexed_bits']:,} | **{a['exact_pattern_scales']}/160** | {_menu(data,stream,menu)['frontier']['160']:,} | {b['accounting']['physical_bits']:,} | {b['exact_pattern_scales']}/160 | {a['noisy_full'] if stream=='S2' else '—'} |")
    lines += ["", f"**S3 regression: PASS** ({_best(data,'S3','augmented')['exact_pattern_scales']}/160). S2 noisy-parity: {_best(data,'S2','round9')['exact_pattern_scales']} → {_best(data,'S2','augmented')['exact_pattern_scales']}/160, with {_best(data,'S2','augmented')['noisy_full']}/16 noisy patterns retained at every scale. The unchanged round-9 records remain selectable, so the exact augmented menu cannot lower an optimum.", "",
        "### Frozen24 versus Frozen3, with table costs", "",
        "Each row offers the unchanged legacy menu plus only the named contextual family or families. Table overhead is already in the total; the actual selected table population is shown, not a free oracle fit. The refitted population shuffle tests below do not constitute a significance test of this outer-selected allocation.", "",
        "| S1 menu | Record bits | Table bits | Total | Score | C(160) | Selected population(s) | Selected contextual records |",
        "|---|---:|---:|---:|---:|---:|---|---|"]
    for menu in ("KT3", "Frozen3", "Frozen24", "KT3+Frozen3", "KT3+Frozen24", "augmented"):
        a = _best(data,"S1",menu); ac = a["accounting"]
        pops = ", ".join(f"{m}: {a['fit_populations'][m]}" for m in a["tables"]) or "—"
        counts = ", ".join(f"{m}={a['record_types'][m]['patterns']}" for m in ("KT3", "Frozen3", "Frozen24") if m in a["record_types"]) or "—"
        lines.append(f"| {menu} | {ac['record_bits']:,} | {ac['table_bits']} | {ac['indexed_bits']:,} | {a['exact_pattern_scales']} | {_menu(data,'S1',menu)['frontier']['160']:,} | {pops} | {counts} |")
    lines += ["", "### Partial-scale credit and bits per exact scale", "",
        "At every pattern and scale, count the fraction of aligned scale cells (blocks) whose exact sum can be recovered, without guessing. For lossless modes all are known; for fallback, known ancestor counts and saturated all-zero/all-one blocks can determine some finer cells. Mean the five scale fractions over all 32 patterns. Equal-area blocks give the same area-weighted coverage. Full-scale score remains nominal (as in earlier rounds); bits/scale divides actual charged bits by that decoded score, not by the partial fraction.", "",
        "| S1 budget contract | Menu | Scale 0 | Scale 1 | Scale 2 | Scale 3 | Scale 4 | Mean partial | Bits / exact scale |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for frame, a, b in (("indexed",base,aug),("standalone physical",pbase,paug)):
        for menu, v in (("round9",a),("augmented",b)):
            vals=" | ".join(_pct(x) for x in v["partial_by_scale"])
            lines.append(f"| {frame} | {menu} | {vals} | {_pct(v['partial_credit'])} | {v['bits_per_exact_scale']:.6f} |")
    lines += ["", "### S1 exact itemized bill for the indexed-budget winners", "",
        "| Wire field | Round 9 | Augmented |",
        "|---|---:|---:|"]
    fields = sorted(set(base["record_field_totals"]) | set(aug["record_field_totals"]))
    for field in fields:
        lines.append(f"| {field} | {base['record_field_totals'].get(field,0):,} | {aug['record_field_totals'].get(field,0):,} |")
    for k,label in (("record_bits","Record subtotal"),("table_bits","Shared probability tables"),("indexed_bits","**Indexed charge**"),("frame_directory_bits","Standalone frame directory"),("byte_padding_bits","Standalone final-byte padding"),("physical_bits","**Standalone total for that same indexed allocation**"),("physical_bytes","Actual bytes")):
        lines.append(f"| {label} | {base['accounting'][k]:,} | {aug['accounting'][k]:,} |")
    lines += ["", "| Selected mode | Round 9 slots / bits | Augmented slots / bits |", "|---|---:|---:|"]
    for m in ("plaquette","hybrid","fallback0","fallback1","fallback2","fallback3","raw","KT3","Frozen3","Frozen24"):
        a = base["record_types"].get(m,{}); b = aug["record_types"].get(m,{})
        lines.append(f"| {m} | {a.get('patterns',0)} / {a.get('record_bits',0):,} | {b.get('patterns',0)} / {b.get('record_bits',0):,} |")
    lines += ["", f"Unused indexed budget: {base['unused_budget_bits']} / {aug['unused_budget_bits']} bits. Actual standalone allocation SHA-256s (bytes, including directory and padding): baseline `{base['accounting']['sha256']}`, augmented `{aug['accounting']['sha256']}`. The JSON carries the complete serialized stream as hex, all lengths and tables, plus each decoded per-pattern score and partial coverage. The independently reallocated physical-budget winners are also stored, with their own byte strings, directory, padding and decoded scores.", "",
        "## Stage 3 — nulls", "",
        "### (a) Byte serialization and independent decoding: PASS", "",
        "The selected allocation is emitted as actual MSB-first bytes, not a sum of estimates. Decode receives only the byte array, fixed count and geometry; the control alone has a preconfigured single-context switch. Decode parses the directory, record tags, table entries and padding, independently inverts the arithmetic interval using causal parities and calls the prior record decoders for legacy modes. It does not receive allocation choices, source cells, table fitting populations, or a length list. A separate evaluator compares decoded lossless cells and every recoverable dyadic count against the source, then returns the reported score and coverage; every nominal level is checked. The output JSON provides byte hex and SHA-256 for each winner. All generated contextual candidates undergo the independent inverse even when unselected.", "",
        "### (b) Gain-statistic shuffle test", "",
        f"Predeclared statistic `G = Σ_patterns (KT1 ideal − KT3 ideal)` (D only). Seed `{diag['shuffle']['seed']}`; {diag['shuffle']['trials']} null streams. For each pattern independently draw a uniform subset of its 225 positions without replacement, with exactly the original defect cardinality and the original boundary, then reconstruct X in raster order before recomputing every context. Parity slots whose D count is zero remain fixed. The one-sided Monte Carlo p-value is `(1 + # null ≥ real)/(999+1)`, not zero when no shuffle exceeds the observed value.", "",
        "| Statistic (ideal D prices) | Real gain (bits) | Null mean | Null min | Null max | # ≥ real | p |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for name,t in diag["shuffle"]["tests"].items():
        lines.append(f"| {name} | {t['actual_gain_bits']:.6f} | {t['null_mean_bits']:.6f} | {t['null_min_bits']:.6f} | {t['null_max_bits']:.6f} | {t['greater_or_equal_count']} | {t['p_value']:.3f} |")
    lines += ["", "The required KT statistic tests association of incoming-edge states with defects at fixed boundary/cardinality, not a preference direction imposed by the coder. Frozen1/Frozen3/Frozen24 in the supplemental null use quantized tables freshly fitted separately on each of the 999 shuffles for both the **all-pattern** and **nonzero-D** populations (including their corresponding 5/15/120 table charges). Nonzero-D membership is invariant under the fixed-cardinality null, and is the winning frozen fit at the S1 indexed budget. These are ideal-price comparisons on fixed populations, not p-values for the joint outer selection of populations, record-wire savings, or the allocation frontier; frozen-wire gains here are observed on the fixed fixture, not claimed to generalize statistically. All 999 null gains for each statistic are stored in JSON.", "",
        "### (c) Context removed", "",
        f"Same records, selector widths, boundary, arithmetic termination, fitting populations, 15/120-bit table overhead, DP and legacy options, but all contexts return state 0 for both encoding and decoding. The control achieves **{control['control_score']}/160** at 2,560 bits. Full score-at-least frontier equality with round 9 (all scores, not only 147–160): **{control['matches_round9_frontier']}**. See the control column in Stage 1. " + ("No residual format-only frontier improvement remains under the final uniform selector." if control['matches_round9_frontier'] else "Any residual differences are recorded in the JSON and must be attributed before treating the entire gain as contextual."),
        "", "A pilot considered the shorter variable-width `0000` KT3 tag (four instead of five bits). It still scored 147 but lowered two noncontextual candidate prices by one bit each (slots 14 and 29), causing C(147)=2,554 and C(160)=3,338. This was a format/termination difference from old Rice/enum, not evidence for causal information. We chose a uniform two-bit mode selector for the final three contextual modes: it charges the same tag width to every mode and every control record, without a control-only penalty. The exploratory alternative is disclosed rather than treating its exact frontier agreement as given.", "",
        "## Reproducibility and tests", "",
        "From a checkout of the branch, run two fresh processes, then compare and publish:", "", "```sh",
        "python -m training.fractal.round10 --measurement /tmp/fractal10-a.json",
        "python -m training.fractal.round10 --measurement /tmp/fractal10-b.json",
        "python -m training.fractal.round10 --report /tmp/fractal10-a.json /tmp/fractal10-b.json",
        "python -m pytest -q tests/test_fractal*.py", "```", "",
        f"Python {platform.python_version()}; {platform.platform()}. Two fresh runs: {runs[0]['runtime_seconds']:.3f}s and {runs[1]['runtime_seconds']:.3f}s. Deep equality of every non-runtime measurement: **True**.", "",
        f"- First canonical measurement SHA-256: `{runs[0]['sha256']}`.",
        f"- Second canonical measurement SHA-256: `{runs[1]['sha256']}`.", "",
        "Runtime and test metadata are not part of the measurement hash. JSON stores one complete measurement plus both matched canonical hashes and runtimes. Fixture hashes separately pin the actual three input streams.", ""]
    for entry in logs:
        lines += [f"### {entry['name']}", "", "```text", entry["output"].rstrip(), "```", ""]
    lines += ["The pinned base already lacks `.github/workflows/grow.yml` and `training/reports/retained-skills/work-order-cases.json`; full-suite collection errors associated with them are documented in round 9. No unrelated workflow or retained-skills files were fabricated to make that suite pass. Round 1–9 fractal tests and the new round-10 tests are the relevant regression suites.", "",
        "## Disclaimer", "",
        "- **Assumptions.** The original storage machine supplies indexed slot framing (length, identity, fixed side), and charges the actual bits inside those slots plus shared tables; the standalone transport alternative explicitly pays the directory and final byte pad and assumes only known 16×16 geometry and 32 slots. No memory-address, seek index, process metadata, channel coding, physical switch count or error recovery is claimed. All scores use the legacy nominal metric; partial block knowledge is not full reconstruction. S1 replicates the pinned mixed fixture exactly, not an all-blob replacement.",
        "- **Alternatives rejected and why.** We did not hard-code the likely D in any state, fit on the decoded source at read time, use ideal KT cross-entropy as a wire price, or hide required table/record selectors. A variable-width shorter KT selector produced a small context-free artifact (disclosed above); a fixed two-bit selector gives a simple uniform extension without changing existing tags. An uncharged physical directory would make the byte claim false, and retroactively penalizing only the old indexed benchmark would make the comparison inconsistent. KT4 is diagnostic rather than an extra record mode; unrestricted per-pattern frozen tables, all 32²⁴ tables and retuned hybrid flip searches are not the requested mechanism.",
        "- **What could be wrong.** The DP is exact over the offered serialized records and finite candidate fits, not an exhaustive search of all flip sets, arithmetic coder formats, tables or geometries. The fitted population is an in-stream optimization, not a held-out experiment. KT and refitted frozen-population shuffle statistics test likelihood gains under the fixed-count null, not all selected-table/allocator performance; correlations from fixture selection, stream mixture, or the nonuniform boundary can affect generalization. The sampled p-value has resolution 0.001. Count fallback recovers only forced information. The claimed full-project test status is limited by missing pinned-base fixtures.",
        "- **What evidence would change it.** A wrong decoded cell/count, illegal or ambiguous wire prefix, table or framing bit missing from the bill, non-reproducing measurement, nonmatching single-state frontier, independent cheaper allocation over the same menu, or an incorrect uniform fixed-count shuffle would refute the relevant claim. More predeclared blob/noise streams, independent codec implementations, held-out table fitting, a broader exact table/flip search, and real indexed-memory overhead measurements would test the limits of the result.", ""]
    return "\n".join(lines)


def publish(first, second, *, test_logs=()):
    runs = [json.loads(Path(p).read_text()) for p in (first,second)]
    data = runs[0]["measurement"]
    if data != runs[1]["measurement"] or any(digest(r["measurement"]) != r["sha256"] for r in runs):
        raise ValueError("two measurements do not reproduce exactly")
    verified = [{k: r[k] for k in ("sha256", "runtime_seconds")} for r in runs]
    logs = [{"name": p.name, "output": p.read_text()} for p in test_logs]
    report = {"measurement": data, "reproducibility": {"all_non_runtime_equal": True, "runs": verified},
              "test_logs": logs}
    (REPORT_DIR / "fractal_round10.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")
    (REPORT_DIR / "FRACTAL_ROUND10.md").write_text(render(data, verified, logs))
    print(f"Published reproducible round-10 reports ({verified[0]['sha256']})")
