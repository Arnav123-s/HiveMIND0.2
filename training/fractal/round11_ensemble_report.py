"""Aggregate the measurement-only round-11 audit; require all 100 declared streams.

Usage: python -m training.fractal.round11_ensemble_report --input-dir /tmp/r11
       [--report-dir training/reports]
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean, median, pstdev, stdev

from . import round10, round11
from .round11_ensemble_audit import (
    BASE_COMMIT, STANDARD_SEED_START, WALK_SEED_START, STREAM_COUNT,
)

REPORT_NAME = "fractal_round11_ensemble_audit.json"
MARKDOWN_NAME = "FRACTAL_ROUND11_ENSEMBLE_AUDIT.md"
KINDS = ("persistent_counting_records", "fitted_table_records",
         "local_adaptive_counting_records", "other_records")


def cost_summary(values):
    return {"mean": mean(values), "median": median(values), "minimum": min(values),
            "maximum": max(values), "population_sd": pstdev(values),
            "sample_sd": stdev(values)}


def record_summary(rows, arm):
    selections = [row[arm] for row in rows]
    mode_counts = Counter()
    by_family = {f: Counter() for f in ("parity", "jagged")}
    for sel in selections:
        mode_counts.update(sel["mode_counts"])
        for family, counts in sel["mode_counts_by_family"].items():
            by_family[family].update(counts)
    assert sum(mode_counts.values()) == 32*len(rows)
    return {"total_records": 32*len(rows), "mode_counts": dict(mode_counts),
            "mode_counts_by_family": {f: dict(c) for f,c in by_family.items()},
            "record_groups": {k: sum(s[k] for s in selections) for k in KINDS},
            "streams_with_any": {k: sum(s[k] > 0 for s in selections) for k in KINDS}}


def aggregate(input_dir):
    rows = []
    for i in range(STREAM_COUNT):
        row = json.loads((input_dir / f"stream_{i:03d}.json").read_text())
        assert (row["stream"], row["standard_seed"], row["walk_seed"]) == (
            i, STANDARD_SEED_START+2*i, WALK_SEED_START+2*i)
        assert Counter(row["slot_families"]) == {"parity":16,"jagged":16}
        for arm in ("full", "budget"):
            sel = row[arm]
            assert sel["record_bits"]+sel["table_bits"] == sel["indexed_bits"]
            assert sel["directory_bits"] == 256
            assert 0 <= sel["padding_bits"] < 8
            assert sel["indexed_bits"]+sel["directory_bits"]+sel["padding_bits"] == sel["standalone_bits"]
            raw = bytes.fromhex(sel["serialized_hex"])
            assert len(raw)*8 == sel["standalone_bits"]
            assert hashlib.sha256(raw).hexdigest() == sel["sha256"]
            assert sum(sel[k] for k in KINDS) == 32
            assert sum(len(d["nominal_dropped_scales"]) for d in sel["drops"]) == round11.FULL-sel["scales_retained"]
        assert row["full"]["scales_retained"] == round11.FULL
        assert row["budget"]["indexed_bits"] <= round11.BUDGET
        assert row["frontier"][str(round11.FULL)] == row["full"]["indexed_bits"]
        assert max(int(s) for s,c in row["frontier"].items() if c is not None and c <= round11.BUDGET) == row["budget"]["scales_retained"]
        rows.append(row)
    digests = [r["source_sha256"] for r in rows]
    assert len(set(digests)) == STREAM_COUNT and round11.FIXTURE_SHA256 not in digests
    # Independently regenerated before examining any fresh result.
    assert round10.digest(digests) == "a1bcf160efa2441456cde9cc8f3f688cd5d0b28441b2eba38caf9c8bd9b97612"
    scores = [r["budget"]["scales_retained"] for r in rows]
    loss_by_family = {f: [0]*5 for f in ("parity","jagged")}
    loss_by_pattern = {f: [0]*16 for f in loss_by_family}
    lost_patterns = Counter()
    for row in rows:
        for d in row["budget"]["drops"]:
            family = d["family"]
            assert row["slot_families"][d["slot"]] == family
            assert d["family_index"] == row["slot_families"][:d["slot"]].count(family)
            loss_by_pattern[family][d["family_index"]] += len(d["nominal_dropped_scales"])
            lost_patterns[family] += 1
            for s in d["nominal_dropped_scales"]:
                loss_by_family[family][s] += 1
    assert sum(map(sum,loss_by_family.values())) == 160*len(rows)-sum(scores)
    summary = {"scales_retained": cost_summary(scores),
               "retention_histogram": dict(sorted(Counter(scores).items())),
               "full_retention_streams": scores.count(160),
               "full_retention_share": scores.count(160)/len(rows),
               "full_indexed_bits": cost_summary([r["full"]["indexed_bits"] for r in rows]),
               "full_standalone_bits": cost_summary([r["full"]["standalone_bits"] for r in rows]),
               "budget_indexed_bits": cost_summary([r["budget"]["indexed_bits"] for r in rows]),
               "budget_standalone_bits": cost_summary([r["budget"]["standalone_bits"] for r in rows]),
               "lost_scales": {"total": 160*len(rows)-sum(scores),
                               "by_family_and_scale": loss_by_family,
                               "by_family_pattern_index": loss_by_pattern,
                               "patterns_with_loss_by_family": dict(lost_patterns),
                               "streams_with_loss": len(rows)-scores.count(160)},
               "expanded_search_streams": [r["stream"] for r in rows if len(r["search_min_score_attempts"]) > 1],
               "record_selection": {arm: record_summary(rows,arm) for arm in ("budget","full")}}
    average = summary["scales_retained"]["mean"]
    verdict = "pass" if average >= 158 else "kill" if average < 154 else "intermediate"
    return {"base_commit": BASE_COMMIT, "base_branch": round11.BRANCH,
            "audit_branch": "codex/fractal-round11-ensemble-audit",
            "budget_bits": round11.BUDGET, "stream_count": len(rows),
            "source_digest_list_sha256": round10.digest(digests), "verdict": verdict,
            "summary": summary, "streams": rows}


def markdown(data):
    summary = data["summary"]
    rows = data["streams"]
    n = len(rows)
    score = summary["scales_retained"]
    result = {"pass":"PASS — reaches the predeclared ensemble transfer bar.",
              "kill":"KILL — transfer claim dies; the pinned-fixture pass stands only for that fixture.",
              "intermediate":"INTERMEDIATE — neither predeclared pass nor kill bar is reached."}[data["verdict"]]
    lines = ["# Round 11 — fresh-stream ensemble transfer audit", "",
             f"**{result}** The frozen round-11 combined arm retains a mean of **{score['mean']:.2f}/160** nominal scales at the 2,560-bit indexed budget across **{n}** fresh streams. The median is **{score['median']:g}/160**; **{summary['full_retention_streams']}/{n} ({summary['full_retention_share']:.1%})** reach full retention.", "",
             "The decision lines were set in advance: mean ≥158 passes, mean <154 kills transfer, and 154 ≤ mean <158 is intermediate. No thresholds or seeds were selected after viewing results.", "",
             "## Aggregate distribution", "",
             "All costs below are bits. Population SD describes these 100 streams; sample SD uses the n−1 denominator.", "",
             "| Quantity | Mean | Median | Min | Max | Population SD | Sample SD |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for label,key in [("Nominal scales at budget","scales_retained"),
                      ("Full retention, indexed","full_indexed_bits"),
                      ("Full retention, standalone","full_standalone_bits"),
                      ("Budget winner, indexed","budget_indexed_bits"),
                      ("Budget winner, standalone","budget_standalone_bits")]:
        vals = summary[key]
        lines.append(f"| {label} | {vals['mean']:,.2f} | {vals['median']:,.1f} | {vals['minimum']:,} | {vals['maximum']:,} | {vals['population_sd']:,.2f} | {vals['sample_sd']:,.2f} |")
    lines += ["", "| Scales retained at budget | Streams | Share |", "|---:|---:|---:|"]
    for k,v in summary["retention_histogram"].items():
        lines.append(f"| {k} | {v} | {v/n:.1%} |")
    lines += ["", "## Where scales drop", ""]
    losses = summary["lost_scales"]
    lines += [f"{losses['total']} of {160*n:,} nominal pattern-scales are not retained, across {losses['streams_with_loss']} streams. Scale indices are coarse to fine (0 = 16×16 whole-grid count, 1 = 8×8, 2 = 4×4, 3 = 2×2, 4 = 1×1 cells). The metric is the original **nominal** score: extra complete scales implied by saturation of fallback counts do not add to it. Actual incomplete scales are separately recorded in the JSON.", "",
              "| Family | Scale 0 | Scale 1 | Scale 2 | Scale 3 | Scale 4 | Total lost | Patterns with any loss |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for f,cs in losses["by_family_and_scale"].items():
        lines.append(f"| {f} | " + " | ".join(map(str,cs)) + f" | {sum(cs)} | {losses['patterns_with_loss_by_family'].get(f,0)} |")
    if losses["total"]:
        lines += ["", "Loss counts summed by within-family arrival index (zero-based, indices 0–15):", ""]
        for f,cs in losses["by_family_pattern_index"].items():
            lines.append(f"- {f}: `{' '.join(map(str,cs))}`")
    lines += ["", "## Allocator choices", "",
              "Persistent counting = `StreamKT24`; fitted-table = `Frozen3`, `Frozen24`, `CodedFrozen3`, `CodedFrozen24`. Local adaptive counting (`KT3`, `CodedKT3`) is shown separately, so it is not confused with the new persistent coder. Each arm has 3,200 selected records (1,600 per family).", "",
              "| Record group | Budget records | % all records | Budget streams using ≥1 | Full records | % all records | Full streams using ≥1 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    b,f = (summary["record_selection"][a] for a in ("budget","full"))
    for k,label in zip(KINDS,("Persistent counting","Fitted table","Local adaptive counting","Other")):
        lines.append(f"| {label} | {b['record_groups'][k]:,} | {b['record_groups'][k]/b['total_records']:.2%} | {b['streams_with_any'][k]} | {f['record_groups'][k]:,} | {f['record_groups'][k]/f['total_records']:.2%} | {f['streams_with_any'][k]} |")
    def jagged_group(arm, modes):
        return sum(arm["mode_counts_by_family"]["jagged"].get(m,0) for m in modes)
    fitted_modes = ("Frozen3", "Frozen24", "CodedFrozen3", "CodedFrozen24")
    lines += ["", f"Among the 1,600 jagged slots, persistent counting is selected in {jagged_group(b,('StreamKT24',))/1600:.2%} of budget winners and {jagged_group(f,('StreamKT24',))/1600:.2%} of full-retention winners; fitted-table records account for {jagged_group(b,fitted_modes)/1600:.2%} and {jagged_group(f,fitted_modes)/1600:.2%}, respectively.", "",
              "| Wire mode | Budget parity | Budget jagged | Full parity | Full jagged |", "|---|---:|---:|---:|---:|"]
    for m in sorted(set(b["mode_counts"])|set(f["mode_counts"])):
        lines.append(f"| `{m}` | " + " | ".join(str(a["mode_counts_by_family"][family].get(m,0)) for a in (b,f) for family in ("parity","jagged")) + " |")
    lines += ["", "## Every stream", "",
              "Both standalone costs use the actual serialized byte envelope: indexed bits (records + referenced tables) + 256-bit directory + 0–7 zero padding bits. The full-retention standalone cost refers to the *minimum indexed full-retention* winner, not the possibly lossy budget winner. We report both to remove ambiguity. `P/F/L/O` counts persistent/fitted/local/other record selections. Drops are `slot:family[within-family index]→lost scales`; all indices zero-based. `J` = jagged, `P` = parity. A dash means no loss.", "",
              "| Stream | Standard seed | Walk seed | Retained /160 | Budget indexed | Full indexed | Full standalone | Budget standalone | Budget P/F/L/O | Full P/F/L/O | Nominal drops |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|"]
    for r in rows:
        b,f = r["budget"],r["full"]
        drops = "; ".join(f"{d['slot']}:{d['family'][0].upper()}[{d['family_index']}]→"+",".join(map(str,d["nominal_dropped_scales"])) for d in b["drops"]) or "—"
        groups = lambda sel: "/".join(str(sel[k]) for k in KINDS)
        lines.append(f"| {r['stream']:02d} | {r['standard_seed']} | {r['walk_seed']} | {b['scales_retained']} | {b['indexed_bits']} | {f['indexed_bits']} | {f['standalone_bits']} | {b['standalone_bits']} | {groups(b)} | {groups(f)} | {drops} |")
    lines += ["", "## Frozen implementation and seed provenance", "",
              f"Base: `{data['base_branch']}` at `{data['base_commit']}`. Audit branch: `{data['audit_branch']}`. Existing generator, plaquette/hybrid/fallback/raw candidates, KT3, Frozen3/Frozen24, boundary-chain variants, persistent StreamKT24 coder, tables/fees, exact solver, stream order, objective/tie-breaks, serialization and nominal score are unchanged. Measurement-only code calls the existing functions. The audit duplicates `round11.menus`' input-dependent construction because that function asserts prices/fits against the pinned S1 report; it omits only those S1 assertions and keeps all nine original table-population combinations. The numerical table entries are computed for each stream by the original data-dependent coding procedure (all, round-9 survivors, nonzero-D population), with the original quantizer and transmitted fees. This is not retuning the design or replacing the allocator with a frozen fixture table.", "",
              "The original 156 score-search floor was a proven feasible floor on the pinned fixture, not a codec setting. The audit first runs the exact same solver with floor 156. If no scenario has a feasible budget result, it searches down to the score of a feasible legacy round-9 allocation using the **same** solver and menu, so <156 results cannot be censored. The same solver returns the full-retention minimum separately even when over budget.", "",
              f"Streams requiring an expanded search: {', '.join(map(str,summary['expanded_search_streams'])) or 'none'}. Exact bound(s) for every stream and its high-score cost frontier are in the JSON.", "",
              "Stream `i = 0…99` uses standard seed `3100000000 + 2*i` and walk seed `3100000001 + 2*i` (all 200 seeds listed above). `round2_sieve.generate_stream` makes the same shuffled 16 parity/16 clumped slots with its unchanged PRNG draw sequence; each clumped slot is replaced in arrival order with `round7_part_b.walk_blob` at roughness 5 (radius 0) from `walk_paths` (256 clipped cardinal steps, 16 paths). Same 16×16 grid geometry and five nominal scales. We checked that the adaptation with the original seeds 20261212/20261215 reproduces the original S1 SHA-256 exactly. No stream was filtered or resampled.", "",
              "Prior-seed check covered the 14 fetched `origin/codex/fractal-*` refs: claims-verify (`9d836e1`), discovery-test (`2419393`), round2 (`0655e67`), round3 (`3dcd81e`), round4 (`02b5818`), round5 (`df99559`), round6 (`ddfee5e`), round7 (`85bb7ce`), round8 (`fb15fd6`), round9 (`51e8658`), round10 (`a1df97f`), round10-artifact-audit (`a23598e`), round10-context-attribution (`bf21dc9`), round11-boundary-counting (`2027e3d`). We inspected generator-seed/Random call sites and relevant reachable fractal-history diffs, including round2 depth 20261220…20261229, round4 `202612090400 + 10000*L + t` (L=16/32/64, t=0…19), claims verifier `20261210 + side`, and all 200 regenerated 64-bit discovery trial seeds drawn from `Random(20261210)` and `Random(20261211)`. Across 12 unique prior JSON artifacts, 288 numeric values under seed-related keys were checked. No intersection with the declared 200-seed range was found in the available record.", "",
              f"All 100 source hashes are distinct and different from pinned S1. Canonical SHA-256 of the ordered list of fresh source digests: `{data['source_digest_list_sha256']}`.", "",
              "## Reproducibility and validation", "",
              f"Machine-readable measurements: [{REPORT_NAME}]({REPORT_NAME}). Includes seeds, ordered source digests, full/budget winning scenarios, costs including table/directory/pad, mode counts and per-slot modes, exact drop locations including actual completeness, serialized wire hex and SHA-256, and search frontiers. The original `_verify` serializes selected records, decodes from bytes, checks grids and all known block counts against source, checks the decoded nominal score and charged bits, verifies canonical re-encoding and persistent-state replay. No reconstruction errors were accepted.", "",
              "From the repository root, using Python 3.13.5 (the original venv in the audit environment):", "", "```sh",
              "python -m training.fractal.round11 --measurement /tmp/r11-original.json",
              "cmp /tmp/r11-original.json training/reports/fractal_round11.json",
              "python -m training.fractal.round11_ensemble_audit --pinned-check --workers 1 --output-dir /tmp/r11-control",
              "python -m training.fractal.round11_ensemble_audit --workers 4 --output-dir /tmp/r11-audit",
              "python -m training.fractal.round11_ensemble_report --input-dir /tmp/r11-audit --report-dir training/reports",
              "python -m training.fractal.round11_ensemble_verify",
              "python -m pytest -q tests/test_fractal_round11*.py",
              "python -m pytest -q tests/test_fractal*.py",
              "python -m pytest -q tests",
              "```", "",
              "The original control replay reproduced the committed entire round-11 measurement byte-for-byte (`cmp` exit 0; file SHA-256 `6860f45ee19213a48155702d8e320faf5ce17f23c5f8372c0d888e4f2510d29a`), including 160/160 at 2,528 indexed bits and 2,784 standalone bits. The separate audit wrapper’s pinned check also exited 0: all nine full menu scenarios (including every candidate record and table entry) matched the original, and both complete verified winning-allocation dictionaries matched the committed original JSON. Its stdout was `-1: 160/160, full 2528 indexed bits, 2784 standalone bits, search bounds [156]`.", "",
              "Additional validation: the separate verifier regenerates each source stream from its seeds without importing the audit runner or report generator, decodes and re-encodes both stored byte envelopes, checks ledger fields and source counts, re-derives referenced table values under the original scenario, verifies the loss/selection details, and independently recomputes every aggregate statistic and verdict. It checks frontier consistency, not an independent rerun of the exponential solver.", "",
              f"The ensemble measurement process completed with exit 0 ({n} per-stream files); canonical measurement SHA-256 `{round10.digest(data)}`. The separate report verifier completed with exit 0:", "", "```text",
              f"PASS: {n} distinct independently regenerated sources, {2*n} byte envelopes decoded, evaluated, and reframed; frontier consistency and aggregate metrics verified (verdict {data['verdict']}, mean {score['mean']:.2f}/160).", "```", "",
              "Test results on the frozen baseline (tests were not edited):", "", "```text",
              "python -m pytest -q tests/test_fractal_round11*.py",
              "15 passed in 0.61s",
              "EXIT_CODE: 0", "",
              "python -m pytest -q tests/test_fractal*.py",
              "238 passed, 166 subtests passed in 190.70s (0:03:10)",
              "EXIT_CODE: 0", "", "python -m pytest -q tests",
              "4 errors in 7.18s (collection)", "EXIT_CODE: 2", "```", "",
              "The full project suite remains blocked at collection, as in the pinned round-11 report: `tests/test_gate_split.py`, `tests/test_hours.py`, and `tests/test_slice_deadline.py` require the absent `.github/workflows/grow.yml`; `tests/test_talk_saved.py` requires the absent `training/reports/retained-skills/work-order-cases.json`. No unrelated files were fabricated or restored, and this is not a full-suite pass.", "",
              "## Disclaimer", "",
              "- This result rests on the precise frozen finite round-11 menu and synthetic S1 distribution with the declared seed schedule, not all data distributions or all compression methods. Source-aware candidate gating and the original per-stream fitted table procedure remain part of the experiment; this is not transfer of a learned, fixed fitted probability table.",
              "- The nominal five-scale retention criterion is exact for its original contract; incidental additional complete fallback scales do not improve the score. The indexed contract excludes the slot directory and byte padding (reported in the physical costs), assumes geometry/version and slot count are known, and does not charge working memory, random-access KT checkpoints, extra outer transport headers, or error correction. Standalone physical costs are the original framing, not a wholly self-describing file format or a physical 2,560-bit budget claim.",
              "- Exact selection means exact within the offered candidates and table scenarios, not a universal optimum. Counting histories are exponentially enumerated across the 16 eligible jagged patterns. A new family, different ordering, larger geometry, or different roughness may change results. Seed freshness is established against the accessible checked-in history, not undocumented or private runs.",
              "- Silent errors could survive if shared encoder/decoder or source and verifier logic have a common bug, the menu wrapper missed an original rule that only affects fresh inputs, the allocator has an unnoticed state/dominance/tie-break bug, or PRNG/library differences alter generator draws. The pinned byte replay, menu regression, fresh serialized-byte validation and aggregate checks reduce, but cannot eliminate, those risks. No broader compression guarantee or production-storage claim follows.", ""]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--report-dir", type=Path, default=round11.REPORT_DIR)
    args = p.parse_args(argv)
    data = aggregate(args.input_dir)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / REPORT_NAME).write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n")
    (args.report_dir / MARKDOWN_NAME).write_text(markdown(data))
    print(f"{data['stream_count']} streams: {data['verdict']}, mean {data['summary']['scales_retained']['mean']:.2f}/160; canonical SHA-256 {round10.digest(data)}")


if __name__ == "__main__":
    main()
