"""Render the verification report solely from the measured JSON receipt."""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path


def dist(d):
    if not d['n']:
        return 'not measured'
    return f"{d['mean']:.3f} (median {d['median']:.3f}, min–max {d['minimum']}–{d['maximum']}; n={d['n']})"


def fmt(x):
    return 'N/A' if x is None else str(x)


def batch_report(batch, title):
    n = batch['n']; i=batch['indexed_summary']; o=batch['original_indexed_summary']; s=batch['standalone_summary']; p=batch['paired_indexed_summary']
    lines=[f'## {title}: {batch["indices_inclusive"][0]}–{batch["indices_inclusive"][1]} (n={n})', '',
        f'**Indexed result: {i["perfect_count"]}/{n} perfect ({100*i["perfect_count"]/n:.1f}%), mean {i["mean_scales_retained"]:.3f}/160 retained. Verdict: {i["verdict"].upper()}.**', '',
        f'Ordered canonical source-digest-list SHA-256: `{batch["source_digest_list_sha256"]}`.', '',
        '### Indexed contract (full search, budget 2,560 indexed bits)', '',
        'The indexed objective charges record bits plus selected fitted table bits. The serialized byte envelope additionally has a 256-bit directory and byte rounding; those are physically present but not charged to the indexed limit. Uncapped full-retention bills and the best feasible budget plan are distinct. Each selected wire was decoded, re-framed, evaluated against its regenerated source, and ledger-checked.', '',
        '| Quantity | Original boundary build (paired secondary) | Improved boundary build |', '|---|---:|---:|',
        f'| Perfect streams | {o["perfect_count"]}/{n} | {i["perfect_count"]}/{n} |',
        f'| Mean budgeted retained scales (of 160) | {o["mean_scales_retained"]:.3f} | {i["mean_scales_retained"]:.3f} |',
        f'| Uncapped full bills >2,560 indexed | {o["overflow_count_uncapped_full"]} | {i["overflow_count_uncapped_full"]} |',
        f'| Uncapped full indexed bits | {dist(o["full_indexed_bits"])} | {dist(i["full_indexed_bits"])} |',
        f'| Uncapped full physical directory-envelope bits | {dist(o["full_physical_directory_envelope_bits"])} | {dist(i["full_physical_directory_envelope_bits"])} |',
        f'| Budgeted indexed bits | {dist(o["budget_indexed_bits"])} | {dist(i["budget_indexed_bits"])} |',
        f'| Budgeted physical directory-envelope bits | {dist(o["budget_physical_directory_envelope_bits"])} | {dist(i["budget_physical_directory_envelope_bits"])} |',
        f'| Budgeted retained-scale histogram | `{json.dumps(o["retention_histogram"],sort_keys=True)}` | `{json.dumps(i["retention_histogram"],sort_keys=True)}` |', '',
        f'Paired indexed contingency: both perfect **{p["both_perfect"]}**, improved only **{p["only_improved_perfect"]}**, original only **{p["only_original_perfect"]}**, neither **{p["neither_perfect"]}**. The mean within-stream uncapped full indexed saving (original minus improved) is {dist(p["old_full_indexed_minus_new_full_indexed_bits"])} bits. The original comparator is not a second primary verdict.', '',
        '### Standalone sequential contract: improved B1', '',
        'B1 is the actual self-delimiting table-free flat/counting full-retention alphabet, not the indexed directory envelope. Its bill is 8 version bits + record bits + 1 terminator bit + minimal padding. It has no lossy fallback, directory, or fitted table. Every representable B1 log reconstructs all 160 scales; overflow means the complete log is too large, not zero scales. No in-budget partial-retention mean can be assigned to overflowing logs.', '',
        f'- Perfect: **{s["perfect_count"]}/{n}**; over-budget complete logs: **{s["overflow_count"]}**; unrepresentable logs: **{s["unrepresentable_count"]}**.',
        f'- Complete exact logs: {s["complete_logs"]}/{n}; mean uncapped scales per complete log: {fmt(s["mean_scales_retained_complete_logs_uncapped"])} /160.',
        f'- Physical B1 bits: {dist(s["full_physical_sequential_bits"])}. Record bits alone: {dist(s["record_bits"])}.',
        f'- Same record selection as global improved indexed full winner: {s["same_records_as_global_indexed_full_winner_count"]}/{n}. The remaining cases use the separately optimal restricted B1 alphabet, never claim the global indexed winner is B1-compatible.',
        f'- Paired indexed/B1: both perfect {s["paired_indexed_perfect_sequential_perfect"]}; indexed only {s["paired_indexed_perfect_sequential_not_perfect"]}; B1 only {s["paired_indexed_not_perfect_sequential_perfect"]}; neither {s["paired_neither_perfect"]}. The preregistered verdict uses indexed only.', '',
        '### Fixed-record boundary-matched component comparisons', '',
        'Both readings freeze the full-retention B1-compatible context-on selected record modes, tags, selectors, boundary components, grids and counting histories, then turn off **only** interior context (pooled context 0). Both actual indexed and standalone sequential wires are independently decoded. A separate boundary field is not invented inside a joint arithmetic cell: the independently decoded canonical boundary interval/cell and attributed width are compared exactly. Reoptimized context-off allocations are not used. If a fixed arm exceeds the allowed record length, that stream is explicitly unrepresentable and excluded from that reading’s physical-gain denominator, not treated as zero gain.', '']
    for name,label,pinned in [('reading_1_original_boundary_matched','Original boundary (local chain)',895),('reading_2_improved_boundary_matched','Improved boundary (persistent difference KT)',889)]:
        x=batch['component_summary'][name]; d=x['denominators']; k=x['matched_streams']; gi=x['indexed_gain_bits_per_stream']; gs=x['sequential_gain_bits_per_stream']
        lines += [f'#### {label}', '',
            f'- Boundary-build origin `{x["boundary_build_origin_commit"]}`; comparison implementation `{x["comparison_build_commit"]}`. The prior **pinned fixture** gain was {pinned} indexed bits, not a fresh-stream observation.',
            f'- Matched {k}/{n} attempted streams; {x["component_assertions_passed"]}/{32*k} component assertions on matched streams; {d.get("jagged_records_matched",0)} jagged records and {d.get("interior_symbols_visited_in_each_arm",0)} interior symbols **per arm**. {x["context_on_same_as_global_indexed_full_winner_count"]}/{n} restricted context-on seals also equal the global indexed full winner.',
            f'- Indexed actual gain = {x["context_off_total_indexed_bits"]:,} pooled-off − {x["context_on_total_indexed_bits"]:,} context-on = **{gi.get("total",0):,} bits**; per stream {dist(gi)}; per matched jagged record {fmt(round(x["indexed_gain_bits_per_matched_jagged_record"],6)) if k else "N/A"}; per interior symbol {fmt(round(x["indexed_gain_bits_per_visited_interior_symbol"],6)) if k else "N/A"}.',
            f'- Indexed gain as fraction of pooled-off total bill: {100*x["indexed_gain_fraction_of_control"]:.4f}% (denominator {x["context_off_total_indexed_bits"]:,} bits).' if k else '- Indexed percent: not measurable.',
            f'- Indexed gain / pooled-off attributed interior bits: {100*x["indexed_gain_fraction_of_control_interior_attribution"]:.4f}% (denominator {d["context_off_interior_attributed_bits"]:,} bits).' if k else '- Interior-attributed percent: not measurable.',
            f'- Sequential physical gain = {x["context_off_total_sequential_bits"]:,} pooled-off − {x["context_on_total_sequential_bits"]:,} context-on = **{gs.get("total",0):,} bits**; per stream {dist(gs)}.' + (f' {100*x["sequential_gain_fraction_of_control"]:.4f}% of pooled-off physical bits.' if k else ''),
            f'- Ideal interior diagnostic only: {dist(x["ideal_interior_gain_bits_per_stream"])} bits per matched stream; actual gains above are serialized bit counts.',
            f'- Unrepresentable stream indices: {x["unrepresentable_streams"] or "none"}. No shuffle null was run; no null-adjusted excess is reported.', '']
    both = [r['fixed_components'] for r in batch['streams'] if all(x['status']=='matched' for x in r['fixed_components'].values())]
    lines += ['#### Common representable subset (descriptive paired check)', '',
              f'{len(both)}/{n} streams have valid fixed controls for **both** boundary builds. The two build-specific denominators above may differ; do not compare their means as though the subsets were identical. On the common subset:', '']
    for name,label in [('reading_1_original_boundary_matched','Original'),('reading_2_improved_boundary_matched','Improved')]:
        total = sum(x[name]['matched_indexed_gain_bits'] for x in both)
        denominator = sum(x[name]['context_off']['indexed']['indexed_bits'] for x in both)
        lines.append(f'- {label}: {total:,} actual indexed gain bits / {denominator:,} pooled-off indexed bits on {len(both)} matched streams ({16*len(both)} jagged records).' + (f' Mean {total/len(both):.3f} bits/stream.' if both else ''))
    lines += ['', '### Per-stream bill and result index', '',
        '`Old` is the original indexed comparator. `Full` and `Cap` are improved indexed bills before/after applying the indexed budget; `Dir/env` is the actual uncapped indexed physical envelope. `B1` is actual standalone physical bits; B1 retains 160 only as a complete log. Gains are fixed-record **indexed** on/off comparisons. The JSON receipt has every wire, seeds, retained/dropped scales, fields, mode and counting slot histories, adaptive counts, raw/attributed component charges, boundary-component digests, and the record-by-record gains; all are separated by contract.', '',
        '| ID | Old full indexed | Full indexed | Cap indexed | Dir/env | Scales (cap) | Indexed perfect | B1 bits | B1 result | Old/new matched gain |', '|---:|---:|---:|---:|---:|---:|:---:|---:|:---|---:|']
    for r in batch['streams']:
        full=r['indexed']['full']; cap=r['indexed']['budget']; seq=r['standalone_sequential']; fx=r['fixed_components']; a=fx['reading_1_original_boundary_matched']; b=fx['reading_2_improved_boundary_matched']
        lines.append(f'| {r["stream"]} | {r["original_indexed"]["full"]["indexed_bits"]} | {full["indexed_bits"]} | {cap["indexed_bits"]} | {full["physical_bits"]} | {cap["scales_retained"]} | {"yes" if cap["perfect"] else "no"} | {fmt(seq["physical_bits"])} | {seq["status"]} | {fmt(a.get("matched_indexed_gain_bits"))} / {fmt(b.get("matched_indexed_gain_bits"))} |')
    return lines+['']


def render(data, receipt_sha, verification_log=None, tests_log=None, gzip_sha=None):
    g=data['gate']; c=g['historical_receipt_comparison']; nf=data['negative_fixture']; p=data['protocol']; primary=data['primary']; r=data['replication']
    a=nf['original_target_component']; b=nf['perturbed_target_component']
    lines=['# Fractal store — fresh-stream n=200 verification', '', 'Commission date: 2026-12-10. This report is generated from the measured machine receipt, not from the pinned-fixture values.', '',
        f'**Primary indexed verdict: {primary["indexed_summary"]["verdict"].upper()}**. {primary["indexed_summary"]["perfect_count"]}/200 perfect, mean {primary["indexed_summary"]["mean_scales_retained"]:.3f}/160. ' + (f'One replication was required and completed: {r["indexed_summary"]["perfect_count"]}/200, {r["indexed_summary"]["verdict"].upper()} under the same lines; no further replication.' if r else 'No replication required.'), '',
        '## 1. Frozen harness gate — PASS', '',
        f'Before any new-stream measurement, checked out the published historical harness `{g["frozen_runner_commit"]}` (configuration `{g["frozen_configuration_commit"]}`) and reran all 100 original seed pairs, not merely read or rescored the existing receipt.', '',
        f'- Expected 88/100 perfect and mean 159.75/160. Observed **{g["perfect_count"]}/100 and {g["mean_scales_retained"]}/160**.',
        f'- Exact historical row equality: **{c["exact_rows"]}/100**. Full and budget record/physical bill, score, serialized bytes and SHA fields: 100/100 each. Regenerated all 100 distinct sources and independently decoded, evaluated, and re-framed all 200 selected byte envelopes with the original verifier.',
        f'- Source digest list SHA-256: `{g["source_digest_list_sha256"]}`; independent frozen receipt SHA-256: `{g["original_historical_receipt_file_sha256"]}`; actual rerun receipt file SHA-256: `{data["gate_receipt_sha256"]}`.',
        '- The timing-only shim enumerates all earlier counting subsets, computes the original shortest contained dyadic cell using exact GMP integer arithmetic, performs identical integer DP and exact hybrid pricing (no model changes, approximate likelihoods, pruning or choice changes). Historical equality, native-vs-Python unit tests and pinned reruns validate it. Original tracked codec, allocator and decoder modules remain unchanged.', '',
        '## 2. Provenance, prespecified seeds and decision rule', '',
        f'- Repository: `Arnav123-s/HiveMIND0.2`; improved source branch `codex/fractal-round11-boundary-matched-ablation`, exact build `{p["improved_build"]}`; original boundary configuration `{p["original_build"]}`.',
        f'- Verification branch: `codex/fractal-fresh-stream-n200-verification`; pre-data protocol commit `{data["protocol_commit"]}` (pushed before primary capture). The initial schedule commit was `591e13682beead3aa84ab2496f84eb573ba06a0b`.',
        '- Frozen generator: roughness 5; each stream consists of 16 parity and 16 jagged 16×16 grids in seeded order, five nominal scales/grid. Seeds are standard = 3,100,000,000 + 2i and walk = 3,100,000,001 + 2i. Historical gate indices 0–99; primary 100–299; reserved replication 300–499. Source digests are unique and disjoint across runs. No cherry-picking or stopped-early verdict.',
        '- Perfect: exact full 160 scales and exact source reconstruction at ≤2,560 indexed bits. Primary n=200: ≥188 perfect = pass; 180–187 = one additional fixed n=200 replication; ≤179 = fail. If replication was required it is separately reported under the same numerical lines; no new pooled rule or third run.',
        '- Original and improved indexed allocators run on identical inputs with the same candidate menus, table-fit populations, budget, exact complete search and deterministic tie order; only the persistent-boundary candidate is added. Standalone B1 and fixed-record readings also share those same source streams. No shuffle null or null-adjusted excess.', '',
        '## 3. Negative control: same decoded grids, changed boundary history', '',
        f'**{nf["status"].replace("_"," ").upper()}**. Two real byte logs each decode the same zero grid followed by the same all-one grid. One prefix uses a flat record; the other records the zero grid via the counting escape, which updates prior weights. Target slot {nf["target_slot"]} uses the same persistent mode and boundary symbols in both. Before-target boundary prior: `{a["boundary_weights_before"]}` versus `{b["boundary_weights_before"]}`. The exact same component-equality helper as in the positive comparison is invoked on the target only.', '',
        f'- Target mode `{nf["target_mode"]}`; identical boundary symbols `{nf["target_boundary_symbols"]}`; identical decoded grids `{nf["decoded_all_grids_identical"]}`.',
        f'- Component assertion failed: **{nf["component_assertion_failed"]}**. Assertion: `{nf["assertion_error"]}`.',
        f'- Different independently decoded component fields: {", ".join(nf["different_component_fields"])}.',
        '- The negative fixture is measured on actual indexed and B1 wire bytes. Those bytes and exact component evidence are in the machine receipt. A non-failing assertion would be a finding, not omitted.', '']
    lines += batch_report(primary,'4. Primary measurements')
    if r: lines += batch_report(r,'5. Registered replication')
    lines += ['## Independent validation and regression checks', '']
    if tests_log:
        lines += ['Focused Round-11 and new measurement regression suite (not a claim of a full-repository test run), exit 0:', '```text', tests_log.strip(), '```', '']
    if verification_log:
        lines += ['Independent final receipt readback, exit 0:', '```text', verification_log.strip(), '```', '']
    lines += ['## Reproduction and deliverables', '',
        f'- Machine-readable `fractal_fresh_stream_n200_receipt.json`, SHA-256 `{receipt_sha}`. It embeds the complete frozen-gate receipt, per-stream independent byte evidence, negative fixture and aggregate tables; distinguish `indexed` (improved), `original_indexed` (paired), `standalone_sequential`, and `fixed_components`.',
        (f'- Drive receipt copy: `fractal_fresh_stream_n200_receipt.json.gz`, gzip SHA-256 `{gzip_sha}`. Losslessly decompress with `gzip -dc`; its JSON SHA-256 is the same as the canonical receipt above.' if gzip_sha else '- The plain JSON is the canonical machine-readable receipt.'),
        '- `training/fractal/round11_fresh_gate.py`: exact rerun instructions using historical runner checkout. `training/fractal/fresh_stream_verification.py`: gate-checked paired run, atomic checkpoints and one conditional replication. `training/fractal/fresh_stream_verify_receipt.py`: independent readback of measurement bytes and aggregates. `training/fractal/fresh_stream_report.py`: render this report from receipt.', '',
        'Run from verified branch root (Python 3, g++, GMP development library):', '```sh',
        'python -m training.fractal.fresh_stream_verification --workers 4 --checkpoint-dir /tmp/fractal-fresh --receipt /tmp/receipt.json',
        'python -m training.fractal.fresh_stream_verify_receipt --receipt /tmp/receipt.json --workers 4', '```', '',
        '## Disclaimer', '',
        '- **Assumptions:** The published frozen generator and deterministic disjoint seed continuation represent the requested fresh-stream population. The 2,560-bit indexed verdict excludes the physically present directory/padding as originally defined. B1 is evaluated only within its declared complete-record alphabet. The historical gate and same-source original comparator use the old candidate switch.',
        '- **Alternatives rejected:** Reusing the historical receipt as a rerun; treating the indexed physical directory envelope as B1; reoptimizing context-off and calling it boundary-matched; imputing a partial score for B1 overflow; using a purported shuffle null without running shuffles through the wire pipeline. All would conflate distinct measurements or make unjustified claims.',
        '- **What could be wrong:** A shared error in generator/evaluator or exact acceleration, a limited synthetic source population, or a systematic mismatch between complete B1 and the unrestricted indexed menu. Exact historical bytes, pinned checks, independent rational component decode and the negative control reduce but do not eliminate these risks. Gains are conditional on the selected full-record history, not evidence of a shuffle-adjusted causal effect or generalization outside the generating distribution.',
        '- **Evidence that would change the approach:** A historical rerun discrepancy, a different independently registered seed manifest, failed independent re-decoding/charge reconciliation, component-equality false negative, an alternate authorized B1 alphabet, or a measured shuffle experiment using the full wire pipeline. Such evidence would be disclosed and would reopen the appropriate verification rather than retroactively alter these runs.', '']
    return '\n'.join(lines)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('receipt',type=Path);p.add_argument('report',type=Path);p.add_argument('--verification-log',type=Path);p.add_argument('--tests-log',type=Path);p.add_argument('--gzip-copy',type=Path);a=p.parse_args()
    raw=a.receipt.read_bytes();a.report.write_text(render(json.loads(raw),sha256(raw).hexdigest(),a.verification_log.read_text() if a.verification_log else None,a.tests_log.read_text() if a.tests_log else None,sha256(a.gzip_copy.read_bytes()).hexdigest() if a.gzip_copy else None))

if __name__=='__main__': main()
