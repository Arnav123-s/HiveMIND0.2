"""Charged round-11 interior-context ablation on the pinned S1 fixture.

Separate A/B candidate menus, identical record/allocator contracts. The
original measurement is regenerated and gated *before* pricing B. As in
round 10's single-state control, the decoder is configured for A or B;
there is no per-record change in mode tags or framing.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from . import round9, round10, round11
from . import round11_allocate as allocator

BASE = "2027e3d38a1ec8bd418ab8f772c6a2eb6e56c091"
PINNED_MEASUREMENT_SHA256 = "906f9e9996a7a2d0496d88dca20ddf0d671c9a9ebe44d4278f53444a144d57f2"
PINNED_WIRE_SHA256 = "a0e97efee0ef83cb444f896c50a5b5f7d08a144300cf6509dd9c02da426d6abf"
BUDGET = round11.BUDGET
FULL = round11.FULL


def charged_split(result):
    """Exact disjoint indexed fields, plus the separately charged envelope.

    Do not call a legacy Rice, raw, exception or fallback payload arithmetic.
    The joint-cell attribution is the original round-11 ledger convention.
    """
    fields = Counter()
    for item in result["record_fields"]:
        assert sum(item["fields"].values()) == item["record_bits"]
        fields.update(item["fields"])
    acc = result["accounting"]
    assert sum(fields.values()) == acc["record_bits"]
    boundary = fields.pop("boundary_bits", 0)
    arithmetic = fields.pop("arithmetic_bits", 0)
    tags = sum(fields.pop(k, 0) for k in
               ("mode_tag_bits", "base_prefix_bits", "boundary_flag_bits", "defect_selector_bits"))
    tables = acc["table_bits"]
    other = sum(fields.values())
    assert boundary + arithmetic + tags + tables + other == acc["indexed_bits"]
    assert acc["indexed_bits"] + acc["frame_directory_bits"] + acc["byte_padding_bits"] == acc["physical_bits"]
    return {"boundary_bits": boundary, "interior_arithmetic_bits": arithmetic,
            "tables_bits": tables, "flags_tags_bits": tags,
            "other_legacy_bits": other,
            "other_legacy_fields": dict(fields), "indexed_bits": acc["indexed_bits"],
            "directory_bits": acc["frame_directory_bits"], "padding_bits": acc["byte_padding_bits"],
            "physical_bits": acc["physical_bits"]}


def _gate_a():
    original = round11.measure()
    a = original["results"]["combined"]
    total, score = original["full_retention_bits"], original["score_at_budget"]
    digest = round10.digest(original)
    if (total, score) != (2528, FULL) or digest != PINNED_MEASUREMENT_SHA256:
        raise RuntimeError(f"A gate diverged: {total} bits, {score}/{FULL} at {BUDGET}, "
                           f"measurement SHA-256 {digest}; B not priced")
    for kind in ("full", "budget"):
        if a[kind]["accounting"]["sha256"] != PINNED_WIRE_SHA256:
            raise RuntimeError(f"A {kind} wire diverged; B not priced")
        assert a[kind]["exact_grids"] == 32 and a[kind]["reconstruction_errors"] == 0
    return a, digest


def _measure_b(stream):
    labels = tuple(label for label, _ in stream)
    scenarios = tuple(round11.menus(stream, force_single=True))
    # Round 11's 156 cutoff is only justified by A's feasible round-10 plan.
    # Establish a *B* lower bound with the very same static allocator before
    # cutting the history DP. This cannot exclude any B budget optimum or
    # the unbudgeted full-retention optimum.
    static = [allocator.solve(new, labels, tables, BUDGET, min_score=0)
              for _, tables, _, new in scenarios]
    min_score = max(s["score"] for s in static if s["score"] is not None)
    counting = allocator.counting_candidates(stream, force_single=True)
    plans = []
    summary = []
    for (scenario, tables, _, new), base in zip(scenarios, static):
        sol = allocator.solve(new, labels, tables, BUDGET, counting=counting,
                              min_score=min_score)
        plans.append((scenario, tables, sol["full"], sol))
        summary.append({"scenario": scenario, "offered_tables": tables,
                        "static_budget_score": base["score"], "static_budget_bits": base["used"],
                        "full_bits": sol["full"]["used"], "budget_score": sol["score"],
                        "budget_bits": sol["used"], "frontier": sol["frontier"]})
    f = min(plans, key=lambda r: (r[2]["used"], tuple(o.record for o in r[2]["allocation"]), r[0]))
    b = min((r for r in plans if r[3]["allocation"] is not None),
            key=lambda r: (-r[3]["score"], -r[3]["noisy_full"], r[3]["used"],
                           tuple(o.record for o in r[3]["allocation"]), r[0]))
    measured = {"full": round11._verify(f[2], f[1], stream, f[0], force_single=True),
                "budget": round11._verify(b[3], b[1], stream, b[0], force_single=True)}
    for kind, result in measured.items():
        assert result["reconstruction_errors"] == 0
        counts = result["accounting"]["counting"]
        assert counts["visited_contexts"] <= 1
        assert all(n == 0 for n in counts["visits"][1:])
        if kind == "full":
            assert result["exact_grids"] == len(stream) and result["exact_pattern_scales"] == FULL
        else:
            assert result["accounting"]["indexed_bits"] <= BUDGET
            assert result["exact_pattern_scales"] >= min_score
    return measured, min_score, summary


def measure():
    a, digest = _gate_a()
    stream = round9.streams()["S1"]
    assert round10.digest(stream) == round11.FIXTURE_SHA256
    b, cutoff, summary = _measure_b(stream)
    result = {"A": a, "B": b}
    for config in result.values():
        for selection in config.values():
            selection["charged_split"] = charged_split(selection)
    af, bf = a["full"]["charged_split"], b["full"]["charged_split"]
    delta = {k: af[k] - bf[k] for k in af if isinstance(af[k], int)}
    return {"base_commit": BASE, "fixture_sha256": round11.FIXTURE_SHA256,
            "budget_bits": BUDGET, "A_measurement_sha256": digest,
            "configurations": result, "B_min_score": cutoff, "B_scenarios": summary,
            "A_minus_B_full_retention_bits": delta["indexed_bits"],
            "A_minus_B_full_retention_split": delta,
            "bits_saved_by_context": -delta["indexed_bits"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measurement", type=Path, required=True)
    args = p.parse_args()
    data = measure()
    args.measurement.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    for arm, result in data["configurations"].items():
        print(f"{arm}: {result['full']['accounting']['indexed_bits']} indexed full-retention bits; "
              f"{result['budget']['exact_pattern_scales']}/{FULL} at {BUDGET}; "
              f"budget charge {result['budget']['accounting']['indexed_bits']}")
    print(f"A minus B: {data['A_minus_B_full_retention_bits']:+d} bits; "
          f"measurement SHA256 {round10.digest(data)}")


if __name__ == "__main__":
    main()
