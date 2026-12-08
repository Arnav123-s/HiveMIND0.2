"""Generate a paired report from completed results, without starting any run."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from .data import COMPOSITION_TARGETS
from .machine import ARMS
from .run import Config, SEEDS, VERSION
from dataclasses import asdict

PHASE_TARGETS = ("A", "B", "C", "C-disjoint", "C-compositional")
REPORTED_TARGETS = PHASE_TARGETS + COMPOSITION_TARGETS  # diagnostic, not extra kill lines


def cost(d, phase):
    hit = d["first90"].get(phase)
    return None if hit is None else hit["phase_switches"]


def spread(xs):
    return stdev(xs) if len(xs) > 1 else 0.0


def fmt(x):
    return "NR" if x is None else f"{x:.3f}" if isinstance(x, float) else str(x)


def compare(left, right, phase, multiplier=1):
    """Compare left cost > multiplier*right cost; handle unavailable thresholds."""
    a, b = [cost(d, phase) for d in left], [cost(d, phase) for d in right]
    if all(v is not None for v in a+b):
        diff = [x-multiplier*y for x,y in zip(a,b)]
        return mean(diff) > 0, f"paired mean difference {mean(diff):.2f} switches (SD {spread(diff):.2f})"
    if all(x is None and y is not None for x,y in zip(a,b)):
        return True, "left never reached 90%; comparator reached in all pairs"
    if multiplier == 1 and all(x is not None and y is None for x,y in zip(a,b)):
        return False, "left reached in all pairs; comparator never reached"
    return None, "right-censored threshold(s); numeric ratio/difference is not identified"


def assess(grid):
    """Predeclared full-grid checks; do not tune thresholds after viewing results."""
    a, b, c, r, rev = (grid[x] for x in ARMS)
    out = []

    def add(name, killed, detail):
        out.append((name, "KILL" if killed is True else "CLEAR" if killed is False else "UNRESOLVED", detail))

    # Aligned phase/log windows; compare across the paired seeds at each one.
    gaps = []
    for i in range(len(a[0]["logs"])):
        ag = mean(d["logs"][i]["gap_pp"] for d in a)
        rg = mean(d["logs"][i]["gap_pp"] for d in r)
        if ag > 15 and rg < 10:
            row = a[0]["logs"][i]
            gaps.append(f"{row['phase']}:{row['examples']} ({ag:.1f}/{rg:.1f} pp)")
    add("Arm 1 — gap >15 pp while Arm 4 <10 pp", bool(gaps),
        ", ".join(gaps) if gaps else "No aligned checkpoint meets both inequalities.")

    # Operational equivalence: all targets & both retention endpoints differ by
    # no more than one paired SD. This is a descriptive rule, not an equivalence test.
    deltas = []
    for p in PHASE_TARGETS:
        pairs = [(cost(x,p),cost(y,p)) for x,y in zip(a,rev)]
        if all(x is not None and y is not None for x,y in pairs):
            ds = [x-y for x,y in pairs]
            deltas.append((p, mean(ds), spread(ds)))
    for p in ("B","C"):
        ds = [x["phases"][p]["a_accuracy"]-y["phases"][p]["a_accuracy"] for x,y in zip(a,rev)]
        deltas.append(("A retention after "+p, mean(ds), spread(ds)))
    different = any(abs(m)>sd for _,m,sd in deltas)
    equivalent = False if different else True if len(deltas)==7 else None
    add("Arm 1 — reverse order performs the same", equivalent,
        "; ".join(f"{p}: mean Δ {m:.3f}, SD {sd:.3f}" for p,m,sd in deltas)
        + ("; threshold(s) NR" if len(deltas)<7 else ""))

    bank_rates = []
    for bank in range(4):
        attempts = sum(d["phases"]["B"]["bank_attempted"][bank] for d in b)
        rejects = sum(d["phases"]["B"]["bank_rejected"][bank] for d in b)
        if attempts:
            bank_rates.append((bank, rejects/attempts))
    add("Arm 2 — B active bank rejection >50%", any(v>.5 for _,v in bank_rates) if bank_rates else None,
        ", ".join(f"bank {i}: {v:.1%}" for i,v in bank_rates) or "No active-bank proposals.")
    killed, reason = compare(b,a,"B")
    add("Arm 2 — B switches-to-90 worse than Arm 1", killed, reason)
    killed, reason = compare(b,r,"C-disjoint")
    add("Arm 2 — C-disjoint worse than Arm 4", killed, reason)
    killed, reason = compare(c,a,"C-compositional",.8)
    add("Arm 3 — C-compositional not at least 20% cheaper than Arm 1", killed, reason)
    killed, reason = compare(c,a,"C-disjoint",2)
    add("Arm 3 — C-disjoint >2× Arm 1", killed, reason)

    winners = []
    details = []
    for arm in ARMS[:3]:
        # Pre-decision: speed must exceed one paired SD. Equal retention
        # counts; require nonnegative mean benefit at BOTH A endpoints.
        # Positive benefit within spread is also non-inferior, not a proven
        # retention improvement; a negative mean is not called equality.
        target_pairs = []  # filled only if all three targets observed
        if all(cost(d,p) is not None for d in grid[arm]+r for p in ("A","B","C")):
            target_pairs = [(sum(cost(x,p) for p in ("A","B","C")),
                             sum(cost(y,p) for p in ("A","B","C"))) for x,y in zip(r,grid[arm])]
        diffs = [x-y for x,y in target_pairs]
        good_cost = bool(diffs) and mean(diffs)>spread(diffs)
        ret = [[x["phases"][p]["a_accuracy"]-y["phases"][p]["a_accuracy"]
                for x,y in zip(grid[arm],r)] for p in ("B","C")]
        good_ret = all(mean(ds) >= -1e-12 for ds in ret)
        if good_cost and good_ret:
            winners.append(arm)
        ctext = f"{mean(diffs):.2f} ± {spread(diffs):.2f}" if diffs else "NR (not rankable)"
        details.append(f"{arm}: cost benefit {ctext}; retention B/C benefit " +
                       "/".join(f"{mean(ds):.3f} ± {spread(ds):.3f}" for ds in ret))
    add("Organization thesis — no primary arm faster than Arm 4 beyond spread with equal-or-better retention",
        not winners, "; ".join(details) + ("; winner(s): "+", ".join(winners) if winners else
        "; no demonstrated winner (censoring limits inference)."))
    return out


def make_report(root):
    root = Path(root)
    grid = {arm: [] for arm in ARMS}
    for arm in ARMS:
        for path in sorted((root/arm).glob("seed_*/result.json")):
            d = json.loads(path.read_text())
            if not d.get("complete") or d["meta"]["arm"] != arm:
                raise ValueError(f"Invalid result {path}")
            grid[arm].append(d)
        grid[arm].sort(key=lambda d: d["meta"]["seed"])
    all_results = [d for ds in grid.values() for d in ds]
    if not all_results:
        raise ValueError("No completed results found")
    # Validate pairing, config, and stream identity before drawing any comparisons.
    configs = {json.dumps(d["meta"]["config"], sort_keys=True) for d in all_results}
    if len(configs) != 1 or any(d["meta"]["version"] != VERSION for d in all_results):
        raise ValueError("Mixed experiment configurations or versions")
    for seed in {d["meta"]["seed"] for d in all_results}:
        if len({d["meta"]["data_sha256"] for d in all_results if d["meta"]["seed"]==seed}) != 1:
            raise ValueError(f"Unpaired data in seed {seed}")
    full = all([d["meta"]["seed"] for d in ds] == list(SEEDS) for ds in grid.values()) and (
        all_results[0]["meta"]["config"] == asdict(Config()))
    output = ["# Switch organization results", "", f"Completed {len(all_results)} results (25 expected for canonical grid). "
              + ("Full paired grid." if full else "Partial/noncanonical grid; no kill verdicts."), "",
              "NR = not reached (or undefined for other metrics). Costs count switches added in the current phase at first 90% crossing.",
              "", "| Arm | Seed | A | B | C | C-disjoint | C-compositional | C same-bank | C cross-bank | A acc after A/B/C | Final gaps A/B/C (pp) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    rows = []
    for d in all_results:
        meta = d["meta"]
        output.append("| "+ " | ".join([meta["arm"], str(meta["seed"])]+[fmt(cost(d,p)) for p in REPORTED_TARGETS]+
                      ["/".join(fmt(d["phases"][p]["a_accuracy"]) for p in ("A","B","C")),
                       "/".join(fmt(d["phases"][p]["gap_pp"]) for p in ("A","B","C"))])+" |")
        for log in d["logs"]:
            row = {"arm":meta["arm"], "seed":meta["seed"], **log}
            for key in ("first90", "prior_phase_accuracy", "phase_mastery",
                        "raw_wire_first_failure", "raw_wire_missing"):
                if key in row:
                    row[key] = json.dumps(row[key], sort_keys=True)
            rows.append(row)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (root/"metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    output += ["", "## Aggregate seed spread", "",
               "Means ± sample SD across completed seeds. NR costs are never imputed; hit counts are shown.",
               "", "| Arm | Target | Hits | Switch cost mean ± SD (all seeds must reach) |",
               "|---|---|---:|---|"]
    for arm, ds in grid.items():
        if not ds:
            continue
        for phase in REPORTED_TARGETS:
            hits = [cost(d, phase) for d in ds if cost(d,phase) is not None]
            value = f"{mean(hits):.2f} ± {spread(hits):.2f}" if len(hits)==len(ds) else "NR"
            output.append(f"| {arm} | {phase} | {len(hits)}/{len(ds)} | {value} |")
    output += ["", "## B/C end metrics", "", "| Arm | Seed | Phase | Held-out | A retained-correct | Guard reject | Pair crosstalk | Switch crosstalk | Winning-margin decay | Signed-margin decay |",
               "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for d in all_results:
        for p in ("B","C"):
            row = d["phases"][p]
            output.append("| "+" | ".join([d["meta"]["arm"], str(d["meta"]["seed"]), p]+
                          [fmt(row[k]) for k in ("heldout","a_retained_correct","guard_rejection","crosstalk",
                           "crosstalk_switch_fraction","a_margin_decay","a_signed_margin_decay")])+" |")
    output += ["", "## C composition diagnostic", "",
               "The composition subtype describes the two ingredients' A/B source domains. "
               "Same-bank uses their common domain; cross-bank uses an exclusive source domain.",
               "", "| Arm | Seed | C-disjoint | C-compositional | Same-bank accuracy | Cross-bank accuracy |",
               "|---|---:|---:|---:|---:|---:|"]
    for d in all_results:
        row = d["phases"]["C"]
        output.append("| "+" | ".join([d["meta"]["arm"], str(d["meta"]["seed"])] +
                      [fmt(row[k]) for k in ("C-disjoint", "C-compositional", *COMPOSITION_TARGETS)])+" |")
    output += ["", "## Phases mastered (reported only; not a kill line)", "",
               "Count initial consecutive phases with simultaneous phase-end target >=90% and every "
               "earlier phase's current accuracy >=90% of its own end-of-phase accuracy. "
               "A transient first crossing does not count as sustained mastery.",
               "", "| Arm | Seed | Phases mastered (0–3) | A/B/C joint success | Earlier retention at phase end (current / reference) |",
               "|---|---:|---:|---|---|"]
    for d in all_results:
        records = d["mastery"]
        flags = "/".join("yes" if records[p]["joint_success"] else "no" for p in ("A","B","C"))
        checks = "; ".join(f"{p}:{q} {v['current']:.3f}/{v['reference']:.3f}"
                           for p in ("B","C") for q,v in records[p]["prior_retention"].items())
        output.append(f"| {d['meta']['arm']} | {d['meta']['seed']} | {d['phases_mastered']} | {flags} | {checks} |")
    output += ["", "## Raw-wire recoverability audit", "",
               "Structural proposal support is checked at every example and after freeze transitions, "
               "before guard or common budget restrictions. Wire numbers below are 1-based. "
               "Columns never allow selector wires in vote proposals; a fully frozen stack has no legal proposal. "
               "These are audit violations, not additional kill lines.",
               "", "| Arm | Seed | Status | First structural failure (phase:examples completed; layer; missing wires) |",
               "|---|---:|---|---|"]
    for d in all_results:
        fail = d["raw_wire_first_failure"]
        status = ("FAIL" if fail else "FAIL (reachable state)" if d["meta"]["arm"]=="stack"
                  else "PASS in observed stream")
        if fail:
            wires = fail["missing_wires"]
            names = "all 64" if len(wires)==64 else ", ".join(str(w+1) for w in wires)
            msg = f"{fail['phase']}:{fail['examples_completed']}; layer {fail['layer']}; {names}"
        else:
            msg = ("not observed; forced plateau test reaches layer 5 below budget, all 64 wires lost"
                   if d["meta"]["arm"]=="stack" else "none")
        output.append(f"| {d['meta']['arm']} | {d['meta']['seed']} | {status} | {msg} |")
    output += ["", "## Kill lines", "",
               "**Pre-decision:** equal retention with faster learning counts as beating the baseline. "
               "Speed benefit must exceed one paired seed SD; retention mean benefit must be nonnegative "
               "at both A retention endpoints (equality qualifies, a negative mean does not). "
               "The new subtype and mastery diagnostics do not change any other kill line.", ""]
    if full:
        for name, status, detail in assess(grid):
            output.append(f"- **{status} — {name}.** {detail}")
    else:
        output.append("Pending all 25 canonical runs; smoke/partial results cannot test five-seed spread.")
    output += ["", "## Disclaimer", "",
               "**Assumptions.** Switch cost uses first crossing; phases mastered uses the simultaneous "
               "phase-end test. Held-out rows are split 100 guard/200 assessment. Retention is independent "
               "test accuracy, and the speed win requires one paired SD with nonnegative mean retention. "
               "Cross-bank means one ingredient was not positive in the active A/B bank. Recoverability "
               "refers to structural proposal support, not guard acceptance or common budget exhaustion.", "",
               "**Rejected alternatives and why.** No oracle routing, weighted votes, or relabeling an "
               "unconditioned composition as cross-bank: those would change the primitive or not test true "
               "transfer. No imputed cost for NR, and no silent widening of column masks or unfreezing of layers "
               "to make the audit pass; these would alter the tested organization.", "",
               "**What could be wrong.** NR is censored, not an exact cost; one paired SD is descriptive, "
               "not a significance test. Selector-domain conditioning may affect other arms too. Local raw "
               "wire copies can learn cross-bank pairs directly, and terminal stack freeze may block all "
               "future proposals. Small or partial grids do not establish an organization advantage.", "",
               "**Evidence that would change the approach.** Full paired threshold hit rates, retention "
               "differences, same/cross-bank gaps and actual freeze failures would determine whether a separate "
               "preregistered shared-wire, selector-learning, or capacity-preserving stack ablation is warranted. "
               "See REPORT.md for the complete protocol and assumptions."]
    report = root/"report.md"
    report.write_text("\n".join(output)+"\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/switch_org"))
    print(make_report(parser.parse_args().output))
