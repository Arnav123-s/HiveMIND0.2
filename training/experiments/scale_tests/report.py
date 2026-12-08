"""Read-only analysis of paired results; never invokes the runner."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean, stdev
from math import sqrt

from training.experiments.switch_org.run import SEEDS
from . import probation, freeze, retirement
from .run import Config, VERSION


def spread(ds):
    return stdev(ds) if len(ds) > 1 else 0.0


def interval(ds):
    """Two-sided paired Student-t 95% CI for the five canonical seeds."""
    if len(ds) != 5:
        return None
    half = 2.7764451051977987 * spread(ds) / sqrt(5)
    return mean(ds)-half, mean(ds)+half


def validate(data):
    if data["version"] != VERSION:
        raise ValueError("Unsupported result version")
    rows = data["seeds"]
    ids = [r["seed"] for r in rows]
    if not rows or len(set(ids)) != len(ids):
        raise ValueError("Missing or duplicate seeds")
    for r in rows:
        clean_digests = set()
        for noise in ("0.0", "0.1"):
            arms = r["T1"][noise]
            if set(arms) != set(probation.ARMS):
                raise ValueError("Incomplete T1 paired arms")
            clean_digests.update(v["stream_digest"] for v in arms.values())
            if len({v["label_digest"] for v in arms.values()}) != 1:
                raise ValueError("Unpaired noisy labels")
        if len(clean_digests) != 1:
            raise ValueError("Unpaired T1 clean streams")
        if [v["configuration"] for v in r["T2"]] != list(freeze.CONFIGS):
            raise ValueError("Incomplete T2 configurations")
        for key in ("T3", "T3_saturated"):
            if set(r[key]) != set(retirement.ARMS) or len({v["stream_digest"] for v in r[key].values()}) != 1:
                raise ValueError("Unpaired T3 streams")
    return (not data["smoke"] and tuple(ids) == SEEDS and data["config"] == asdict(Config()))


def verdict(full, killed):
    return "KILL" if full and killed else "CLEAR" if full else "PENDING — NOT EVIDENCE"


def pp(x):
    return f"{100*x:.2f} pp"


def contrast(ds):
    ci = interval(ds)
    sd = pp(spread(ds)) if len(ds) > 1 else "NR (one seed)"
    return f"mean {pp(mean(ds))}; paired SD {sd}; 95% CI " + (
        f"[{pp(ci[0])}, {pp(ci[1])}]" if ci else "NR (requires five seeds)")


def render(data):
    full = validate(data)
    rows = data["seeds"]
    out = ["# Scale mechanism tests", "", "**" + ("CANONICAL FIVE PAIRED SEEDS" if full else
           "SMOKE — NOT EVIDENCE" if data["smoke"] else "PARTIAL/NONCANONICAL — NOT EVIDENCE") + "**",
           f"Seeds: {', '.join(str(r['seed']) for r in rows)}. CLEAR means only that the specified kill line did not fire.",
           "", "## T1 PROBATION", "",
           "Clean prequential accuracy on return, macro-averaged across the two rare rule IDs. Retention uses separate clean stable/overlap probes.",
           "", "| Seed | Noise | Arm | Flips/labels | Return macro | Rare A right/n | Rare B right/n | Retention before → after | Retained correct | Blocked/attempted | Capacity blocked | Guard rejected candidates | Appended/graduated/rejected/pending |",
           "|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|"]
    for r in rows:
        for noise, arms in r["T1"].items():
            for arm, v in arms.items():
                ret = v['retained_correct']
                out.append(f"| {r['seed']} | {float(noise):.0%} | {arm} | {v['flips']}/{v['noisy_label_count']} | {v['accuracy']:.2%} | " +
                           " | ".join(f"{a}/{b}" for a,b in v['per_rule'].values()) +
                           f" | {v['retention_before']:.2%} → {v['retention_after']:.2%} | " +
                           (f"{ret:.2%}" if ret is not None else "NR") +
                           f" | {v['blocked']}/{v['attempts']} ({v['blocked_rate']:.2%}) | {v['capacity_blocked']} | {v['guard_rejected_candidates']} | " +
                           "/".join(str(v[k]) for k in ('appends','graduated','rejected','pending')) + " |")
    out += ["", "Kill lines: 10% noise paired lower 95% CI ≥ +1.00 pp versus **both** comparators (thus also the stronger); "
            "0% noise mean loss < 0 pp versus either kills. Sham matching evidence at 10% (no demonstrated ≥1 pp lower-bound gain) also kills.", ""]
    killed = False
    for noise in ("0.0", "0.1"):
        for arm in ("immediate", "sham"):
            ds = [r['T1'][noise]['evidence']['accuracy']-r['T1'][noise][arm]['accuracy'] for r in rows]
            ci = interval(ds)
            fail = mean(ds) < -1e-12 if noise == "0.0" else ci is not None and ci[0] < .01-1e-12
            killed |= fail
            out.append(f"- Evidence − {arm} at {float(noise):.0%}: {contrast(ds)}.")
    out.append(f"- **Evidence probation: {verdict(full, killed)}.**")
    out += ["", "## T2 FREEZE BYPASS", "", "Legal singleton or wider exact matches; exact minimal witness cost before budget. UNREACHABLE is not a timeout or over-budget cost.", "",
            "| Seed | Configuration | Frozen wires (0-based) | Phase 1 accuracy | Remaining votes | Legal additions | Status |",
            "|---:|---|---|---:|---:|---:|---|"]
    fail_configs = set()
    for r in rows:
        for v in r["T2"]:
            if v['status'] == 'UNREACHABLE' and v['remaining'] > 0 and v['frozen']:
                fail_configs.add(v['configuration'])
            out.append(f"| {r['seed']} | {v['configuration']} | {v['frozen']} | {v['phase1_accuracy']:.2%} | {v['remaining']} | " +
                       (str(v['cost']) if v['cost'] is not None else 'NR') + f" | {v['status']} |")
    out += ["", "Kill line: any frozen configuration with UNREACHABLE and remaining switch budget >0.",
            f"- Observed offending configurations: {', '.join(sorted(fail_configs)) or 'none'}.",
            f"- **Unconditional per-wire freeze: {verdict(full, bool(fail_configs))}.**"]
    out += ["", "## T3 RETIREMENT LONG-GAP", "", "All rare answers evaluated before any returning example can update the machine. Blocked rate = failed recycle / mistaken-example addition attempts.",
            "", "| Seed | Pressure | Arm | Initial → first return | Rules scored | Stable retention | Blocked/attempted | Trunk recycled? | Retired slots | Live/capacity |",
            "|---:|---|---|---:|---:|---:|---|---|---|"]
    for r in rows:
        for key in ("T3", "T3_saturated"):
            for arm,v in r[key].items():
                out.append(f"| {r['seed']} | {key} | {arm} | {v['initial_accuracy']:.2%} → {v['accuracy']:.2%} | {v['first_answer_count']} | {v['stable_retention']:.2%} | "
                       f"{v['blocked']}/{v['attempts']} ({v['blocked_rate']:.2%}) | {v['trunk_recycled']} | {v['retired_slots']} | {v['live']}/{v['capacity']} |")
    diffs = lambda test, key: [r[test]['dependency_preserving'][key]-r[test]['recent_hit'][key] for r in rows]
    acc = diffs('T3', 'accuracy')
    blocked_main = diffs('T3', 'blocked_rate')
    blocked = diffs('T3_saturated', 'blocked_rate')
    out += ["", "Kill lines: paired mean loss strictly greater than one paired sample SD (seed spread). Return collapse uses moderate pressure; recycling uses either moderate or saturated pressure (a separate paired copy, rare rules + 1 novel arrivals).",
            f"- Return accuracy (dependency preserving − recent hit): {contrast(acc)}.",
            f"- **Recent-hit retirement: {verdict(full, mean(acc)>spread(acc)+1e-12)}.**",
            f"- Blocked-addition rate (dependency preserving − recent hit), moderate: {contrast(blocked_main)}.",
            f"- Blocked-addition rate (dependency preserving − recent hit), saturated: {contrast(blocked)}.",
            f"- **Dependency-preserving retirement: {verdict(full, any(mean(ds)>spread(ds)+1e-12 for ds in (blocked_main, blocked)))}.**", "",
            "## Disclaimer", "",
            "**Assumptions.** Binary labels use the original unit-vote winner and lowest-label tie break. T1 probation votes immediately but reserves capacity until its fixed later-evidence window closes; minimum independent matching hits and strict majority of noisy labels determine graduation. Pending votes at stream end are reported, not forced to graduate. T1 clean no-loss means paired mean difference ≥0 versus both controls. Each noisy arm shares the same seeded Bernoulli flips, distinct from clean truth. T2 freezing removes proposal access, not existing votes; a live cached exact-match relay is an explicit structural control. T3 is a capacity-filled constructed DAG, not a learned topology; retirement uses zero hits in the last idle window and ties by slot ID, not full LRU. New additions use raw-only exact matches. A hot stable leaf references the false trunk output, so saturated pressure can exhaust eligible leaves without freeing the trunk. Recycle preserves slot IDs and appends immutable versions; downstream references are live. Seed spread means one paired sample SD, descriptive rather than significance testing.", "",
            "**Alternatives rejected and why.** No clean labels in admission or probation, no guard bypass, no delayed voting in sham (would confound evidence with timing). No stochastic timeout called UNREACHABLE, no imputed infinite cost, and no automatic unfreeze. No cascaded deletion in the recent-hit arm (would change the retirement mechanism), no pre-return repair, no growth beyond capacity.", "",
            "**What could be wrong.** Synthetic distributions and selected mask widths may favor one policy; correlated repeated observations or guard selection could weaken effective independence. T2 proves reachability only for the declared legal proposal grammar and fixed configurations, not learned freeze schedules. T3 isolates retirement with a prebuilt trunk, and slot-order tie-breaks and pressure may dominate; blocked rates condition on each arm's mistakes and do not establish general learning throughput. Smoke values and smoke SDs are not evidence. Full grids have not been run by this build.", "",
            "**What evidence would change the approach.** The five canonical paired seeds and their preregistered kill lines; a replicated evidence advantage over sham with clean noninferiority; a legal witness for a previously unreachable frozen pair; robustness of first-return/blocked tradeoff under alternative preregistered hit windows, graph topologies, tie-breaks and pressure. No mechanism is accepted merely for passing a smoke run."]
    if data.get("verification"):
        index = out.index("## Disclaimer")
        out[index:index] = ["## Build verification", "", *data["verification"], ""]
    return "\n".join(out)+"\n"


def make_report(root):
    root = Path(root)
    data = json.loads((root/"results.json").read_text())
    path = root/"report.md"
    path.write_text(render(data))
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("runs/scale_tests"))
    print(make_report(p.parse_args().output).read_text(), end="")
