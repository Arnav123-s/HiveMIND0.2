"""Render raw paired seed results without rerunning the trial."""
import argparse
from collections import Counter
import json
from math import isclose
from pathlib import Path
import numpy as np
from .readout import Arm

ARMS = tuple(a.value for a in Arm)


def paired_ci(a, b):
    """Percentile bootstrap of paired seed-level differences (10,000 draws).

    One seed gives a point estimate only; never fabricate an interval.
    """
    if len(a) != len(b) or not len(a):
        raise ValueError("need equal, nonempty paired samples")
    differences = np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
    point = round(float(differences.mean()),10)
    if len(differences) == 1:
        return point,None,None
    rng = np.random.default_rng(20261207)
    means = differences[rng.integers(0,len(a),(10_000,len(a)))].mean(axis=1)
    lo,hi = np.quantile(means,[.025,.975])
    return point,round(float(lo),10),round(float(hi),10)


def fmt_ci(a,b):
    d,lo,hi = paired_ci(a,b)
    return f"{d:+.5f} [{lo:+.5f}, {hi:+.5f}]" if lo is not None else f"{d:+.5f} (CI unavailable: one seed)"


def table(headers, rows):
    return "\n".join(["| "+" | ".join(headers)+" |",
                      "| "+" | ".join("---" for _ in headers)+" |",
                      *["| "+" | ".join(map(str,row))+" |" for row in rows]])


def candidate_refusal_rate(row, arm):
    """The table and paired estimator must have exactly the same numerator/denominator."""
    fanout = row["arms"][arm]["fanout"]
    attempts, refused = fanout["attempts"], fanout["refused"]
    if not 0 <= refused <= attempts:
        raise ValueError(f"invalid fanout counts: seed {row['seed']}, {arm}")
    rate = refused / attempts if attempts else 0.0
    if not isclose(rate, fanout["rate"], rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"fanout rate disagrees with counts: seed {row['seed']}, {arm}")
    return rate


def score_samples(row, key, arm, expected=None):
    scores = row[key][arm]
    if not scores or any(type(s) is not int or s < 0 for s in scores):
        raise ValueError(f"{key} requires nonnegative integer excess scores: seed {row['seed']}, {arm}")
    if expected is not None and len(scores) != expected:
        raise ValueError(f"{key} probe count mismatch: seed {row['seed']}, {arm}")
    return scores


def render(data):
    seeds = data["seeds"]
    if len({r["seed"] for r in seeds}) != len(seeds):
        raise ValueError("duplicate seed")
    out = ["# Switch-machine readout micro-trial",
           f"Mode: **{data['mode']}**; paired seeds: **{len(seeds)}**.",
           "Intervals: percentile bootstrap of paired seed-level differences (10,000 resamples, fixed bootstrap seed). "
           "No CI for a single seed. Ties are incorrect. All scores are full signed scores.",
           "Configuration: `"+json.dumps(data.get("config",{}),sort_keys=True)+"`.",
           "## Delayed held-out top-1 accuracy (primary)"]
    def compare(title, getter, metric, formatter=lambda x:f"{x:.5f}"):
        out.append(table(["Seed",*[f"{a} {metric}" for a in ARMS]],[[r["seed"],*[formatter(getter(r,a)) for a in ARMS]] for r in seeds]))
        cols = {a:[getter(r,a) for r in seeds] for a in ARMS}
        out.append(f"{title}, paired 95% CI: CMEM − FLAT = {fmt_ci(cols['CMEM'],cols['FLAT'])}; "
                   f"CMEM-PAIRS − CMEM = {fmt_ci(cols['CMEM-PAIRS'],cols['CMEM'])}; "
                   f"CMEM-PAIRS − FLAT = {fmt_ci(cols['CMEM-PAIRS'],cols['FLAT'])}.")
    compare("Accuracy difference",lambda r,a:r["arms"][a]["accuracy"],"accuracy")
    out.append("### Known post-correction leads (class/subtype order)")
    out.append(table(["Seed",*[f"{a} correction leads" for a in ARMS]], [[r["seed"],*[",".join(str(x["lead"]) for x in r["arms"][a]["correction_leads"]) for a in ARMS]] for r in seeds]))
    out.append("## Monotonicity")
    out.append("Falls are measured on affirmative append/seal events; inhibitory seals are re-scored separately.")
    compare("Fall count difference",lambda r,a:r["arms"][a]["monotonicity"]["falls"],"affirmative falls",str)
    if all("falls_before_delay" in r["arms"][a]["monotonicity"] for r in seeds for a in ARMS):
        out.append(table(["Seed","Arm","Affirmative falls before delay","Affirmative falls during delay"],
                         [[r["seed"],a,*[r["arms"][a]["monotonicity"][k] for k in ("falls_before_delay","falls_during_delay")]]
                          for r in seeds for a in ARMS]))
    out.append(table(["Seed","Arm","Probe × append checks","Probe × seal checks","Inhibitory seal falls"],
                     [[r["seed"],a,r["arms"][a]["monotonicity"]["append_checks"],
                       r["arms"][a]["monotonicity"]["seal_checks"],
                       r["arms"][a]["monotonicity"].get("inhibitory_falls",0)] for r in seeds for a in ARMS]))
    out.append("## Survival (initial Δ = 4)")
    out.append(table(["Seed",*[f"{a} survival" for a in ARMS]],[[r["seed"],*[("survived" if r["survival"][a]["survived"] else "died")+f" (final lead {r['survival'][a]['final_lead']})" for a in ARMS]] for r in seeds]))
    compare("Survival indicator difference",lambda r,a:int(r["survival"][a]["survived"]),"survival indicator",str)
    for key,title in [("correlated","Correlated shared cue"),("latent","Latent-bit variant")]:
        out.append(f"## {title}")
        out.append("Single-input rival excess scores (integer score units, not accuracy). Histograms include zero scores.")
        expected = data.get("config",{}).get("cue_probes")
        samples = {(r["seed"],a):score_samples(r,key,a,expected) for r in seeds for a in ARMS}
        out.append(table(["Seed","Arm",f"{title} excess score histogram (score: frequency)"],
                         [[r["seed"],a,", ".join(f"{k}: {v}" for k,v in sorted(Counter(samples[r["seed"],a]).items()))]
                          for r in seeds for a in ARMS]))
        out.append("Pooled score distribution across seeds (each probe counted once):")
        summary = []
        for a in ARMS:
            pooled = [v for r in seeds for v in samples[r["seed"],a]]
            p10, median, p90 = np.quantile(pooled,[.1,.5,.9])
            summary.append([a,len(pooled),f"{p10:.5f}",f"{np.mean(pooled):.5f}",f"{median:.5f}",f"{p90:.5f}",max(pooled)])
        out.append(table(["Arm",f"{title} probe count",f"{key} score P10",f"{key} mean score",f"{key} median score",f"{key} score P90",f"{key} max score"],summary))
        compare("Mean rival score difference",lambda r,a:float(np.mean(samples[r["seed"],a])),f"{key} mean rival score")
    out.append("## Contamination (subtype 0/0 delayed recall)")
    out.append(table(["Seed","CMEM clean subtype recall","CMEM contaminated subtype recall","Recall difference"],
                     [[r["seed"],f"{r['contamination']['clean']:.5f}",f"{r['contamination']['contaminated']:.5f}",
                       f"{r['contamination']['contaminated']-r['contamination']['clean']:+.5f}"] for r in seeds]))
    out.append("Contaminated − clean, paired 95% CI: "+fmt_ci([r["contamination"]["contaminated"] for r in seeds],
                                                            [r["contamination"]["clean"] for r in seeds]))
    out.append("## Composition")
    compare("Two weak cues accuracy difference",lambda r,a:r["composition"][a],"composition accuracy")
    out.append("## Pre-screens")
    out.append("Fanout: refused ranked candidate attempts / attempted ranked candidates on legitimate positives. "
               "A proposal may encounter multiple refused candidates, or no eligible candidate. "
               "FLAT has no fanout cap; zero attempts/zero rate is a display convention.")
    out.append(table(["Seed","Arm","Candidate attempts","Candidate refusals","Candidate refusal rate","Misses","Consolidations","Copied"],
                     [[r["seed"],a,*[r["arms"][a]["fanout"][k] for k in ("attempts","refused")],
                       f"{candidate_refusal_rate(r,a):.8f}",
                       *[r["arms"][a]["consolidation"][k] for k in ("misses","consolidations","copied")]]
                      for r in seeds for a in ARMS]))
    compare("Fanout refusal rate difference",candidate_refusal_rate,"candidate refusal rate")
    pooled = []
    for a in ARMS:
        attempts = sum(r["arms"][a]["fanout"]["attempts"] for r in seeds)
        refused = sum(r["arms"][a]["fanout"]["refused"] for r in seeds)
        pooled.append([a,refused,attempts,f"{refused/attempts:.8f}" if attempts else "N/A"])
    out.append(table(["Arm","Total candidate refusals","Total candidate attempts","Pooled refused / attempted"],pooled))
    if all("positive_proposals" in r["arms"][a]["fanout"] for r in seeds for a in ARMS):
        out.append("Proposal incidence: proposals refused by at least one candidate / all legitimate proposals. "
                   "No switch is dropped: the machine tries another candidate or opens a fresh word. "
                   "Consolidation copies are excluded from proposal counts.")
        def incidence(r,a):
            f = r["arms"][a]["fanout"]
            return f["proposals_with_refusal"]/f["positive_proposals"] if f["positive_proposals"] else 0.0
        out.append(table(["Seed","Arm","Legitimate proposals","Proposals with any refusal","Proposal refusal incidence"],
                         [[r["seed"],a,*[r["arms"][a]["fanout"][k] for k in ("positive_proposals","proposals_with_refusal")],
                           f"{incidence(r,a):.8f}"] for r in seeds for a in ARMS]))
        compare("Proposal refusal incidence difference",incidence,"proposal refusal incidence")
    else:
        out.append("Proposal-level incidence was not stored in this legacy result; candidate counts do not identify distinct proposals.")
    gaps = sorted(seeds[0]["recurrence"],key=int)
    out.append("Split-pattern recurrence: distance between misses in the same class.")
    out.append(table(["Seed","Arm",*gaps],[[r["seed"],a,*[r["recurrence"][g][a]["rate"] for g in gaps]]
                                            for r in seeds for a in ARMS]))
    out.append("Paired 95% CI, rate difference vs shortest gap within arm:")
    out.append(table(["Arm","Gap","Difference [95% CI]"],
                     [[a,g,fmt_ci([r["recurrence"][g][a]["rate"] for r in seeds],
                                  [r["recurrence"][gaps[0]][a]["rate"] for r in seeds])]
                      for a in ARMS for g in gaps[1:]]))
    return "\n\n".join(out)+"\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args(argv)
    args.output.write_text(render(json.loads(args.results.read_text())))


if __name__ == "__main__":
    main()
