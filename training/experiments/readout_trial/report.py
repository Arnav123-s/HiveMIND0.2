"""Render raw paired seed results without rerunning the trial."""
import argparse
from collections import Counter
import json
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
    def compare(title, getter, formatter=lambda x:f"{x:.5f}"):
        out.append(table(["Seed",*ARMS],[[r["seed"],*[formatter(getter(r,a)) for a in ARMS]] for r in seeds]))
        cols = {a:[getter(r,a) for r in seeds] for a in ARMS}
        out.append(f"{title}, paired 95% CI: CMEM − FLAT = {fmt_ci(cols['CMEM'],cols['FLAT'])}; "
                   f"CMEM-PAIRS − CMEM = {fmt_ci(cols['CMEM-PAIRS'],cols['CMEM'])}; "
                   f"CMEM-PAIRS − FLAT = {fmt_ci(cols['CMEM-PAIRS'],cols['FLAT'])}.")
    compare("Accuracy difference",lambda r,a:r["arms"][a]["accuracy"])
    out.append("### Known post-correction leads (class/subtype order)")
    out.append(table(["Seed",*ARMS], [[r["seed"],*[",".join(str(x["lead"]) for x in r["arms"][a]["correction_leads"]) for a in ARMS]] for r in seeds]))
    out.append("## Monotonicity")
    out.append("Falls are measured on affirmative append/seal events; inhibitory seals are re-scored separately.")
    compare("Fall count difference",lambda r,a:r["arms"][a]["monotonicity"]["falls"],str)
    out.append(table(["Seed","Arm","Probe × append checks","Probe × seal checks","Inhibitory seal falls"],
                     [[r["seed"],a,r["arms"][a]["monotonicity"]["append_checks"],
                       r["arms"][a]["monotonicity"]["seal_checks"],
                       r["arms"][a]["monotonicity"].get("inhibitory_falls",0)] for r in seeds for a in ARMS]))
    out.append("## Survival (initial Δ = 4)")
    out.append(table(["Seed",*ARMS],[[r["seed"],*[("survived" if r["survival"][a]["survived"] else "died")+f" (final lead {r['survival'][a]['final_lead']})" for a in ARMS]] for r in seeds]))
    compare("Survival indicator difference",lambda r,a:int(r["survival"][a]["survived"]),str)
    for key,title in [("correlated","Correlated shared cue"),("latent","Latent-bit variant")]:
        out.append(f"## {title}")
        out.append("Exact single-input rival score histograms (score: frequency) and mean score.")
        out.append(table(["Seed","Arm","Histogram"],
                         [[r["seed"],a,", ".join(f"{k}: {v}" for k,v in sorted(Counter(r[key][a]).items()))]
                          for r in seeds for a in ARMS]))
        compare("Mean rival score difference",lambda r,a:float(np.mean(r[key][a])))
    out.append("## Contamination (subtype 0/0 delayed recall)")
    out.append(table(["Seed","Clean","Contaminated","Difference"],
                     [[r["seed"],f"{r['contamination']['clean']:.5f}",f"{r['contamination']['contaminated']:.5f}",
                       f"{r['contamination']['contaminated']-r['contamination']['clean']:+.5f}"] for r in seeds]))
    out.append("Contaminated − clean, paired 95% CI: "+fmt_ci([r["contamination"]["contaminated"] for r in seeds],
                                                            [r["contamination"]["clean"] for r in seeds]))
    out.append("## Composition")
    compare("Two weak cues accuracy difference",lambda r,a:r["composition"][a])
    out.append("## Pre-screens")
    out.append("Fanout: refused placement candidates / attempted ranked candidates on legitimate positives. FLAT has no fanout cap; zero attempts/zero rate is a display convention.")
    out.append(table(["Seed","Arm","Attempts","Refused","Rate","Misses","Consolidations","Copied"],
                     [[r["seed"],a,*[r["arms"][a]["fanout"][k] for k in ("attempts","refused","rate")],
                       *[r["arms"][a]["consolidation"][k] for k in ("misses","consolidations","copied")]]
                      for r in seeds for a in ARMS]))
    compare("Fanout refusal rate difference",lambda r,a:r["arms"][a]["fanout"]["rate"])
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
