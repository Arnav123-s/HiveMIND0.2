"""Recompute the pilot directly from the filed row scores using only the standard library."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent


def digest(obj):
    raw = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(raw.encode()).hexdigest()


def read(folder):
    records = {}
    for name in ("plan", "pilot", "scale", "native"):
        blob = json.loads((folder / (name + ".json")).read_bytes())
        checksum = blob.pop("sha256")
        if digest(blob) != checksum or blob["name"] != name:
            raise ValueError("receipt checksum")
        records[name] = blob["body"]
        if blob["plan"] != digest(records["plan"]):
            raise ValueError("plan binding")
    control, treatment = (records["pilot"][a] for a in ("control", "treatment"))
    if not (control["seed"] == treatment["seed"] == 977 and
            control["initial"] == treatment["initial"] and control["rng"] == treatment["rng"]):
        raise ValueError("unmatched pilot")
    a, b = control["step_ns"], treatment["step_ns"]
    if (len(a), len(b), len(control["b_c"]), len(treatment["b_c"])) != (256, 256, 32, 32):
        raise ValueError("wrong schedule")
    d = treatment["ablation"]
    print(json.dumps(dict(plan=digest(records["plan"]), control_bpb=mean(control["b_c"]),
        treatment_bpb=mean(treatment["b_c"]), gain=mean(control["b_c"])-mean(treatment["b_c"]),
        mean_ratio=sum(b)/sum(a), mean_of_ratios=mean(y/x for x,y in zip(a,b,strict=True)),
        median_ratio=median(b)/median(a), final=mean(treatment["a_after_b"])-mean(control["a_after_b"]),
        interaction=(mean(d["trained_far_shuffle"])-mean(d["trained"])) -
                    (mean(d["reset_far_shuffle"])-mean(d["reset"]))), indent=2))
    return records


def stable(records):
    excluded = {"step_ns", "forward_ns", "eval_cpu_s"}
    return {name: {k:v for k,v in records["pilot"][name].items() if k not in excluded}
            for name in ("control", "treatment")}


if __name__ == "__main__":
    a, b = read(ROOT / "original"), read(ROOT)
    if any(a[k] != b[k] for k in ("scale", "native")) or stable(a) != stable(b):
        raise ValueError("different fixture or non-identical replay")
    print("Identical non-timing pilot fields", digest(stable(a)))
