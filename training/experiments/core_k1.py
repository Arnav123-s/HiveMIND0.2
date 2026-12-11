"""Core K1: retention on the unchanged Move 1 byte model and MuonBiVote.

CUDA forward/backward, original CPU BiVote finish/install (including CPU RNG).
No proxy learner or alteration of the trainer's voting rule. See manifest.
"""
import argparse
import copy
import csv
import gzip
import hashlib
import json
import os
import random
import statistics
import time
from pathlib import Path

MANIFEST = Path(__file__).with_name("core_k1_manifest.json")
M = json.loads(MANIFEST.read_text())
PRESET = Path(__file__).with_name("core_k9_preset.json")


def replay_reservoir(rows, patterns, seed):
    """Algorithm R over verified A training examples, not evaluation results."""
    preset = json.loads(PRESET.read_text())
    capacity = preset["reservoir_capacity"]
    rng = random.Random(seed + preset["replay_rng_offset"])
    verified = set(patterns["A"])
    slots, seen = [], 0
    for row in rows:
        if row["phase"] != "A":
            continue
        for w in row["train"]["windows"]:
            require(w in verified, "unverified A example")
            seen += 1
            if len(slots) < capacity:
                slots.append(w)
            else:
                i = rng.randrange(seen)
                if i < capacity:
                    slots[i] = w
    require(seen == M["a_steps"] * M["batch"], "missing A examples")
    require(len(slots) == capacity, "incomplete reservoir")
    return slots, rng


def replay_batch(slots, rng):
    return [rng.choice(slots) for _ in range(M["batch"])]


def validate_plain_replay(rows, patterns):
    """Reconstruct the reservoir and every scheduled replay batch offline."""
    preset = json.loads(PRESET.read_text())
    slots, rng = replay_reservoir(rows, patterns, rows[0]["seed"])
    every = preset["replay_every_B_steps"]
    # Verify the ordinary stream RNG is untouched by reservoir/replay draws.
    ordinary = random.Random(rows[0]["seed"])
    for r in rows:
        phase = r["phase"]
        due = phase == "B" and r["step"] % every == 0
        if phase == "A" or phase == "B":
            expected = [ordinary.choice(patterns[phase]) for _ in range(M["batch"])]
            require(r["train"]["windows"] == expected, "ordinary batch changed")
        require(("replay" in r) == due, "replay cadence mismatch")
        if due:
            train = r["replay"]
            require(train["windows"] == replay_batch(slots, rng), "reservoir draw mismatch")
            require(train["correct"] == correct(train["windows"], train["pred"]),
                    "replay correctness mismatch")
    return sum("replay" in r for r in rows)


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def windows():
    # Fixed independent repetitive raw byte streams; all cyclic offsets included.
    # Separate alphabets give an auditable no-conflict construction at ALL causal
    # prefix lengths, not just the final prediction. Both use same model/softmax.
    out = {}
    for label, lo in (("A", 32), ("B", 128)):
        seq = list(range(lo, lo + M["patterns_per_stream"]))
        random.Random(777000 + lo).shuffle(seq)
        buf = seq + seq[:M["context"]]
        out[label] = [bytes(buf[i:i+M["context"]+1]).hex()
                      for i in range(len(seq))]
    return out

def check_conflicts(patterns):
    seen, shared, conflicts = {}, set(), []
    for stream, rows in patterns.items():
        for row in rows:
            w = bytes.fromhex(row)
            for i in range(1, len(w)):
                x, y = w[:i].hex(), w[i]
                if x in seen:
                    old, origin = seen[x]
                    if origin != stream:
                        shared.add(x)
                    if old != y:
                        conflicts.append((x, old, y, origin, stream))
                else:
                    seen[x] = y, stream
    return dict(unique_prefixes=len(seen), shared_prefixes=len(shared),
                contradictions=conflicts)

def accuracy(bits):
    return sum(bits) / len(bits)

def correct(windows_hex, pred):
    require(len(windows_hex) == len(pred), "prediction count mismatch")
    return [int(bytes.fromhex(w)[-1] == p) for w, p in zip(windows_hex, pred)]

def score_rows(rows, patterns):
    """Pure offline reducer. Each prediction and metric can be recomputed."""
    A, B = M["a_steps"], M["b_steps"]
    expected = ([("A", s) for s in range(1, A+1)] +
                [("baseline", 0), ("repeat", 0), ("probe", 1)] +
                [("B", s) for s in range(1, B+1)] +
                [("joint", s) for s in range(1, B+1)])
    require([(r["phase"], r["step"]) for r in rows] == expected,
            "incomplete or out-of-order trace")
    for r in rows:
        for label in ("A", "B"):
            v = r[label]
            require(v["correct"] == correct(patterns[label], v["pred"]),
                    "eval correctness mismatch")
        if r["phase"] in ("A", "B", "joint", "probe"):
            train = r["train"]
            require(len(train["windows"]) == M["batch"], "batch size mismatch")
            require(train["correct"] == correct(train["windows"], train["pred"]),
                    "train correctness mismatch")
            phase = r["phase"]
            allowed = (patterns["A"] + patterns["B"] if phase == "joint"
                       else patterns["B"] if phase == "probe" else patterns[phase])
            require(all(w in allowed for w in train["windows"]), "wrong stream")
        else:
            require(r["train"] is None, "unexpected training during churn control")
    baseline = next(r for r in rows if r["phase"] == "baseline")
    repeat = next(r for r in rows if r["phase"] == "repeat")
    base = baseline["A"]["correct"]
    dup = repeat["A"]["correct"]
    churn = sum(a != b for a,b in zip(base,dup)) / len(base)
    learned = [i for i,v in enumerate(base) if v]
    require(bool(learned), "no learned A patterns")
    floor = sum(not dup[i] for i in learned) / len(learned)
    def retention(row):
        loss = sum(not row["A"]["correct"][i] for i in learned) / len(learned)
        return 1 - max(0, loss-floor)
    b_rows = [r for r in rows if r["phase"] == "B"]
    joint = [r for r in rows if r["phase"] == "joint"]
    curve = [retention(r) for r in b_rows]
    k = M["half_life_sustain"]
    half = next((i+1 for i in range(len(curve)-k+1)
                 if all(x <= .5 for x in curve[i:i+k])), None)
    def best(rs):
        return max((retention(r) for r in rs
                    if accuracy(r["B"]["correct"]) >= M["mastery"]), default=None)
    probe = next(r for r in rows if r["phase"] == "probe")
    first = b_rows[0]
    replay = (probe["state_digest"] == first["state_digest"] and
              probe["train"] == first["train"] and
              all(probe[k] == first[k] for k in ("A", "B")))
    out = dict(a_boundary=accuracy(base), b_peak=max(accuracy(r["B"]["correct"]) for r in b_rows),
               churn_floor=churn, directional_loss_floor=floor,
               half_life_steps=half, right_censored=half is None,
               horizon=B, final_retention=curve[-1], best_sequential_retention=best(b_rows),
               best_reachable_retention=best(b_rows+joint),
               joint_best_retention=best(joint), restore_replay=replay,
               eval_state_unchanged=baseline["state_digest"] == repeat["state_digest"],
               restored_A_exact=first["restored_A_exact"] and joint[0]["restored_A_exact"])
    out["pass"] = (out["a_boundary"] >= M["mastery"] and out["b_peak"] >= M["mastery"]
                   and churn == 0 and replay and out["eval_state_unchanged"]
                   and out["restored_A_exact"])
    return out

def run_seed(seed, dest, patterns, plain_replay=False):
    import torch
    import torch.nn.functional as F
    from training.experiments import micro_lab as ml
    rng = random.Random(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = ml.Tiny(d=M["dim"])
    tr = ml.BiVote(model, gamma=M["gamma"], tau=M["tau"], ortho=True,
                   total_steps=M["a_steps"]+M["b_steps"], seed=seed)
    gpu = copy.deepcopy(model).cuda()
    def sync():
        gpu.load_state_dict(model.state_dict())
    def tensor(ws):
        return torch.tensor([list(bytes.fromhex(w)) for w in ws],
                            device="cuda", dtype=torch.long)
    tests = {key:tensor(ws) for key,ws in patterns.items()}
    @torch.no_grad()
    def eval_patterns():
        gpu.eval()
        result = {}
        for key,x in tests.items():
            p = gpu(x[:,:-1])[:,-1].argmax(-1).tolist()
            result[key] = dict(pred=p, correct=correct(patterns[key], p))
        return result
    config = dict(M, seed=seed)
    def state():
        s = ml._cell_state(model, tr, rng, config, tr.step_n, [])
        s["cuda_rng"] = torch.cuda.get_rng_state_all()
        return s
    def digest():
        return ml._state_digest(state())
    def snapshot():
        # deepcopy: state_dict and trainer tensors alias live storage otherwise.
        return copy.deepcopy(state())
    def restore(s):
        ml._restore_cell(copy.deepcopy(s), model, tr, rng, config)
        torch.cuda.set_rng_state_all(s["cuda_rng"])
        tr.install()  # mandatory: rebuild effective weights and installed bits
        sync()
    def update(ws):
        tr.begin()
        gpu.train()
        gpu.zero_grad(set_to_none=True)
        x = tensor(ws)
        logits = gpu(x[:,:-1])
        p = logits.detach()[:,-1].argmax(-1).tolist()
        loss = F.cross_entropy(logits.reshape(-1, ml.VOCAB), x[:,1:].reshape(-1))
        require(torch.isfinite(loss).item(), "nonfinite loss")
        loss.backward()
        # All shared and binary linear gradients go to the actual upstream trainer.
        for cpu_p, gpu_p in zip(model.parameters(), gpu.parameters()):
            cpu_p.grad = None if gpu_p.grad is None else gpu_p.grad.detach().cpu()
        tr.finish(model, done=(tr.step_n+1)/tr.total)
        sync()
        return dict(windows=ws, pred=p, correct=correct(ws,p), loss=float(loss.detach()))
    def batch(pool):
        return [rng.choice(pool) for _ in range(M["batch"])]
    trace_path = dest / f"seed-{seed}.jsonl.gz"
    rows = []
    with gzip.open(trace_path, "wt", encoding="utf-8") as f:
        def record(phase, step, ws=None, dig=False, replay_ws=None, **extra):
            train = update(ws) if ws is not None else None
            if replay_ws is not None:
                extra["replay"] = update(replay_ws)
            r = dict(seed=seed, phase=phase, step=step, train=train,
                     **eval_patterns(), **extra)
            if dig:
                r["state_digest"] = digest()
            f.write(json.dumps(r,separators=(",",":"))+"\n")
            f.flush()
            rows.append(r)
            if step % 100 == 0:
                print(seed, phase, step, accuracy(r["A"]["correct"]),
                      accuracy(r["B"]["correct"]), flush=True)
            return r
        for i in range(1,M["a_steps"]+1):
            record("A",i,batch(patterns["A"]))
        if plain_replay:
            every = json.loads(PRESET.read_text())["replay_every_B_steps"]
            slots, replay_rng = replay_reservoir(rows, patterns, seed)
            (dest/f"seed-{seed}-reservoir.json").write_text(json.dumps(
                dict(capacity=len(slots), seen=M["a_steps"]*M["batch"], windows=slots,
                     rng_state=replay_rng.getstate()), indent=2))
        baseline = record("baseline",0,dig=True)
        record("repeat",0,dig=True)
        saved = snapshot()
        torch.save(saved, dest/f"seed-{seed}-A-full.pt")
        record("probe",1,batch(patterns["B"]),dig=True)
        restore(saved)
        exact = digest() == baseline["state_digest"]
        for i in range(1,M["b_steps"]+1):
            replay_ws = None
            if plain_replay and i % every == 0:
                replay_ws = replay_batch(slots, replay_rng)
            record("B",i,batch(patterns["B"]),dig=i==1,
                   restored_A_exact=exact,replay_ws=replay_ws)
        if plain_replay:
            require(tr.step_n == M["a_steps"] + M["b_steps"] +
                    M["b_steps"] // every,
                    "wrong number of trainer updates")
        restore(saved)
        exact = digest() == baseline["state_digest"]
        for i in range(1,M["b_steps"]+1):
            # Matched horizon, 50/50 replay ceiling (not B-only retention).
            ws = batch(patterns["A"])[:M["batch"]//2]+batch(patterns["B"])[:M["batch"]//2]
            rng.shuffle(ws)
            record("joint",i,ws,restored_A_exact=exact)
    with gzip.open(trace_path,"rt") as f:
        replay = [json.loads(line) for line in f]
    require(replay == rows, "trace readback mismatch")
    require(torch.are_deterministic_algorithms_enabled(), "determinism disabled")
    return scored_seed(seed, replay, patterns, plain_replay)


def scored_seed(seed, rows, patterns, plain_replay):
    require(all(r["seed"] == seed for r in rows), "seed mismatch")
    result = dict(seed=seed, **score_rows(rows, patterns))
    if plain_replay:
        result["extra_replay_updates"] = validate_plain_replay(rows, patterns)
    else:
        require(not any("replay" in r for r in rows), "unexpected replay; use --plain-replay")
    return result


def compare_plain_replay(report):
    p = json.loads(PRESET.read_text())
    baseline = {r["seed"]: r for r in p["baseline"]}
    require([r["seed"] for r in report["seeds"]] == M["seeds"], "missing or reordered seeds")
    rows = []
    for r in report["seeds"]:
        b = baseline[r["seed"]]
        rows.append(dict(seed=r["seed"], baseline_half_life_steps=b["half_life_steps"],
                         replay_half_life_steps=r["half_life_steps"],
                         replay_right_censored=r["right_censored"],
                         baseline_final_retention=b["final_retention"],
                         replay_final_retention=r["final_retention"],
                         forgetting_gap_reduction=(r["final_retention"]-b["final_retention"])/(1-b["final_retention"]),
                         extra_replay_updates=r["extra_replay_updates"]))
    base_half = statistics.mean(b["half_life_steps"] for b in baseline.values())
    base_final = statistics.mean(b["final_retention"] for b in baseline.values())
    final = statistics.mean(r["final_retention"] for r in report["seeds"])
    gap = (final-base_final)/(1-base_final)
    half_line = base_half*p["half_life_multiplier_line"]
    # A missing 5-step sustained crossing implies it cannot start before
    # horizon - sustain + 2, even if the last few points are below 0.5.
    lower = statistics.mean(r["half_life_steps"] if not r["right_censored"] else
                            r["horizon"]-M["half_life_sustain"]+2 for r in report["seeds"])
    valid = report["verdict"] == "PASS"
    half_met = (True if lower >= half_line else
                False if report["censored_count"] == 0 else None) if valid else None
    gap_met = gap >= p["forgetting_gap_reduction_line"] if valid else None
    return dict(seeds=rows, valid=valid, baseline_half_life_mean=base_half,
                replay_half_life_mean=report["half_life_mean"],
                replay_half_life_mean_lower_bound=lower,
                half_life_line=half_line, half_life_line_met=half_met,
                baseline_final_retention_mean=base_final, replay_final_retention_mean=final,
                forgetting_gap_reduction=gap, gap_reduction_line=p["forgetting_gap_reduction_line"],
                gap_reduction_line_met=gap_met,
                both_lines_met=(False if False in (half_met,gap_met) else
                                True if half_met is True and gap_met is True else None),
                adoption_call="not made")


def summary(results):
    uncensored = [x["half_life_steps"] for x in results if not x["right_censored"]]
    # Do NOT impute a half-life for censored seeds.
    return dict(seeds=results, half_life_mean=statistics.mean(uncensored) if len(uncensored)==3 else None,
                half_life_sample_sd=statistics.stdev(uncensored) if len(uncensored)==3 else None,
                censored_count=len(results)-len(uncensored),
                churn_mean=statistics.mean(x["churn_floor"] for x in results),
                best_reachable_mean=(statistics.mean(x["best_reachable_retention"] for x in results)
                    if all(x["best_reachable_retention"] is not None for x in results) else None),
                pass_line=M["pass_line"], fail_line=M["fail_line"],
                verdict="PASS" if len(results)==3 and all(x["pass"] for x in results) else "FAIL")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--replay",action="store_true",help="offline metrics, no torch or training")
    ap.add_argument("--plain-replay", action="store_true", help="K9: only add verified A replay during B")
    args=ap.parse_args()
    dest=args.out
    dest.mkdir(parents=True,exist_ok=True)
    patterns=windows()
    audit=check_conflicts(patterns)
    require(not audit["contradictions"], "contradictory streams")
    if args.replay:
        require(json.loads((dest/"patterns.json").read_text()) == patterns,"pattern mismatch")
        results=[]
        for seed in M["seeds"]:
            with gzip.open(dest/f"seed-{seed}.jsonl.gz","rt") as f:
                rows=[json.loads(line) for line in f]
            require(all(r["seed"]==seed for r in rows),"seed mismatch")
            results.append(scored_seed(seed,rows,patterns,args.plain_replay))
        report = summary(results)
        if args.plain_replay:
            report["comparison"] = compare_plain_replay(report)
        print(json.dumps(report,indent=2))
        return
    # Fail closed: the requested execution environment is the only one allowed.
    require("COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ,
            "not a Colab runtime")
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    import torch
    require(torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(),
            "Colab T4 required")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)
    require(not any(dest.glob("seed-*.jsonl.gz")), "existing traces: use a new run directory")
    (dest/"manifest.json").write_text(MANIFEST.read_text())
    if args.plain_replay:
        (dest/"preset.json").write_text(PRESET.read_text())
    (dest/"patterns.json").write_text(json.dumps(patterns,indent=2))
    (dest/"contradictions.json").write_text(json.dumps(audit,indent=2))
    start=time.time()
    results=[]
    try:
        for seed in M["seeds"]:
            results.append(run_seed(seed,dest,patterns,args.plain_replay))
        report=summary(results)
    except Exception as exc:
        (dest/"failure.json").write_text(json.dumps(dict(error=repr(exc),completed=results),indent=2))
        raise
    if args.plain_replay:
        comparison = compare_plain_replay(report)
        report["comparison"] = comparison
        (dest/"comparison.json").write_text(json.dumps(comparison,indent=2))
        with (dest/"comparison.csv").open("w",newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(comparison["seeds"][0]))
            w.writeheader()
            w.writerows(comparison["seeds"])
    report.update(gpu=torch.cuda.get_device_name(),torch=torch.__version__,wall_seconds=time.time()-start)
    (dest/"results.json").write_text(json.dumps(report,indent=2))
    with (dest/"results.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(results[0])+["half_life_sample_sd","pass_line","fail_line","verdict"])
        w.writeheader()
        for r in results:
            w.writerow(dict(r,half_life_sample_sd=report["half_life_sample_sd"],
                            pass_line=M["pass_line"],fail_line=M["fail_line"],verdict=report["verdict"]))
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
