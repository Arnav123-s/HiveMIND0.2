"""Fixed S-W3 vs S-W22 T4 protocol. Judge receipts in execution order."""
from decimal import Decimal
import math
import re
import statistics

BASE = "4e8c4dad75a28b2b113fc7ec44c1207f00132073"
ARMS, SEEDS = ("s_w3", "s_w22"), (0, 1, 2)
PLAN = tuple((seed, arm) for seed in SEEDS for arm in (ARMS[::-1] if seed % 2 else ARMS))
STEPS, BATCH, CTX = 2000, 12, 512
TRAIN_TARGETS = STEPS * BATCH * CTX
CORPUS_BYTES, HELD_BYTES, HELD_BLOCKS = 350_000_000, 2_000_000, 256
CORPUS_SHA = "b7d20f396255e72c2b660eefcff94c26af0d97855645fa7bd6564d0d63be12a9"
TRAIN_SHA = "f7026989ae6b94c23decea6b78fe9364271fc7a67deb7d1273ce8d68c08c0d51"
HELD_SHA = "8bbd15d92176360bf95ec3aaef7ca9a71c0cce682d62eff2e9907377a0c54f37"
SPEED_LINE, BPB_LINE = 1.35, 0.005


def _validate(r, seed, arm, candidate):
    if not isinstance(r, dict):
        return ["receipt"]
    expected = dict(seed=seed, arm=arm, trainer_commit=BASE if arm == ARMS[0] else candidate,
                    status="DONE", planned_steps=STEPS, attempted_steps=STEPS, completed_updates=STEPS,
                    train_targets=TRAIN_TARGETS, held_targets=HELD_BLOCKS * CTX, params=85_169_664,
                    loss_scale=256.0, corpus_sha256=CORPUS_SHA, train_prefix_sha256=TRAIN_SHA,
                    held_sha256=HELD_SHA, nan_events=0, overflow_events=0, events=[])
    invalid = [k for k, v in expected.items() if r.get(k) != v or isinstance(r.get(k), bool)]
    for k in ("held_bpb", "ms_per_step"):
        v = r.get(k)
        if type(v) not in (float, int) or not math.isfinite(v) or v < 0 or (k == "ms_per_step" and not v):
            invalid.append(k)
    if type(r.get("flips")) is not int or r["flips"] < 0:
        invalid.append("flips")
    alloc, reserved = r.get("peak_train_allocated_bytes"), r.get("peak_train_reserved_bytes")
    if type(alloc) is not int or type(reserved) is not int or not 0 < alloc <= reserved:
        invalid.append("VRAM")
    digest = r.get("initial_state_sha256")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        invalid.append("initial_state_sha256")
    rt = r.get("runtime")
    if (not isinstance(rt, dict) or rt.get("deterministic") is not True
            or rt.get("capability") != [7, 5] or not re.search(r"\bT4\b", str(rt.get("gpu")))
            or not all(isinstance(rt.get(k), str) and rt[k].strip()
                       for k in ("gpu_uuid", "driver", "torch", "cuda"))):
        invalid.append("runtime")
    return invalid


def summarize(records, candidate_commit, *, local_pass):
    """Only a valid prefix may remain pending. Any alarm fails the race immediately."""
    rows = list(records)
    issues = []
    if local_pass is not True:
        issues.append("local pre-flight failed or missing")
    if (not isinstance(candidate_commit, str) or candidate_commit == BASE
            or not re.fullmatch("[0-9a-f]{40}", candidate_commit)):
        issues.append("invalid candidate revision")
    if len(rows) > len(PLAN):
        issues.append("extra trials")
    initial, runtime = {}, None
    for (seed, arm), r in zip(PLAN, rows):
        bad = _validate(r, seed, arm, candidate_commit)
        if bad:
            issues.append(f"{arm}/{seed} invalid fields: {', '.join(bad)}")
            continue
        if runtime is None:
            runtime = r["runtime"]
        elif r["runtime"] != runtime:
            issues.append(f"{arm}/{seed} GPU or runtime changed")
        digest = r["initial_state_sha256"]
        if initial.setdefault(seed, digest) != digest:
            issues.append(f"seed {seed} initial states differ")
    if len(set(initial.values())) != len(initial):
        issues.append("different seeds reused an initial state")

    out = dict(decision="FAIL" if issues else "PENDING", issues=issues, local_pass=local_pass,
               base_commit=BASE, candidate_commit=candidate_commit, plan=list(PLAN),
               speed_line=SPEED_LINE, bpb_line=BPB_LINE, speedup=None, delta_bpb=None,
               arms={}, pairs=[], raw_trials=rows)
    if issues or len(rows) < len(PLAN):
        return out

    by_key = {(r["seed"], r["arm"]): r for r in rows}
    for arm in ARMS:
        summary = out["arms"][arm] = {}
        for field in ("ms_per_step", "held_bpb", "flips", "peak_train_allocated_bytes",
                      "peak_train_reserved_bytes", "nan_events", "overflow_events"):
            values = [by_key[seed, arm][field] for seed in SEEDS]
            summary[field] = dict(raw=values, mean=statistics.mean(values), sample_sd=statistics.stdev(values))
    # Compare sums of the recorded decimal values to avoid rounding at inclusive boundaries.
    control_ms = candidate_ms = delta_sum = Decimal(0)
    for seed in SEEDS:
        a, b = (by_key[seed, arm] for arm in ARMS)
        x, y = Decimal(str(a["ms_per_step"])), Decimal(str(b["ms_per_step"]))
        delta = Decimal(str(b["held_bpb"])) - Decimal(str(a["held_bpb"]))
        control_ms += x
        candidate_ms += y
        delta_sum += delta
        out["pairs"].append(dict(seed=seed, speedup=float(x / y), delta_bpb=float(delta),
                                 delta_flips=b["flips"] - a["flips"]))
    if control_ms < Decimal(str(SPEED_LINE)) * candidate_ms:
        issues.append("speedup below threshold")
    if delta_sum > Decimal(str(BPB_LINE)) * len(SEEDS):
        issues.append("held-out bpb regression above threshold")
    out.update(decision="FAIL" if issues else "PASS", speedup=float(control_ms / candidate_ms),
               delta_bpb=float(delta_sum / len(SEEDS)))
    return out
