"""S-W26 T4 protocol and receipt checks. Importable without torch in the Colab driver."""
from decimal import Decimal
import math
import re
import statistics


BASE = "a985689adcc4342e6afb7778a216e353005c42d5"
ARMS, SEEDS = ("s_w22", "s_w26"), (0, 1, 2)
PLAN = tuple((seed, arm) for seed in SEEDS for arm in (ARMS[::-1] if seed % 2 else ARMS))
SPEED_LINE, BPB_LINE, VRAM_LINE = 1.25, 0.005, 1.15
STEPS, BATCH, CTX = 2000, 12, 512
TRAIN_TARGETS = STEPS * BATCH * CTX
CORPUS_BYTES, HELD_BYTES, HELD_BLOCKS = 350_000_000, 2_000_000, 256
CORPUS_SHA = "b7d20f396255e72c2b660eefcff94c26af0d97855645fa7bd6564d0d63be12a9"
TRAIN_SHA = "f7026989ae6b94c23decea6b78fe9364271fc7a67deb7d1273ce8d68c08c0d51"
HELD_SHA = "8bbd15d92176360bf95ec3aaef7ca9a71c0cce682d62eff2e9907377a0c54f37"
FIXTURE = "af442d9315aeb611fc1494626b5c02ea1853fdc33cc22feeec163f5f45d709da"
TARGET = "6314729cf36b28b2ff17f7fe91a63d0618c3a7c200a125bdbc26df40b168df5e"


def _hex(value, size=64):
    return isinstance(value, str) and len(value) == size and re.fullmatch("[a-f0-9]+", value) is not None


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _valid_runtime(rt):
    return (isinstance(rt, dict) and rt.get("capability") == [7, 5]
            and isinstance(rt.get("gpu"), str) and re.search(r"\bT4\b", rt["gpu"])
            and all(isinstance(rt.get(k), str) and rt[k].strip()
                    for k in ("gpu_uuid", "driver", "torch", "cuda", "triton"))
            and rt.get("deterministic") is True and rt.get("cudnn_deterministic") is True
            and rt.get("matmul_precision") == "highest" and rt.get("cublas") == ":4096:8")


def _invalid(r, mode, seed, arm, candidate):
    """Validate the requested run, including work and precision actually reported."""
    if not isinstance(r, dict):
        return ["receipt"]
    n = STEPS if mode == "race" else 200
    expected = dict(mode=mode, arm=arm, seed=seed, trainer_commit=BASE if arm == ARMS[0] else candidate,
                    status="DONE", planned_steps=n, attempted_steps=n, completed_updates=n,
                    params=85_169_664, loss_scale=1.0 if mode == "reference" else 256.0,
                    nan_events=0, overflow_events=0, events=[])
    if mode == "race":
        expected.update(train_targets=TRAIN_TARGETS, held_targets=HELD_BLOCKS * CTX,
                        corpus_sha256=CORPUS_SHA, train_prefix_sha256=TRAIN_SHA, held_sha256=HELD_SHA)
    else:
        expected.update(fixture=FIXTURE)
    if mode != "reference":
        expected.update(fused_votes=48 * n, fused_casts=576 * n)
    bad = [k for k, v in expected.items() if r.get(k) != v or isinstance(r.get(k), bool)]
    if mode == "reference" and any(k in r for k in ("fp16_probe", "fused_votes", "fused_casts")):
        bad.append("FP32 reference path")
    if r.get("v3_enabled") is not (arm == ARMS[1]):
        bad.append("v3_enabled")
    if r.get("fill_uninitialized_memory") is not (arm == ARMS[0]):
        bad.append("fill_uninitialized_memory")
    if arm == ARMS[1] and r.get("prepared") != 48 * n:
        bad.append("prepared")
    if not _valid_runtime(r.get("runtime")):
        bad.append("runtime")
    if not _hex(r.get("initial_state_sha256")):
        bad.append("initial_state_sha256")
    if type(r.get("flips")) is not int or r["flips"] < 0:
        bad.append("flips")
    probe = r.get("fp16_probe")
    if mode != "reference" and not (
            isinstance(probe, dict) and probe.get("output_dtype") == "torch.float32"
            and probe.get("overflow_probe_expected") == probe.get("overflow_probe_observed") == 23_040_000
            and probe.get("allow_fp16_accumulation") is False
            and probe.get("allow_fp16_reduced_precision_reduction") is False):
        bad.append("fp16_probe")
    if mode == "race":
        ms, wall = r.get("ms_per_step"), r.get("train_wall_s")
        if not (_finite(ms) and ms > 0 and _finite(wall) and math.isclose(ms, wall * 1000 / n)):
            bad.append("timing")
        if not _finite(r.get("held_bpb")) or r["held_bpb"] < 0:
            bad.append("held_bpb")
        alloc, reserved = r.get("peak_train_allocated_bytes"), r.get("peak_train_reserved_bytes")
        if type(alloc) is not int or type(reserved) is not int or not 0 < alloc <= reserved:
            bad.append("VRAM")
    return bad


def _valid_checkpoints(r):
    states = r.get("checkpoints")
    if not isinstance(states, list) or len(states) != 201:
        return False
    for i, state in enumerate(states):
        if (not isinstance(state, dict) or type(state.get("flips")) is not int
                or state["flips"] < 0 or (i == 0 and state["flips"] != 0)
                or (i and not _finite(state.get("loss")))
                or not all(_hex(state.get(k)) for k in (
                    "packed_sha256", "evidence_sha256", "governor_sha256", "rng_sha256"))):
            return False
    return r.get("final") == states[-1] and r["flips"] == states[-1]["flips"]


def check_parity(ref, a, b, candidate_commit):
    """Check the fixed FP32 reference separately, then compare A/B at every update."""
    issues = []
    out = dict(matched=False, matched_checkpoints=0, first_difference=None,
               candidate_commit=candidate_commit, issues=issues)
    if not _hex(candidate_commit, 40) or candidate_commit == BASE:
        issues.append("invalid candidate revision")
    for mode, arm, r in (("reference", ARMS[0], ref), ("parity", ARMS[0], a), ("parity", ARMS[1], b)):
        bad = _invalid(r, mode, 0, arm, candidate_commit)
        if bad:
            issues.append(f"{mode} {arm} invalid fields: {', '.join(bad)}")
        elif not _valid_checkpoints(r):
            issues.append(f"{mode} {arm} missing or invalid checkpoints")
    if issues:
        return out
    for field in ("runtime", "initial_state_sha256"):
        if not ref[field] == a[field] == b[field]:
            issues.append(f"parity {field} mismatch")
    if ref["final"]["packed_sha256"] != TARGET:
        issues.append("FP32 reference mismatch")
    differences = [i for i, (x, y) in enumerate(zip(a["checkpoints"], b["checkpoints"])) if x != y]
    if differences:
        out["first_difference"] = differences[0]
        issues.append(f"FP16 mismatch at checkpoint {differences[0]}")
    out.update(matched=not issues, matched_checkpoints=201 - len(differences),
               fixture=FIXTURE, reference=ref["final"]["packed_sha256"],
               control=a["final"], candidate=b["final"], runtime=a["runtime"],
               initial_state_sha256=a["initial_state_sha256"])
    return out


def summarize(records, candidate_commit, *, local_pass, parity=None):
    """Reject malformed prefixes immediately. Judge performance after all six trials."""
    rows, issues = list(records), []
    if local_pass is not True:
        issues.append("local pre-flight failed or missing")
    if not _hex(candidate_commit, 40) or candidate_commit == BASE:
        issues.append("invalid candidate revision")
    if not (isinstance(parity, dict) and parity.get("matched") is True
            and parity.get("candidate_commit") == candidate_commit and parity.get("issues") == []
            and parity.get("matched_checkpoints") == 201 and parity.get("first_difference") is None
            and isinstance(parity.get("control"), dict) and parity["control"] == parity.get("candidate")
            and parity.get("reference") == TARGET and parity.get("fixture") == FIXTURE
            and _valid_runtime(parity.get("runtime")) and _hex(parity.get("initial_state_sha256"))):
        issues.append("missing or failed T4 parity")
    if len(rows) > len(PLAN):
        issues.append("extra trials")
    initial = {}
    for (seed, arm), r in zip(PLAN, rows):
        bad = _invalid(r, "race", seed, arm, candidate_commit)
        if bad:
            issues.append(f"{arm}/{seed} invalid fields: {', '.join(bad)}")
            continue
        if isinstance(parity, dict) and r["runtime"] != parity.get("runtime"):
            issues.append(f"{arm}/{seed} GPU or runtime changed")
        digest = r["initial_state_sha256"]
        if initial.setdefault(seed, digest) != digest:
            issues.append(f"seed {seed} initial states differ")
    if isinstance(parity, dict) and 0 in initial and parity.get("initial_state_sha256") != initial[0]:
        issues.append("seed 0 did not reproduce the parity initialization")
    if len(set(initial.values())) != len(initial):
        issues.append("different seeds reused an initial state")
    out = dict(decision="FAIL" if issues else "PENDING", issues=issues, local_pass=local_pass,
               base_commit=BASE, candidate_commit=candidate_commit, plan=list(PLAN), parity=parity,
               speed_line=SPEED_LINE, bpb_line=BPB_LINE, vram_line=VRAM_LINE,
               speedup=None, delta_bpb=None, arms={}, pairs=[], raw_trials=rows)
    if issues or len(rows) < len(PLAN):
        return out

    trials = {(r["seed"], r["arm"]): r for r in rows}
    for arm in ARMS:
        summary = out["arms"][arm] = {}
        for field in ("ms_per_step", "held_bpb", "flips", "peak_train_allocated_bytes",
                      "peak_train_reserved_bytes", "nan_events", "overflow_events"):
            values = [trials[seed, arm][field] for seed in SEEDS]
            summary[field] = dict(raw=values, mean=statistics.mean(values), sample_sd=statistics.stdev(values))
    # Use the recorded decimal values at inclusive boundaries. Means are descriptive.
    control_ms = candidate_ms = delta_sum = Decimal(0)
    for seed in SEEDS:
        a, b = (trials[seed, arm] for arm in ARMS)
        x, y = Decimal(str(a["ms_per_step"])), Decimal(str(b["ms_per_step"]))
        delta = Decimal(str(b["held_bpb"])) - Decimal(str(a["held_bpb"]))
        control_ms += x
        candidate_ms += y
        delta_sum += delta
        pair = dict(seed=seed, speedup=float(x / y), delta_bpb=float(delta),
                    delta_flips=b["flips"] - a["flips"])
        if x < Decimal(str(SPEED_LINE)) * y:
            issues.append(f"seed {seed} speedup below threshold")
        if delta > Decimal(str(BPB_LINE)):
            issues.append(f"seed {seed} held-out bpb regression above threshold")
        for kind in ("reserved", "allocated"):
            key = f"peak_train_{kind}_bytes"
            pair[f"{kind}_ratio"] = b[key] / a[key]
            if b[key] > Decimal(str(VRAM_LINE)) * a[key]:
                issues.append(f"seed {seed} {kind} VRAM above threshold")
        out["pairs"].append(pair)
    out.update(decision="FAIL" if issues else "PASS", speedup=float(control_ms / candidate_ms),
               delta_bpb=float(delta_sum / len(SEEDS)))
    return out
