"""Recompute the pilot verdict from the two raw receipts, never from a pass flag."""
from hashlib import sha256
import math
from statistics import mean, median

from . import ARMS, BLOCK, HORIZON, PANEL_TARGETS, SEED, STEPS, WIDTH, fresh_count
from .data import DOMAINS
from .replay import Replay

MIN_FORGETTING = 0.030
MAX_LATENCY = 1.15


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def summarize(arm, evidence, sessions, panels):
    rows = evidence["sessions"]
    require(evidence["arm"] == arm and evidence["seed"] == SEED, "wrong policy or seed")
    require(len(rows) == len(sessions) == HORIZON, "need 400 completed sessions")
    require(evidence["fresh_sha"] == sha256(b"".join(sessions)).hexdigest()
            and evidence["panels_sha"] == sha256(b"".join(panels)).hexdigest()
            and evidence["panel_targets"] == PANEL_TARGETS, "wrong tape or probes")
    # Rebuild the schedule without a learner. Check dose and actual replay bytes,
    # including the first empty draw and the two distinct earlier slots thereafter.
    policy = Replay(arm, SEED)
    scores = [evidence["initial"]]
    for i, (raw, row) in enumerate(zip(sessions, rows)):
        slots, old = policy.session(raw, lambda _: None)
        require(row["step"] == STEPS * (i + 1) and row["seen"] == policy.seen
                and row["replay_targets"] == (STEPS - fresh_count(i)) * WIDTH
                and row["slots"] == slots and row["replay_sha"] == sha256(b"".join(old)).hexdigest(),
                f"unmatched replay or clock at {i+1}")
        require(all(type(row[key]) is int and row[key] > 0
                    for key in ("cycle_ns", "train_ns", "cpu_ns", "peak_bytes", "snapshot_bytes"))
                and row["cycle_ns"] >= row["train_ns"], "invalid resource measurement")
        if (i + 1) % BLOCK == 0:
            scores.append(row["bpb"])
    require(all(len(s) == len(DOMAINS) and
                all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in s)
                for s in scores), "invalid bpb")
    replay = sum(r["replay_targets"] for r in rows)
    fresh = policy.seen * WIDTH
    require(5 * replay >= fresh, "replay under 20% of fresh targets")
    gains = [scores[i][i] - scores[i+1][i] for i in range(len(DOMAINS))]
    cycles = sorted(row["cycle_ns"] for row in rows)
    return dict(fresh_targets=fresh, replay_targets=replay, acquired_bpb=scores[1][0],
                final_bpb=scores[-1][0], forgetting_bpb=scores[-1][0] - scores[1][0],
                acquisition_gains_bpb=dict(zip(DOMAINS, gains)), new_gain_bpb=mean(gains[1:]),
                median_ms=median(cycles)/1e6, p95_ms=cycles[math.ceil(.95 * HORIZON) - 1]/1e6, max_ms=max(cycles)/1e6,
                cycle_s=sum(cycles)/1e9, train_s=sum(r["train_ns"] for r in rows)/1e9,
                cpu_s=sum(r["cpu_ns"] for r in rows)/1e9,
                peak_bytes=max(r["peak_bytes"] for r in rows),
                max_snapshot_bytes=max(r["snapshot_bytes"] for r in rows))


def decide(pair, sessions, panels):
    """A valid pilot can inform keep/drop only. No screen is implemented here."""
    result = dict(valid=False, action="DROP")
    try:
        require(set(pair) == set(ARMS), "expected only reservoir and simhash")
        require(len(panels) == len(DOMAINS) and
                all(len(p) == PANEL_TARGETS // WIDTH * (WIDTH + 1) for p in panels),
                "incomplete probes")
        require(pair["reservoir"]["initial"] == pair["simhash"]["initial"],
                "unpaired initialization")
        summary = {a: summarize(a, pair[a], sessions, panels) for a in ARMS}
        stock, candidate = (summary[a] for a in ARMS)
        delta = stock["forgetting_bpb"] - candidate["forgetting_bpb"]
        latency = candidate["median_ms"] / stock["median_ms"]
        gain_loss = stock["new_gain_bpb"] - candidate["new_gain_bpb"]
        result.update(arms=summary, retention_delta_bpb=delta, latency_ratio=latency,
                      cycle_total_ratio=candidate["cycle_s"] / stock["cycle_s"],
                      train_ratio=candidate["train_s"] / stock["train_s"],
                      new_gain_loss_bpb=gain_loss,
                      final_advantage_bpb=stock["final_bpb"] - candidate["final_bpb"],
                      program_effect_and_gain_ok=delta >= .010 and gain_loss <= .005)
        # This check belongs here even when a caller supplies a winning treatment.
        # Compare the endpoints directly to avoid cancellation at the exact floor.
        if stock["final_bpb"] < stock["acquired_bpb"] + MIN_FORGETTING:
            return dict(result, reason="INVALID: reservoir forgetting below 0.030 bpb at 400")
        if stock["acquisition_gains_bpb"][DOMAINS[0]] <= 0:
            return dict(result, reason="INVALID: stock did not acquire the oldest domain")
        result["valid"] = True
        if delta <= 0:
            return dict(result, reason="no improvement over reservoir")
        if max(latency, result["cycle_total_ratio"]) > MAX_LATENCY:
            return dict(result, reason="median or total cycle time exceeds 1.15x reservoir")
        return dict(result, action="KEEP", reason="pilot improvement within latency limit")
    except (KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
        return dict(result, valid=False, action="DROP", reason=f"INVALID: {exc}")
