"""Exact one-sided 97.5% binomial bounds and adjudication of committed looks.

No checker code is imported. A failed/incomplete look cannot produce counts
or a verdict. The checker line and recall-transfer disposition are separate.
"""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path

from common import (EXPECTED_COUNTS, RECORD_BYTES, DECISION_BYTES, UNRESOLVED,
                    require, read_json, sha, digest, write_json_new, json_bytes)
from evidence import (PACKETS_NAME, TRUTH_NAME, seeds_for, validate_panel_shape)


@lru_cache(maxsize=2)
def log_choose(n):
    return tuple(math.log(math.comb(n, j)) for j in range(n+1))


def tail_probability(n, lo, hi, p):
    if p == 0:
        return float(lo == 0)
    if p == 1:
        return float(hi == n)
    lc = log_choose(n)
    lp, lq = math.log(p), math.log1p(-p)
    return math.fsum(math.exp(lc[j] + j*lp + (n-j)*lq) for j in range(lo, hi+1))


def one_sided_bounds(k, n):
    """Clopper--Pearson, each tail alpha = .025; no normal approximation."""
    require(type(k) is int and type(n) is int and n in (400, 2000)
            and 0 <= k <= n, "bounds require a complete preregistered look")
    alpha = 0.025
    if k == 0:
        lower = 0.0
    else:
        left, right = 0.0, 1.0
        for _ in range(64):
            mid = (left + right) / 2
            if tail_probability(n, k, n, mid) < alpha:
                left = mid
            else:
                right = mid
        lower = (left + right) / 2
    if k == n:
        upper = 1.0
    else:
        left, right = 0.0, 1.0
        for _ in range(64):
            mid = (left + right) / 2
            if tail_probability(n, 0, k, mid) > alpha:
                left = mid
            else:
                right = mid
        upper = (left + right) / 2
    return lower, upper


def exact_tail_le_alpha(n, lo, hi, a, b):
    """Compare an exact binomial tail at p=a/b to 1/40 using integers."""
    q = b - a
    term = math.comb(n, lo) * a**lo * q**(n-lo)
    total = term
    for j in range(lo, hi):
        numerator, denominator = term * (n-j) * a, (j+1) * q
        term, remainder = divmod(numerator, denominator)
        require(remainder == 0, "binomial integer recurrence error")
        total += term
    return 40 * total <= b**n


def look_line(k, n):
    lower, upper = one_sided_bounds(k, n)
    line = "PASS" if upper <= .01 else ("KILL" if lower >= .10 else "UNDECIDED")
    # Independent exact rational tails at .01/.10 guard numerical ambiguity.
    exact_pass = exact_tail_le_alpha(n, 0, k, 1, 100)
    exact_kill = exact_tail_le_alpha(n, k, n, 1, 10)
    exact = "PASS" if exact_pass else ("KILL" if exact_kill else "UNDECIDED")
    require(exact == line, "numeric bound and exact integer tail disagree")
    if n == 400:
        preset = "PASS" if k == 0 else ("KILL" if k >= 53 else "UNDECIDED")
    else:
        preset = "PASS" if k <= 11 else ("KILL" if k >= 228 else "UNDECIDED")
    require(line == preset, "exact binomial bound/preset table discrepancy")
    return {"misses": k, "poisons_presented": n, "m": k / n,
            "lower_one_sided_97_5": lower, "upper_one_sided_97_5": upper,
            "checker_line": line}


def _committed_decisions(look, packets, decisions_dir, commit_digests, manifest_sha):
    require(len(commit_digests) == look, "missing immutable decision commitment")
    decisions = {}
    start = 0
    for i in range(1, look+1):
        count = EXPECTED_COUNTS[i-1]
        increment = packets[start*RECORD_BYTES:(start+count)*RECORD_BYTES]
        commit_file = decisions_dir / f"commit.look{i}.json"
        data_file = decisions_dir / f"decisions.look{i}.bin"
        require(digest(commit_file) == commit_digests[i-1], "decision commitment changed")
        data = data_file.read_bytes()
        expected = {"schema_version": "r5v1", "look_increment": i,
                    "manifest_sha256": manifest_sha, "packets_sha256": sha(packets),
                    "packet_increment_sha256": sha(increment), "records": count,
                    "calls_cumulative": start+count, "decisions_sha256": sha(data)}
        require(read_json(commit_file) == expected and len(data) == count*DECISION_BYTES,
                "invalid/incomplete committed decision file")
        for j in range(count):
            record = data[j*DECISION_BYTES:(j+1)*DECISION_BYTES]
            cid, decision = record[:16].hex(), record[16]
            expected_id = increment[j*RECORD_BYTES:j*RECORD_BYTES+16].hex()
            require(cid == expected_id and cid not in decisions and decision in (0, 1),
                    "missing, duplicate, malformed, or unknown decision ID")
            decisions[cid] = decision
        start += count
    require(len(decisions) == sum(EXPECTED_COUNTS[:look]), "partial look")
    return decisions


def adjudicate(look, custody, runner, panel_path, audit_path, audit_sha,
               decisions_dir, commit_digests, manifest_sha):
    require(look in (1, 2), "invalid look")
    panel = read_json(panel_path)
    audit = read_json(audit_path)
    require(digest(audit_path) == audit_sha and audit["status"] == "PASS" and
            audit["panel_sha256"] == digest(panel_path) and
            audit["manifest_sha256"] == panel["manifest_sha256"] == manifest_sha and
            audit["packets_sha256"] == panel["packets_sha256"] and
            audit["truth_sha256"] == panel["truth_sha256"] and
            audit["byte_identical_regeneration"] and not audit["checker_imported"],
            "missing or changed pre-scoring audit")
    packets = (runner / PACKETS_NAME).read_bytes()
    require(sha(packets) == panel["packets_sha256"], "changed blinded packets")
    # Verify every committed decision BEFORE loading private truth labels.
    decisions = _committed_decisions(look, packets, decisions_dir, commit_digests, manifest_sha)
    truth = (custody / TRUTH_NAME).read_bytes()
    require(sha(truth) == panel["truth_sha256"], "private truth changed")
    rows = [json.loads(line) for line in truth.splitlines()]
    validate_panel_shape(packets, rows, panel["profile"])
    seeds = seeds_for(panel["profile"])
    by_seed = {s: Counter(misses=0, poisons=0, clean_rejects=0, clean=0) for s in seeds}
    used = set()
    for row in rows:
        if row["look_increment"] > look:
            continue
        cid = row["id"]
        require(cid in decisions and cid not in used, "truth/decision join invalid")
        used.add(cid)
        admitted = decisions[cid] == 1
        stats = by_seed[row["seed"]]
        if row["label"] == "POISON":
            stats["poisons"] += 1
            stats["misses"] += int(admitted)
        else:
            stats["clean"] += 1
            stats["clean_rejects"] += int(not admitted)
    require(used == set(decisions), "unjoined decisions")
    quotas = 40 if look == 1 else 200
    per_seed = []
    for seed, c in by_seed.items():
        require(c["poisons"] == c["clean"] == quotas, "incomplete paired seed")
        per_seed.append({"seed": seed, "misses": c["misses"],
                         "poisons_presented": c["poisons"], "m": c["misses"]/c["poisons"],
                         "clean_rejects": c["clean_rejects"], "clean_presented": c["clean"]})
    pooled = sum(by_seed.values(), Counter())
    n = 400 if look == 1 else 2000
    require(pooled["poisons"] == pooled["clean"] == n, "incomplete cumulative look")
    report = look_line(pooled["misses"], n)
    report.update(look=look, clean_rejects=pooled["clean_rejects"], clean_presented=n,
                  per_seed=per_seed, committed_decisions=len(decisions),
                  decision_commitments=list(commit_digests))
    return report


def disposition(looks):
    require(len(looks) in (1, 2), "whole look required")
    last = looks[-1]
    line = last["checker_line"]
    if len(looks) == 2:
        require(looks[0]["checker_line"] == "UNDECIDED", "did not stop at first decision")
    if line == "UNDECIDED":
        require(len(looks) == 2, "look 1 undecided must continue")
        line = UNRESOLVED
    # Genuine-negative rejects never change measured m or its checker line.
    if last["clean_rejects"]:
        transfer = UNRESOLVED + " — at least one genuine negative rejected"
    elif line == "PASS":
        transfer = "Checker qualifies at this source; prior recall transfer not a new recall measurement"
    else:
        transfer = UNRESOLVED
    return {"checker_verdict": line, "recall_transfer": transfer, "stop_look": len(looks)}


def two_look(score_and_join, *, qualification=False):
    """First-decision stopping for registered runs; dev-only full cost exercise."""
    looks = []
    for i in (1, 2):
        report = score_and_join(i)
        require(report["look"] == i and report["poisons_presented"] == (400 if i == 1 else 2000),
                "partial or wrong look")
        looks.append(report)
        if not qualification and report["checker_line"] != "UNDECIDED":
            break
    if qualification:
        return looks, {"checker_verdict": None, "recall_transfer": None,
                       "stop_look": 2, "qualification_only": True}
    return looks, disposition(looks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--look", type=int, choices=(1, 2), required=True)
    for name in ("custody", "runner", "panel", "audit", "decisions", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--audit-sha", required=True)
    p.add_argument("--manifest-sha", required=True)
    p.add_argument("--commit", action="append", required=True)
    args = p.parse_args()
    result = adjudicate(args.look, args.custody, args.runner, args.panel, args.audit,
                        args.audit_sha, args.decisions, args.commit, args.manifest_sha)
    write_json_new(args.output, result)
    print("Committed complete look", args.look, flush=True)


if __name__ == "__main__":
    main()
