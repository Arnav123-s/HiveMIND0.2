"""ledger_reaudit.py — Run the 4-Angle Verifier Gate over the existing training corpus.

DESIGN ONLY — the corpus re-audit RUN happens later on GPU/Colab or when training rows
are available locally. This script is fully functional but the Drive-hosted rows.jsonl
are not in the repo; it emits a named blocker for missing corpus data.

Usage:
    # Audit the quarantine file only (available locally):
    python3 scripts/ledger_reaudit.py --quarantine-only

    # Audit a local JSONL corpus file:
    python3 scripts/ledger_reaudit.py --corpus training/data/rows.jsonl --out report.json

    # Audit and produce a clean inheritance pack:
    python3 scripts/ledger_reaudit.py --corpus training/data/rows.jsonl --pack clean_pack.jsonl

    # Dry run with synthetic rows:
    python3 scripts/ledger_reaudit.py --dry-run

Output (JSON report):
    {
        "total": N,
        "accepted": N,
        "rejected": N,
        "quarantined": N,
        "named_blockers": [...],
        "rows": [
            {"id": ..., "verdict": ..., "angles": [...], "row_hash": ...}
        ]
    }
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.verify4 import Verify4Gate, make_candidate

REAUDIT_VERSION = "0.1"

# ---------------------------------------------------------------------------
# Named blockers
# ---------------------------------------------------------------------------

BLOCKER_DRIVE_CORPUS = {
    "id": "REAUDIT_CORPUS_NOT_IN_REPO",
    "detail": (
        "The training corpus rows.jsonl lives in the Drive archive (datasets/g80/rows.jsonl) "
        "and is not committed to the repo. The reaudit RUN must be executed on Colab/Kaggle "
        "where the Drive mount is available. Pass --corpus <path> to any local JSONL file "
        "of training rows to run the audit offline."
    ),
}


# ---------------------------------------------------------------------------
# Row → candidate conversion
# ---------------------------------------------------------------------------

def _row_to_candidate(row: dict) -> dict:
    """Convert a training row dict to a verify4 candidate."""
    from training import quarantine as q_mod
    row_key = q_mod.key(row)

    # Extract problem and proof from messages/output
    messages = row.get("messages") or []
    output = row.get("output") or ""

    problem_parts = []
    for m in messages:
        if isinstance(m, dict) and m.get("role") in ("user", "system"):
            problem_parts.append(m.get("content") or "")
    problem = " ".join(problem_parts) if problem_parts else str(messages)

    proof = output

    # Infer kind from row metadata
    kind = row.get("kind") or "unknown"

    return make_candidate(
        problem=problem,
        proof=proof,
        kind=kind,
        row_key=row_key,
        origin_cell=row.get("origin_cell") or "",
    )


# ---------------------------------------------------------------------------
# Audit one row
# ---------------------------------------------------------------------------

def audit_row(row: dict, gate: Verify4Gate) -> dict:
    """Audit a single training row.  Returns a result dict."""
    from training import quarantine as q_mod
    row_hash = q_mod.key(row)

    candidate = _row_to_candidate(row)
    result = gate.verify(candidate)

    # Classify: quarantined (Angle 4 leakage), rejected (other failure), accepted
    is_quarantined = (
        result.angle4 is not None
        and not result.angle4.passed
        and result.angle4.leakage_status == "quarantined"
    )

    if is_quarantined:
        status = "quarantined"
    elif result.verdict == "VERIFIED":
        status = "accepted"
    else:
        status = "rejected"

    return {
        "row_hash": row_hash,
        "status": status,
        "verdict": result.verdict,
        "angles": result.as_dict()["angles"],
    }


# ---------------------------------------------------------------------------
# Main audit driver
# ---------------------------------------------------------------------------

def run_reaudit(
    corpus_path: Path | None,
    pack_path: Path | None = None,
    quarantine_only: bool = False,
) -> dict:
    """Run the verifier gate over all rows in corpus_path.

    If corpus_path is None or missing, returns a report with named blockers only.
    """
    gate = Verify4Gate()
    blockers = []
    rows_report = []
    accepted_rows = []

    if quarantine_only:
        # Special mode: just audit the 14 known-quarantined rows by their hashes
        from training import quarantine as q_mod
        qkeys = list(q_mod.keys())
        for qhash in qkeys:
            candidate = make_candidate(
                problem="(quarantine audit)",
                proof="(quarantine audit)",
                kind="unknown",
                row_key=qhash,
            )
            result = gate.verify(candidate)
            is_quarantined = (
                result.angle4 is not None
                and not result.angle4.passed
                and result.angle4.leakage_status == "quarantined"
            )
            rows_report.append({
                "row_hash": qhash,
                "status": "quarantined" if is_quarantined else "MISSED",
                "verdict": result.verdict,
                "angles": result.as_dict()["angles"],
            })
        missed = [r for r in rows_report if r["status"] == "MISSED"]
        return {
            "mode": "quarantine_only",
            "total": len(rows_report),
            "accepted": 0,
            "rejected": 0,
            "quarantined": len([r for r in rows_report if r["status"] == "quarantined"]),
            "missed_quarantine": len(missed),
            "named_blockers": [],
            "rows": rows_report,
        }

    if corpus_path is None or not corpus_path.exists():
        blockers.append(BLOCKER_DRIVE_CORPUS)
        return {
            "mode": "no_corpus",
            "total": 0,
            "accepted": 0,
            "rejected": 0,
            "quarantined": 0,
            "named_blockers": blockers,
            "rows": [],
        }

    # Load and audit corpus
    raw_lines = [l.strip() for l in corpus_path.read_text().splitlines() if l.strip()]
    for ln in raw_lines:
        try:
            row = json.loads(ln)
        except json.JSONDecodeError:
            rows_report.append({"row_hash": "?", "status": "rejected",
                                 "verdict": "NOT_VERIFIED", "angles": [],
                                 "error": "JSON parse error"})
            continue

        result_row = audit_row(row, gate)
        rows_report.append(result_row)
        if result_row["status"] == "accepted":
            accepted_rows.append(row)

    # Write clean pack if requested
    if pack_path and accepted_rows:
        pack_path.parent.mkdir(parents=True, exist_ok=True)
        with pack_path.open("w") as f:
            for row in accepted_rows:
                f.write(json.dumps(row) + "\n")

    return {
        "mode": "full_audit",
        "corpus": str(corpus_path),
        "total": len(rows_report),
        "accepted": len([r for r in rows_report if r["status"] == "accepted"]),
        "rejected": len([r for r in rows_report if r["status"] == "rejected"]),
        "quarantined": len([r for r in rows_report if r["status"] == "quarantined"]),
        "named_blockers": blockers,
        "rows": rows_report,
        "pack_written": str(pack_path) if pack_path and accepted_rows else None,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description="ledger_reaudit: audit training corpus through 4-angle gate")
    p.add_argument("--corpus", type=Path, help="JSONL corpus file (Drive rows; not in repo)")
    p.add_argument("--pack", type=Path, help="output clean inheritance-pack JSONL")
    p.add_argument("--out", type=Path, help="write JSON report to this file")
    p.add_argument("--quarantine-only", action="store_true",
                   help="audit only the 14 known-quarantined row hashes")
    p.add_argument("--dry-run", action="store_true",
                   help="synthetic 3-row audit: 1 quarantined, 1 clean, 1 buggy")
    args = p.parse_args(argv)

    if args.dry_run:
        from training import quarantine as q_mod
        # Pick one real quarantine hash
        real_qhash = next(iter(q_mod.keys()))
        # Synthetic rows
        fake_rows = [
            # 1: will be caught by Angle 4 (quarantined)
            {"kind": "live_facts", "messages": [{"role": "user", "content": "Q?"}],
             "output": "data dump " * 50, "rejected": None,
             "_synthetic_row_key_override": real_qhash},
            # 2: clean correct code
            {"kind": "code", "messages": [{"role": "user", "content": "double x"}],
             "output": "def double(x): return x * 2", "rejected": None},
            # 3: buggy code — no checker metadata so Angle 1 skips; Angle 2 flags short proof
            {"kind": "code", "messages": [{"role": "user", "content": "sum"}],
             "output": "x", "rejected": None},
        ]
        gate = Verify4Gate()
        rows_report = []
        for row in fake_rows:
            override_key = row.pop("_synthetic_row_key_override", None)
            candidate = _row_to_candidate(row)
            if override_key:
                candidate["row_key"] = override_key
            result = gate.verify(candidate)
            is_q = (result.angle4 is not None and not result.angle4.passed
                    and result.angle4.leakage_status == "quarantined")
            status = "quarantined" if is_q else ("accepted" if result.verdict == "VERIFIED" else "rejected")
            rows_report.append({"status": status, "verdict": result.verdict,
                                 "summary": result.angle_summary()})

        report = {"mode": "dry_run", "rows": rows_report}
        print(json.dumps(report, indent=2))
        return report

    report = run_reaudit(
        corpus_path=args.corpus,
        pack_path=args.pack,
        quarantine_only=args.quarantine_only,
    )

    output = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(output)
        print(f"report written to {args.out}")
    else:
        print(output)

    return report


if __name__ == "__main__":
    main()
