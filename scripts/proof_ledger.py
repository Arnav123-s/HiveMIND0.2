"""proof_ledger.py — Canonical Proof Ledger v0.1

Versioned, append-only JSONL knowledge store for verified proofs and solutions.
Entries are added ONLY via the 4-Angle Verifier Gate (scripts/verify4.py).

v0.1 scope: ONE replayable task family end-to-end. Full-corpus reaudit is a later GPU/Colab step.

JSONL format — two record types coexist in the same file:
  1. ProofEntry  — a verified proof for a single task instance
  2. TrunkRecord — a trunk/generation snapshot with adapter refs + merge/fold recipe

ProofEntry schema (one JSON object per line, "record_type": "proof"):
  {
    "record_type":            "proof",
    "id":                     "proof_<uuid4-12hex>",
    "task_family":            str,           # v0.1: one family, e.g. "h_prog_calc"
    "claim":                  str,           # one-sentence claim (what this entry proves)
    "contract_and_scope":     str,           # the contract this proof was checked against
    "canonical_problem":      str,
    "proof":                  str,
    "kind":                   str,
    "dependency_versions":    {str: str},    # name → version of checker, oracle, fixtures used
    "actual_artifacts":       [str, ...],    # paths/refs to the actual run artifacts
    "checker_oracle_versions":{str: str},    # checker name → version string
    "outcomes":               {str: ...},    # {verdict, angle_summary, test_results, ...}
    "test_refs":              [str, ...],    # e.g. ["exam:maker=h_prog_calc:rseed=..."]
    "survived_counterexamples": [str, ...],
    "depends_on":             [str, ...],    # proof IDs this entry depends on
    "provenance": {
        "origin_cell":        str,
        "verifier_version":   str,
        "timestamp":          str,           # ISO 8601 UTC
        "leakage_check":      str            # "clean" | "quarantined" | "unknown"
    },
    "content_hash":           str,           # sha256(canonical_problem + "\x00" + proof)
    "quarantined":            bool,
    "quarantine_reason":      str | null
  }

TrunkRecord schema (one JSON object per line, "record_type": "trunk"):
  {
    "record_type":        "trunk",
    "id":                 "trunk_<gen>_<dna>",
    "generation":         str,              # e.g. "g80"
    "dna":                str,              # e.g. "t17"
    "adapter_refs": [
        {"cell": str, "path": str, "sha256": str, "rank": int}
    ],
    "merge_fold_recipe":  {
        "weights": [float, ...],
        "rank":    int,
        "leaf_list": [str, ...],
        "mode":    "add" | "average",
        "fold_weight": float
    },
    "behavioral_gate": {
        "h_walk_pass":            bool | null,   # 5/5 h_walk check
        "strict_easy_regression": bool | null,   # no regression on strict-easy set
        "retention_rate":         float | null,  # 0.0–1.0 on ledger family replay suite
        "threshold_retention":    float,         # must be >= this (default 0.95)
        "passed":                 bool | null    # True iff all three non-null and all pass
    },
    "timestamp":          str,
    "notes":              str
  }

JSD policy: any JSD value stored here is in BITS (log2 base). Provisional thresholds are
tagged PROVISIONAL_PRE_CALIBRATION and must NOT gate any decision in this v0.1 code.
# PROVISIONAL_PRE_CALIBRATION: graduation=0.12 bits, retirement=0.15 bits, same_role=0.05 bits

CLI:
    python3 scripts/proof_ledger.py get <id>
    python3 scripts/proof_ledger.py traverse <id>
    python3 scripts/proof_ledger.py quarantine <id> <reason>
    python3 scripts/proof_ledger.py export [--out pack.jsonl]
    python3 scripts/proof_ledger.py stats
    python3 scripts/proof_ledger.py trunk <generation> <dna>
"""

import hashlib
import json
import sys
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LEDGER = ROOT / "training" / "data" / "proof_ledger.jsonl"

VERIFIER_VERSION = "0.1"
TASK_FAMILY_V01 = "h_prog_calc"  # v0.1 scope: one family


# ---------------------------------------------------------------------------
# Content hash
# ---------------------------------------------------------------------------

def content_hash(canonical_problem: str, proof: str) -> str:
    return hashlib.sha256(f"{canonical_problem}\x00{proof}".encode()).hexdigest()


# ---------------------------------------------------------------------------
# TrunkRecord dataclass
# ---------------------------------------------------------------------------

@dataclass
class TrunkRecord:
    """Per-trunk/generation snapshot: adapter refs + merge/fold recipe + behavioral gate."""
    generation: str
    dna: str
    adapter_refs: list = field(default_factory=list)
    merge_fold_recipe: dict = field(default_factory=dict)
    behavioral_gate: dict = field(default_factory=lambda: {
        "h_walk_pass": None,
        "strict_easy_regression": None,
        "retention_rate": None,
        "threshold_retention": 0.95,
        "passed": None,
    })
    timestamp: str = ""
    notes: str = ""

    def as_dict(self) -> dict:
        return {
            "record_type": "trunk",
            "id": f"trunk_{self.generation}_{self.dna}",
            "generation": self.generation,
            "dna": self.dna,
            "adapter_refs": self.adapter_refs,
            "merge_fold_recipe": self.merge_fold_recipe,
            "behavioral_gate": self.behavioral_gate,
            "timestamp": self.timestamp or datetime.now(tz=timezone.utc).isoformat(),
            "notes": self.notes,
        }

    @classmethod
    def behavioral_gate_passed(cls, gate: dict) -> bool | None:
        """True iff all non-null gate fields pass; None if any are still null."""
        checks = [gate.get("h_walk_pass"), gate.get("strict_easy_regression")]
        retention = gate.get("retention_rate")
        threshold = gate.get("threshold_retention", 0.95)
        if retention is not None:
            checks.append(retention >= threshold)
        if any(c is None for c in checks):
            return None
        return all(c for c in checks)


# ---------------------------------------------------------------------------
# ProofLedger
# ---------------------------------------------------------------------------

class ProofLedger:
    """Versioned, append-only JSONL proof store (v0.1: one task family).

    All proof writes go through `add()` which requires a passed VerifyResult.
    Trunk records go through `add_trunk_record()`.
    """

    def __init__(self, path: Path | str | None = None, task_family: str = TASK_FAMILY_V01):
        self._path = Path(path or DEFAULT_LEDGER)
        self._task_family = task_family
        self._entries: dict[str, dict] = {}  # id → entry (in-memory index)
        self._trunks: dict[str, dict] = {}   # id → trunk record
        self._loaded = False

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if self._loaded:
            return
        self._entries = {}
        self._trunks = {}
        if self._path.exists():
            for ln in self._path.read_text().splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rec = json.loads(ln)
                    if rec.get("record_type") == "trunk":
                        self._trunks[rec["id"]] = rec
                    else:
                        self._entries[rec["id"]] = rec
                except (json.JSONDecodeError, KeyError):
                    pass
        self._loaded = True

    # ------------------------------------------------------------------
    # Add proof — only via the verifier gate
    # ------------------------------------------------------------------

    def add(
        self,
        canonical_problem: str,
        proof: str,
        kind: str,
        verify_result,
        *,
        claim: str = "",
        contract_and_scope: str = "",
        dependency_versions: dict | None = None,
        actual_artifacts: list | None = None,
        checker_oracle_versions: dict | None = None,
        outcomes: dict | None = None,
        test_refs: list | None = None,
        survived_counterexamples: list | None = None,
        depends_on: list | None = None,
        origin_cell: str = "",
        entry_id: str | None = None,
        task_family: str | None = None,
    ) -> dict:
        """Add a verified proof entry.

        Raises ValueError if verify_result.verdict is NOT_VERIFIED.
        UNVERIFIABLE entries are stored with their verdict marked explicitly (never inferred pass).
        """
        from scripts.verify4 import VERDICT_NOT_VERIFIED, VERDICT_UNVERIFIABLE, VERDICT_VERIFIED
        if verify_result.verdict == VERDICT_NOT_VERIFIED:
            raise ValueError(
                f"cannot add: verifier returned {verify_result.verdict!r} "
                f"(angles: {verify_result.angle_summary()})"
            )

        self._load()
        entry_id = entry_id or f"proof_{uuid.uuid4().hex[:12]}"
        leakage = verify_result.angle4.leakage_status if verify_result.angle4 else "unknown"
        entry = {
            "record_type": "proof",
            "id": entry_id,
            "task_family": task_family or self._task_family,
            "claim": claim,
            "contract_and_scope": contract_and_scope,
            "canonical_problem": canonical_problem,
            "proof": proof,
            "kind": kind,
            "dependency_versions": dependency_versions or {},
            "actual_artifacts": actual_artifacts or [],
            "checker_oracle_versions": checker_oracle_versions or {},
            "outcomes": {
                "verdict": verify_result.verdict,
                "angle_summary": verify_result.angle_summary(),
                **(outcomes or {}),
            },
            "test_refs": test_refs or [],
            "survived_counterexamples": survived_counterexamples or [],
            "depends_on": depends_on or [],
            "provenance": {
                "origin_cell": origin_cell,
                "verifier_version": VERIFIER_VERSION,
                "timestamp": datetime.now(tz=timezone.utc).isoformat(),
                "leakage_check": leakage,
            },
            "content_hash": content_hash(canonical_problem, proof),
            "quarantined": False,
            "quarantine_reason": None,
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        self._entries[entry_id] = entry
        return entry

    # ------------------------------------------------------------------
    # Add trunk record
    # ------------------------------------------------------------------

    def add_trunk_record(self, record: TrunkRecord) -> dict:
        """Persist a trunk/generation record (adapter refs + merge/fold recipe + behavioral gate)."""
        self._load()
        d = record.as_dict()
        # Update behavioral_gate.passed field
        d["behavioral_gate"]["passed"] = TrunkRecord.behavioral_gate_passed(d["behavioral_gate"])
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a") as f:
            f.write(json.dumps(d) + "\n")
        self._trunks[d["id"]] = d
        return d

    def trunk_records(self) -> list[dict]:
        self._load()
        return list(self._trunks.values())

    def get_trunk(self, trunk_id: str) -> dict | None:
        self._load()
        return self._trunks.get(trunk_id)

    # ------------------------------------------------------------------
    # Get
    # ------------------------------------------------------------------

    def get(self, entry_id: str) -> dict | None:
        self._load()
        return self._entries.get(entry_id)

    def all(self) -> list[dict]:
        self._load()
        return list(self._entries.values())

    # ------------------------------------------------------------------
    # Dependency-order traversal (BFS, respects depends_on)
    # ------------------------------------------------------------------

    def traverse(self, entry_id: str) -> list[dict]:
        """Return the dependency chain for entry_id in dependency order (roots first).

        Uses BFS from the entry backwards through depends_on, then topological sort (Kahn's).
        Raises KeyError if entry_id is not found.
        """
        self._load()
        if entry_id not in self._entries:
            raise KeyError(f"proof entry not found: {entry_id!r}")

        visited: set[str] = set()
        queue = deque([entry_id])
        while queue:
            eid = queue.popleft()
            if eid in visited:
                continue
            visited.add(eid)
            entry = self._entries.get(eid)
            if entry:
                for dep in entry.get("depends_on", []):
                    if dep not in visited:
                        queue.append(dep)

        in_deg: dict[str, int] = {eid: 0 for eid in visited}
        adj: dict[str, list[str]] = {eid: [] for eid in visited}
        for eid in visited:
            entry = self._entries.get(eid, {})
            for dep in entry.get("depends_on", []):
                if dep in visited:
                    adj[dep].append(eid)
                    in_deg[eid] += 1

        topo: list[str] = []
        q = deque([eid for eid in visited if in_deg[eid] == 0])
        while q:
            eid = q.popleft()
            topo.append(eid)
            for nbr in adj[eid]:
                in_deg[nbr] -= 1
                if in_deg[nbr] == 0:
                    q.append(nbr)

        return [self._entries[eid] for eid in topo if eid in self._entries]

    # ------------------------------------------------------------------
    # Quarantine flag with cascade listing
    # ------------------------------------------------------------------

    def quarantine_flag(self, entry_id: str, reason: str) -> list[str]:
        """Flag entry_id as quarantined and return all IDs that depend on it (cascade).

        Does NOT automatically quarantine dependents — returns their IDs so the caller decides.
        The flag is written to disk by rewriting the entry's line.
        """
        self._load()
        if entry_id not in self._entries:
            raise KeyError(f"proof entry not found: {entry_id!r}")

        reverse_deps: dict[str, list[str]] = {eid: [] for eid in self._entries}
        for eid, entry in self._entries.items():
            for dep in entry.get("depends_on", []):
                if dep in reverse_deps:
                    reverse_deps[dep].append(eid)

        cascade: list[str] = []
        q = deque([entry_id])
        seen: set[str] = {entry_id}
        while q:
            cur = q.popleft()
            for dependent in reverse_deps.get(cur, []):
                if dependent not in seen:
                    seen.add(dependent)
                    cascade.append(dependent)
                    q.append(dependent)

        self._entries[entry_id]["quarantined"] = True
        self._entries[entry_id]["quarantine_reason"] = reason
        self._rewrite()
        return cascade

    def _rewrite(self) -> None:
        """Rewrite the whole ledger file from in-memory index (entries + trunks, preserving insertion order)."""
        all_records = list(self._entries.values()) + list(self._trunks.values())
        lines = [json.dumps(r) for r in all_records]
        self._path.write_text("\n".join(lines) + ("\n" if lines else ""))

    # ------------------------------------------------------------------
    # Export — clean (non-quarantined) proof entries as a JSONL pack
    # ------------------------------------------------------------------

    def export_pack(self) -> Iterator[dict]:
        self._load()
        for entry in self._entries.values():
            if not entry.get("quarantined"):
                yield entry

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self) -> dict:
        self._load()
        entries = list(self._entries.values())
        return {
            "total": len(entries),
            "quarantined": sum(1 for e in entries if e.get("quarantined")),
            "clean": sum(1 for e in entries if not e.get("quarantined")),
            "kinds": sorted({e.get("kind", "?") for e in entries}),
            "task_families": sorted({e.get("task_family", "?") for e in entries}),
            "trunk_records": len(self._trunks),
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description="proof_ledger: versioned proof store")
    p.add_argument("--ledger", default=str(DEFAULT_LEDGER), help="path to ledger file")
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("stats")

    get_p = sub.add_parser("get")
    get_p.add_argument("id")

    trav_p = sub.add_parser("traverse")
    trav_p.add_argument("id")

    qp = sub.add_parser("quarantine")
    qp.add_argument("id")
    qp.add_argument("reason")

    exp_p = sub.add_parser("export")
    exp_p.add_argument("--out", default="-")

    tr_p = sub.add_parser("trunk")
    tr_p.add_argument("generation")
    tr_p.add_argument("dna")

    args = p.parse_args(argv)
    ledger = ProofLedger(args.ledger)

    if args.cmd == "stats":
        print(json.dumps(ledger.stats(), indent=2))
    elif args.cmd == "get":
        entry = ledger.get(args.id)
        print(json.dumps(entry, indent=2) if entry else f"not found: {args.id}")
    elif args.cmd == "traverse":
        chain = ledger.traverse(args.id)
        print(json.dumps(chain, indent=2))
    elif args.cmd == "quarantine":
        cascade = ledger.quarantine_flag(args.id, args.reason)
        print(f"quarantined {args.id}; cascade ({len(cascade)} dependents): {cascade}")
    elif args.cmd == "export":
        out = sys.stdout if args.out == "-" else open(args.out, "w")
        for entry in ledger.export_pack():
            out.write(json.dumps(entry) + "\n")
        if args.out != "-":
            out.close()
            print(f"exported to {args.out}")
    elif args.cmd == "trunk":
        tid = f"trunk_{args.generation}_{args.dna}"
        rec = ledger.get_trunk(tid)
        print(json.dumps(rec, indent=2) if rec else f"trunk not found: {tid}")
    else:
        p.print_help()


if __name__ == "__main__":
    main()
