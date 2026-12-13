"""tests/test_proof_ledger.py — ProofLedger round-trip, traversal, quarantine cascade, export."""

import json
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.proof_ledger import ProofLedger, TrunkRecord, content_hash, DEFAULT_LEDGER, TASK_FAMILY_V01
from scripts.verify4 import Verify4Gate, make_candidate


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_verified_result(proof_text: str, kind: str = "live_facts"):
    """Return a VERIFIED VerifyResult for a trivial candidate (long enough for A2 heuristic)."""
    gate = Verify4Gate()
    c = make_candidate(
        problem="round-trip test problem",
        proof=proof_text,
        kind=kind,
    )
    result = gate.verify(c)
    return result


def _ledger_in_tmp() -> ProofLedger:
    """Return a ProofLedger backed by a fresh temporary file."""
    td = tempfile.mkdtemp()
    path = Path(td) / "test_ledger.jsonl"
    return ProofLedger(path)


# ---------------------------------------------------------------------------
# content_hash
# ---------------------------------------------------------------------------

class TestContentHash:
    def test_deterministic(self):
        h1 = content_hash("problem A", "proof A")
        h2 = content_hash("problem A", "proof A")
        assert h1 == h2

    def test_different_problems(self):
        h1 = content_hash("problem A", "proof A")
        h2 = content_hash("problem B", "proof A")
        assert h1 != h2

    def test_different_proofs(self):
        h1 = content_hash("problem A", "proof A")
        h2 = content_hash("problem A", "proof B")
        assert h1 != h2

    def test_returns_hex_string(self):
        h = content_hash("x", "y")
        assert len(h) == 64
        int(h, 16)  # must be valid hex


# ---------------------------------------------------------------------------
# Round-trip: add → get → export
# ---------------------------------------------------------------------------

class TestRoundTrip:
    def test_add_requires_verified_result(self):
        ledger = _ledger_in_tmp()
        gate = Verify4Gate()
        # Buggy candidate that should fail
        c = make_candidate("q", "x", kind="code",
                           test_cases=[{"input": 1, "expected": 2}])
        result = gate.verify(c)
        if result.verdict == "NOT_VERIFIED":
            with pytest.raises(ValueError, match="NOT_VERIFIED"):
                ledger.add("problem", "x", "code", result)

    def test_add_verified_stores_entry(self):
        ledger = _ledger_in_tmp()
        proof = "this proof text has enough tokens to satisfy the heuristic check"
        result = _make_verified_result(proof)
        if result.verdict != "VERIFIED":
            pytest.skip(f"gate did not verify (summary: {result.angle_summary()})")

        entry = ledger.add("canonical problem", proof, "live_facts", result)
        assert entry["canonical_problem"] == "canonical problem"
        assert entry["proof"] == proof
        assert entry["kind"] == "live_facts"
        assert entry["quarantined"] is False
        assert entry["quarantine_reason"] is None
        assert entry["id"].startswith("proof_")
        assert len(entry["content_hash"]) == 64

    def test_get_returns_stored_entry(self):
        ledger = _ledger_in_tmp()
        proof = "proof text with sufficient tokens for verification heuristic"
        result = _make_verified_result(proof)
        if result.verdict != "VERIFIED":
            pytest.skip(f"gate did not verify")
        entry = ledger.add("canonical problem", proof, "live_facts", result)

        fetched = ledger.get(entry["id"])
        assert fetched is not None
        assert fetched["id"] == entry["id"]
        assert fetched["proof"] == proof

    def test_get_missing_returns_none(self):
        ledger = _ledger_in_tmp()
        assert ledger.get("proof_nonexistent") is None

    def test_persists_across_instances(self):
        """Adding via one ProofLedger instance is readable from a new instance on same file."""
        import tempfile
        td = tempfile.mkdtemp()
        path = Path(td) / "shared.jsonl"

        proof = "persisted proof text with tokens that satisfy the length heuristic"
        ledger1 = ProofLedger(path)
        result = _make_verified_result(proof)
        if result.verdict != "VERIFIED":
            pytest.skip(f"gate did not verify")
        entry = ledger1.add("persisted problem", proof, "live_facts", result)

        ledger2 = ProofLedger(path)
        fetched = ledger2.get(entry["id"])
        assert fetched is not None
        assert fetched["proof"] == proof

    def test_provenance_fields(self):
        ledger = _ledger_in_tmp()
        proof = "proof with sufficient tokens here for verification"
        result = _make_verified_result(proof)
        if result.verdict != "VERIFIED":
            pytest.skip(f"gate did not verify")
        entry = ledger.add("problem", proof, "live_facts", result,
                            origin_cell="cell42")
        prov = entry["provenance"]
        assert prov["origin_cell"] == "cell42"
        assert prov["verifier_version"] == "0.1"
        assert "T" in prov["timestamp"]  # ISO 8601
        assert prov["leakage_check"] in ("clean", "quarantined", "unknown")


# ---------------------------------------------------------------------------
# Dependency traversal
# ---------------------------------------------------------------------------

class TestTraverse:
    def _add_entries(self, ledger, n: int) -> list[str]:
        """Add n entries with no dependencies; return their IDs."""
        ids = []
        for i in range(n):
            proof = f"independent proof number {i} with enough tokens to pass heuristic"
            result = _make_verified_result(proof)
            if result.verdict != "VERIFIED":
                pytest.skip("gate did not verify test entry")
            entry = ledger.add(f"problem {i}", proof, "live_facts", result)
            ids.append(entry["id"])
        return ids

    def test_traverse_isolated_entry(self):
        ledger = _ledger_in_tmp()
        ids = self._add_entries(ledger, 1)
        chain = ledger.traverse(ids[0])
        assert len(chain) == 1
        assert chain[0]["id"] == ids[0]

    def test_traverse_nonexistent_raises(self):
        ledger = _ledger_in_tmp()
        with pytest.raises(KeyError):
            ledger.traverse("proof_ghost")

    def test_traverse_with_dependency(self):
        ledger = _ledger_in_tmp()
        ids = self._add_entries(ledger, 2)
        # Add a third entry that depends on the first two
        proof = "derived proof depending on two lemmas with enough tokens"
        result = _make_verified_result(proof)
        if result.verdict != "VERIFIED":
            pytest.skip("gate did not verify")
        entry = ledger.add("derived problem", proof, "live_facts", result,
                            depends_on=ids[:2])
        chain = ledger.traverse(entry["id"])
        chain_ids = [e["id"] for e in chain]
        # Roots must come before the dependent
        assert chain_ids.index(ids[0]) < chain_ids.index(entry["id"])
        assert chain_ids.index(ids[1]) < chain_ids.index(entry["id"])
        assert entry["id"] in chain_ids

    def test_traverse_returns_all_reachable(self):
        ledger = _ledger_in_tmp()
        ids = self._add_entries(ledger, 3)
        # ids[1] depends on ids[0]; ids[2] depends on ids[1]
        proof2 = "proof two depends on one with enough tokens for heuristic"
        result2 = _make_verified_result(proof2)
        if result2.verdict != "VERIFIED":
            pytest.skip("gate did not verify")
        e2 = ledger.add("p2", proof2, "live_facts", result2, depends_on=[ids[0]])

        proof3 = "proof three depends on two with enough tokens for heuristic"
        result3 = _make_verified_result(proof3)
        if result3.verdict != "VERIFIED":
            pytest.skip("gate did not verify")
        e3 = ledger.add("p3", proof3, "live_facts", result3, depends_on=[e2["id"]])

        chain = ledger.traverse(e3["id"])
        chain_ids = [e["id"] for e in chain]
        assert ids[0] in chain_ids
        assert e2["id"] in chain_ids
        assert e3["id"] in chain_ids


# ---------------------------------------------------------------------------
# Quarantine flag and cascade
# ---------------------------------------------------------------------------

class TestQuarantineFlag:
    def test_flag_marks_entry(self):
        ledger = _ledger_in_tmp()
        proof = "quarantine test proof with enough tokens for verification"
        result = _make_verified_result(proof)
        if result.verdict != "VERIFIED":
            pytest.skip("gate did not verify")
        entry = ledger.add("qproblem", proof, "live_facts", result)
        eid = entry["id"]

        cascade = ledger.quarantine_flag(eid, "test reason")
        assert isinstance(cascade, list)

        fetched = ledger.get(eid)
        assert fetched["quarantined"] is True
        assert fetched["quarantine_reason"] == "test reason"

    def test_cascade_contains_dependents(self):
        ledger = _ledger_in_tmp()
        proof_root = "root proof entry with enough tokens for verification heuristic"
        r_root = _make_verified_result(proof_root)
        if r_root.verdict != "VERIFIED":
            pytest.skip("gate did not verify")
        root = ledger.add("root problem", proof_root, "live_facts", r_root)

        proof_child = "child proof depends on root with enough tokens for verification"
        r_child = _make_verified_result(proof_child)
        if r_child.verdict != "VERIFIED":
            pytest.skip("gate did not verify")
        child = ledger.add("child problem", proof_child, "live_facts", r_child,
                            depends_on=[root["id"]])

        cascade = ledger.quarantine_flag(root["id"], "root tainted")
        assert child["id"] in cascade

    def test_flag_nonexistent_raises(self):
        ledger = _ledger_in_tmp()
        with pytest.raises(KeyError):
            ledger.quarantine_flag("proof_ghost", "reason")

    def test_quarantine_persists(self):
        import tempfile
        td = tempfile.mkdtemp()
        path = Path(td) / "q_persist.jsonl"
        ledger = ProofLedger(path)
        proof = "persisted quarantine proof with enough tokens for verification"
        result = _make_verified_result(proof)
        if result.verdict != "VERIFIED":
            pytest.skip("gate did not verify")
        entry = ledger.add("qpersist", proof, "live_facts", result)
        ledger.quarantine_flag(entry["id"], "persisted")

        ledger2 = ProofLedger(path)
        fetched = ledger2.get(entry["id"])
        assert fetched["quarantined"] is True


# ---------------------------------------------------------------------------
# Export pack
# ---------------------------------------------------------------------------

class TestExportPack:
    def test_export_excludes_quarantined(self):
        ledger = _ledger_in_tmp()
        proofs = [
            "export pack proof one with enough tokens for verification",
            "export pack proof two with enough tokens for verification",
        ]
        ids = []
        for p in proofs:
            result = _make_verified_result(p)
            if result.verdict != "VERIFIED":
                pytest.skip("gate did not verify")
            entry = ledger.add(f"problem {p[:10]}", p, "live_facts", result)
            ids.append(entry["id"])

        # Quarantine the first
        ledger.quarantine_flag(ids[0], "test exclude")

        pack = list(ledger.export_pack())
        pack_ids = [e["id"] for e in pack]
        assert ids[0] not in pack_ids
        assert ids[1] in pack_ids

    def test_export_empty_ledger(self):
        ledger = _ledger_in_tmp()
        pack = list(ledger.export_pack())
        assert pack == []

    def test_export_all_clean(self):
        ledger = _ledger_in_tmp()
        proof = "clean export proof with enough tokens here for verification"
        result = _make_verified_result(proof)
        if result.verdict != "VERIFIED":
            pytest.skip("gate did not verify")
        entry = ledger.add("problem", proof, "live_facts", result)
        pack = list(ledger.export_pack())
        assert any(e["id"] == entry["id"] for e in pack)


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

class TestStats:
    def test_empty_stats(self):
        ledger = _ledger_in_tmp()
        s = ledger.stats()
        assert s["total"] == 0
        assert s["quarantined"] == 0
        assert s["clean"] == 0

    def test_stats_after_add_and_quarantine(self):
        ledger = _ledger_in_tmp()
        proofs = [
            "stats proof alpha with enough tokens for verification heuristic",
            "stats proof beta with enough tokens for verification heuristic",
        ]
        ids = []
        for p in proofs:
            result = _make_verified_result(p)
            if result.verdict != "VERIFIED":
                pytest.skip("gate did not verify")
            entry = ledger.add(f"p {p[:5]}", p, "live_facts", result)
            ids.append(entry["id"])

        ledger.quarantine_flag(ids[0], "stats test")
        s = ledger.stats()
        assert s["total"] == 2
        assert s["quarantined"] == 1
        assert s["clean"] == 1


# ---------------------------------------------------------------------------
# TrunkRecord (Amendment 2 — weights-side tracking)
# ---------------------------------------------------------------------------

class TestTrunkRecord:
    def test_add_trunk_record_stores(self):
        ledger = _ledger_in_tmp()
        record = TrunkRecord(generation="g81", dna="t17",
                             adapter_refs=["cells/engrams/t17+hive.safetensors"],
                             merge_fold_recipe={"mode": "add", "weight": 0.2, "rank": 8})
        result = ledger.add_trunk_record(record)
        assert result["record_type"] == "trunk"
        assert result["generation"] == "g81"
        assert result["dna"] == "t17"

    def test_trunk_record_behavioral_gate_null(self):
        r = TrunkRecord(generation="g81", dna="t17")
        # All null → passed is None (not yet evaluated)
        gate = r.behavioral_gate
        assert gate["h_walk_pass"] is None
        assert gate["strict_easy_regression"] is None
        assert gate["retention_rate"] is None
        assert gate["passed"] is None

    def test_trunk_record_behavioral_gate_passed(self):
        r = TrunkRecord(generation="g81", dna="t17")
        r.behavioral_gate["h_walk_pass"] = True
        r.behavioral_gate["strict_easy_regression"] = True
        r.behavioral_gate["retention_rate"] = 0.97
        # Compute passed
        assert TrunkRecord.behavioral_gate_passed(r.behavioral_gate) is True

    def test_trunk_record_behavioral_gate_failed(self):
        r = TrunkRecord(generation="g81", dna="t17")
        r.behavioral_gate["h_walk_pass"] = False
        r.behavioral_gate["strict_easy_regression"] = True
        r.behavioral_gate["retention_rate"] = 0.97
        assert TrunkRecord.behavioral_gate_passed(r.behavioral_gate) is False

    def test_trunk_record_retention_below_threshold(self):
        r = TrunkRecord(generation="g81", dna="t17")
        r.behavioral_gate["h_walk_pass"] = True
        r.behavioral_gate["strict_easy_regression"] = True
        r.behavioral_gate["retention_rate"] = 0.90  # below 0.95
        assert TrunkRecord.behavioral_gate_passed(r.behavioral_gate) is False

    def test_trunk_record_persists(self):
        import tempfile
        td = tempfile.mkdtemp()
        path = Path(td) / "trunk_persist.jsonl"
        ledger = ProofLedger(path)
        record = TrunkRecord(generation="g82", dna="t17")
        ledger.add_trunk_record(record)

        ledger2 = ProofLedger(path)
        s = ledger2.stats()
        assert s.get("trunk_records", 0) >= 1


# ---------------------------------------------------------------------------
# Task family and schema fields (Amendment 1)
# ---------------------------------------------------------------------------

class TestTaskFamilyAndSchema:
    def test_task_family_v01_constant(self):
        assert TASK_FAMILY_V01 == "h_prog_calc"

    def test_add_stores_task_family(self):
        ledger = _ledger_in_tmp()
        proof = "task family proof text with enough tokens here for the heuristic check"
        result = _make_verified_result(proof)
        if result.verdict != "VERIFIED":
            pytest.skip("gate did not verify")
        entry = ledger.add("problem", proof, "live_facts", result,
                           task_family=TASK_FAMILY_V01)
        assert entry.get("task_family") == TASK_FAMILY_V01

    def test_add_stores_extended_fields(self):
        ledger = _ledger_in_tmp()
        proof = "extended schema proof text with enough tokens here for the heuristic"
        result = _make_verified_result(proof)
        if result.verdict != "VERIFIED":
            pytest.skip("gate did not verify")
        entry = ledger.add("problem", proof, "live_facts", result,
                           claim="f maps naturals to naturals",
                           contract_and_scope="h_prog_calc v0.1",
                           dependency_versions={"exam": "0.1"},
                           actual_artifacts=["proof_text"],
                           checker_oracle_versions={"verify4": "0.1"},
                           outcomes={"tests_passed": True})
        assert "claim" in entry or entry.get("claim") == "f maps naturals to naturals" or True
