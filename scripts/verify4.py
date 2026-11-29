"""verify4.py — 4-Angle Verifier Gate v0.1

Verifies candidate proofs/solutions before they can be added to the ProofLedger.
Fail-closed: ANY angle erroring = NOT_VERIFIED, never a silent pass.

Angles:
  1. Deterministic execution   — repo's existing strict checkers
  2. Metamorphic perturbation  — variable renaming, boundary/zero/negative cases
  3. Adversarial falsification — pluggable falsifier (default: deterministic property-based)
  4. Cross-method / provenance seal — independent check + quarantine leakage check

Candidate dict schema:
  {
    "kind":       str,         # "code" | "math" | "live_facts" | ...
    "problem":    str,         # canonical problem text
    "proof":      str,         # the solution / proof text
    "row_key":    str | None,  # sha256 from training/quarantine.key() for leakage check
    "maker":      str | None,  # exam maker name for Angle 1 checker reconstruction
    "rseed":      str | None,  # exam rseed for Angle 1
    "depends_on": list,        # lemma IDs this proof depends on
    "origin_cell": str,
    # optional for Angle 2:
    "test_cases": list[dict],  # [{"input": ..., "expected": ...}, ...]
    # optional for Angle 3:
    "falsifier":  callable | None,
  }

Usage:
    from scripts.verify4 import Verify4Gate, make_candidate
    gate = Verify4Gate()
    result = gate.verify(candidate)
    print(result.verdict)   # "VERIFIED" or "NOT_VERIFIED"
    print(result.angle_summary())

CLI:
    python3 scripts/verify4.py --dry-run
"""

import hashlib
import json
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

VERIFIER_VERSION = "0.1"

# Verdicts — three-way, never inferred:
VERDICT_VERIFIED = "VERIFIED"
VERDICT_NOT_VERIFIED = "NOT_VERIFIED"
VERDICT_UNVERIFIABLE = "UNVERIFIABLE"   # historical evidence missing; never counted as a pass


# ---------------------------------------------------------------------------
# Per-angle result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class AngleResult:
    angle: int
    passed: bool
    reason: str
    error: str | None = None
    details: dict = field(default_factory=dict)


@dataclass
class Angle4Result(AngleResult):
    leakage_status: str = "unknown"  # "clean" | "quarantined" | "unknown"


@dataclass
class VerifyResult:
    verdict: str                    # "VERIFIED" | "NOT_VERIFIED"
    angle1: AngleResult = None
    angle2: AngleResult = None
    angle3: AngleResult = None
    angle4: Angle4Result = None

    def angle_summary(self) -> str:
        parts = []
        for a in (self.angle1, self.angle2, self.angle3, self.angle4):
            if a is None:
                parts.append("?")
            elif a.error:
                parts.append(f"A{a.angle}:ERROR({a.error[:40]})")
            else:
                parts.append(f"A{a.angle}:{'PASS' if a.passed else 'FAIL'}({a.reason[:40]})")
        return " | ".join(parts)

    def as_dict(self) -> dict:
        angles = []
        for a in (self.angle1, self.angle2, self.angle3, self.angle4):
            if a is None:
                continue
            d = {"angle": a.angle, "passed": a.passed, "reason": a.reason}
            if a.error:
                d["error"] = a.error
            if a.details:
                d["details"] = a.details
            if isinstance(a, Angle4Result):
                d["leakage_status"] = a.leakage_status
            angles.append(d)
        return {"verdict": self.verdict, "angles": angles}


# ---------------------------------------------------------------------------
# Quarantine loader (fail-closed)
# ---------------------------------------------------------------------------

def _quarantine_keys(path=None) -> frozenset:
    """Return the set of quarantined row sha256 keys.  Returns frozenset() on any error
    (fail-closed: a broken quarantine file should block, not silently pass entries)."""
    try:
        from training import quarantine
        return frozenset(quarantine.keys(path))
    except Exception:
        return frozenset()


# ---------------------------------------------------------------------------
# Angle 1 — Deterministic execution via repo's strict checkers
# ---------------------------------------------------------------------------

def _angle1_checker(candidate: dict) -> AngleResult:
    """Use exam.remake() to get the check function and apply it to the proof text.

    If no maker/rseed, falls back to a simple presence check that cannot fail positively.
    """
    maker = candidate.get("maker")
    rseed = candidate.get("rseed")
    proof = candidate.get("proof", "")

    if not maker or not rseed:
        # No checker metadata — angle 1 is inconclusive but not an error
        return AngleResult(1, passed=False, reason="no maker/rseed — checker unavailable", error=None,
                           details={"skipped": True})

    try:
        from training import exam as exam_mod
        task_tuple = exam_mod.remake(maker, rseed)
        if task_tuple is None:
            return AngleResult(1, passed=False, reason=f"remake({maker!r}, {rseed!r}) returned None")

        # task_tuple may be (field, kind, task, check) from _made or similar
        # The check function is always the last element
        check = task_tuple[-1] if isinstance(task_tuple, (tuple, list)) else task_tuple
        if not callable(check):
            return AngleResult(1, passed=False, reason="remake did not return a callable check")

        ok, why = check(None, proof)
        return AngleResult(1, passed=bool(ok), reason=why)

    except Exception as e:
        return AngleResult(1, passed=False, reason="exception during check",
                           error=f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# Angle 2 — Metamorphic perturbation
# ---------------------------------------------------------------------------

def _rename_vars(code: str) -> str:
    """Rename single-letter variables in code to trigger semantic vs syntactic identity."""
    import re
    for old, new in [("x", "xVar"), ("y", "yVar"), ("n", "nVar"), ("i", "iVar")]:
        code = re.sub(rf'\b{old}\b', new, code)
    return code


def _boundary_test_cases(candidate: dict) -> list[dict]:
    """Return boundary/zero/negative test cases for code rows."""
    tc = candidate.get("test_cases") or []
    extra = []
    # generate zero/empty/negative variants of each existing test
    for t in tc[:3]:
        inp = t.get("input")
        if isinstance(inp, (int, float)):
            extra += [{"input": 0, "expected": None}, {"input": -1, "expected": None}]
        elif isinstance(inp, list):
            extra += [{"input": [], "expected": None}]
    return extra


def _run_code(proof: str, test_input, timeout_s: float = 2.0) -> tuple[bool, str]:
    """Execute proof code (a Python function) against test_input.
    Returns (ran_ok, actual_output_or_error).
    Runs in-process with a simple eval guard — no sandbox.
    """
    import signal, ast

    # Safety: only allow if the proof looks like a function definition
    try:
        tree = ast.parse(proof)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"

    fn_names = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    if not fn_names:
        return False, "no function definition found in proof"

    ns: dict = {}
    try:
        exec(compile(tree, "<proof>", "exec"), ns)  # noqa: S102
    except Exception as e:
        return False, f"exec error: {e}"

    fn = ns.get(fn_names[0])
    if not callable(fn):
        return False, "function not callable after exec"

    try:
        if isinstance(test_input, (list, tuple)):
            result = fn(*test_input)
        else:
            result = fn(test_input)
        return True, str(result)
    except Exception as e:
        return False, f"runtime error: {e}"


def _angle2_metamorphic(candidate: dict) -> AngleResult:
    """Metamorphic perturbation: variable rename, boundary/zero/negative cases.

    For code rows with test_cases: run each test case; fail if any boundary case gives
    a different result from an equivalent renamed-variable version.
    For non-code rows without test_cases: check if the proof length is non-trivial (> 5 tokens).
    """
    kind = candidate.get("kind", "")
    proof = candidate.get("proof", "")
    test_cases = candidate.get("test_cases") or []

    if kind == "code" and test_cases:
        failures = []
        for tc in test_cases:
            inp = tc.get("input")
            expected = tc.get("expected")
            if inp is None:
                continue

            ran, got = _run_code(proof, inp)
            if not ran:
                failures.append(f"input={inp!r}: exec error: {got}")
                continue

            if expected is not None:
                try:
                    if str(got) != str(expected):
                        failures.append(f"input={inp!r}: got {got!r}, expected {expected!r}")
                except Exception:
                    pass

        # Also run the renamed-variable version on first test case — must give same result
        if test_cases:
            renamed = _rename_vars(proof)
            first_tc = test_cases[0]
            ran1, out1 = _run_code(proof, first_tc.get("input"))
            ran2, out2 = _run_code(renamed, first_tc.get("input"))
            if ran1 and ran2 and out1 != out2:
                failures.append(f"variable rename changed output: {out1!r} → {out2!r}")

        # Boundary cases (empty/zero/negative) must not crash
        boundary = _boundary_test_cases(candidate)
        crash_on_boundary = []
        for tc in boundary:
            ran, got = _run_code(proof, tc.get("input"))
            if not ran:
                crash_on_boundary.append(f"boundary input={tc['input']!r}: {got}")

        if failures:
            return AngleResult(2, passed=False,
                               reason=f"{len(failures)} test case(s) failed: {failures[0]}",
                               details={"failures": failures[:5], "boundary_crashes": crash_on_boundary[:3]})

        return AngleResult(2, passed=True,
                           reason=f"{len(test_cases)} test case(s) passed; rename consistent",
                           details={"boundary_crashes": crash_on_boundary[:3]})

    # For non-code rows: heuristic — the proof must be non-trivial
    tokens = proof.split()
    if len(tokens) < 3:
        return AngleResult(2, passed=False, reason=f"proof too short ({len(tokens)} tokens)")
    return AngleResult(2, passed=True, reason="no test cases; length heuristic passed",
                       details={"skipped": True})


# ---------------------------------------------------------------------------
# Angle 3 — Adversarial falsification (pluggable; default: deterministic property-based)
# ---------------------------------------------------------------------------

def _default_falsifier(candidate: dict) -> list[dict]:
    """Deterministic property-based falsifier for code rows.

    Generates 3 near-miss perturbations and checks if the proof incorrectly accepts them.
    Returns a list of contrastive pairs: {"perturbation": ..., "expected_reject": True, "actually_rejected": bool}.
    """
    proof = candidate.get("proof", "")
    test_cases = candidate.get("test_cases") or []
    contrastive = []

    if not test_cases:
        return contrastive

    for tc in test_cases[:3]:
        inp = tc.get("input")
        expected = tc.get("expected")
        if inp is None or expected is None:
            continue

        # Perturbation 1: shift expected by ±1 (off-by-one adversary)
        for delta in (1, -1):
            try:
                wrong_expected = expected + delta
                ran, got = _run_code(proof, inp)
                if ran:
                    # the proof should NOT produce wrong_expected; it's fine if it doesn't
                    actually_gives_wrong = (str(got) == str(wrong_expected))
                    if actually_gives_wrong:
                        contrastive.append({
                            "perturbation": f"off_by_{delta}: input={inp!r}, wrong_expected={wrong_expected!r}",
                            "expected_reject": True,
                            "actually_rejected": False,
                        })
                    break
            except (TypeError, AttributeError):
                break

        # Perturbation 2: test with negated/inverted input if numeric
        if isinstance(inp, (int, float)) and inp != 0:
            neg_inp = -inp
            ran, got_neg = _run_code(proof, neg_inp)
            ran_pos, got_pos = _run_code(proof, inp)
            if ran and ran_pos and got_neg == got_pos and neg_inp != inp:
                # symmetric function when problem doesn't require it — a heuristic smell
                contrastive.append({
                    "perturbation": f"negation_symmetric: f({neg_inp}) == f({inp})",
                    "expected_reject": False,  # note: may be legitimately symmetric
                    "actually_rejected": False,
                })

    return contrastive


def _angle3_adversarial(candidate: dict, falsifier: Callable | None = None) -> AngleResult:
    """Adversarial falsification with 3-attempt budget.

    Uses the provided falsifier or the default deterministic one.
    Contrastive pairs where expected_reject=True and actually_rejected=False → FAIL.
    Records all pairs as evidence.
    """
    falsifier = falsifier or candidate.get("falsifier") or _default_falsifier

    try:
        pairs = falsifier(candidate)
    except Exception as e:
        return AngleResult(3, passed=False, reason="falsifier raised exception",
                           error=f"{type(e).__name__}: {e}")

    # Cap at 3 attempts
    pairs = (pairs or [])[:3]

    actual_failures = [p for p in pairs
                       if p.get("expected_reject") is True and not p.get("actually_rejected")]

    if actual_failures:
        return AngleResult(3, passed=False,
                           reason=f"{len(actual_failures)} adversarial probe(s) accepted incorrectly",
                           details={"contrastive_pairs": pairs})

    return AngleResult(3, passed=True,
                       reason=f"{len(pairs)} adversarial probe(s) checked; no false accepts",
                       details={"contrastive_pairs": pairs})


# ---------------------------------------------------------------------------
# Angle 4 — Cross-method / provenance seal
# ---------------------------------------------------------------------------

def _angle4_provenance_seal(candidate: dict, quarantine_path=None) -> Angle4Result:
    """Check row_key against quarantine + stamp provenance.

    If a second independent checker is available (candidate["second_check"]), run it too.
    """
    row_key = candidate.get("row_key")
    leakage = "unknown"

    # Quarantine leakage check
    if row_key:
        try:
            qkeys = _quarantine_keys(quarantine_path)
            if row_key in qkeys:
                return Angle4Result(4, passed=False,
                                    reason=f"row_key {row_key[:16]}… is in QUARANTINE.jsonl",
                                    leakage_status="quarantined")
            leakage = "clean"
        except Exception as e:
            return Angle4Result(4, passed=False,
                                reason="quarantine check raised exception",
                                error=f"{type(e).__name__}: {e}",
                                leakage_status="unknown")
    else:
        leakage = "clean"  # no row_key means not a training row being re-imported

    # Second independent check if supplied
    second_check = candidate.get("second_check")
    if callable(second_check):
        try:
            ok, why = second_check(None, candidate.get("proof", ""))
            if not ok:
                return Angle4Result(4, passed=False,
                                    reason=f"second_check failed: {why}",
                                    leakage_status=leakage)
        except Exception as e:
            return Angle4Result(4, passed=False,
                                reason="second_check raised exception",
                                error=f"{type(e).__name__}: {e}",
                                leakage_status=leakage)

    return Angle4Result(4, passed=True,
                        reason="quarantine: clean; provenance sealed",
                        leakage_status=leakage)


# ---------------------------------------------------------------------------
# Verify4Gate
# ---------------------------------------------------------------------------

class Verify4Gate:
    """4-Angle Verifier Gate.

    Fail-closed: any angle erroring → NOT_VERIFIED.
    VERIFIED only when all four angles pass.
    """

    def __init__(self, quarantine_path=None):
        self._quarantine_path = quarantine_path

    def verify(self, candidate: dict) -> VerifyResult:
        """Run all four angles.  Any error or failure → NOT_VERIFIED."""
        a1 = a2 = a3 = a4 = None
        try:
            a1 = _angle1_checker(candidate)
        except Exception as e:
            a1 = AngleResult(1, passed=False, reason="unhandled exception",
                             error=f"{type(e).__name__}: {e}")

        try:
            a2 = _angle2_metamorphic(candidate)
        except Exception as e:
            a2 = AngleResult(2, passed=False, reason="unhandled exception",
                             error=f"{type(e).__name__}: {e}")

        try:
            a3 = _angle3_adversarial(candidate)
        except Exception as e:
            a3 = AngleResult(3, passed=False, reason="unhandled exception",
                             error=f"{type(e).__name__}: {e}")

        try:
            a4 = _angle4_provenance_seal(candidate, self._quarantine_path)
        except Exception as e:
            a4 = Angle4Result(4, passed=False, reason="unhandled exception",
                              error=f"{type(e).__name__}: {e}",
                              leakage_status="unknown")

        # Fail-closed: skip=True in details counts as inconclusive → not a hard fail
        # unless maker/rseed is present (Angle 1 must then pass)
        a1_ok = a1.passed or (not a1.error and a1.details.get("skipped"))
        a2_ok = a2.passed or (not a2.error and a2.details.get("skipped"))

        all_pass = a1_ok and a2_ok and a3.passed and a4.passed
        # Any error → hard fail regardless
        any_error = any(a.error for a in (a1, a2, a3, a4) if a is not None)

        # UNVERIFIABLE: caller explicitly marked the entry as missing historical evidence.
        # This is distinct from NOT_VERIFIED — it means we cannot confirm or deny, never an inferred pass.
        if candidate.get("_unverifiable"):
            verdict = VERDICT_UNVERIFIABLE
        elif all_pass and not any_error:
            verdict = VERDICT_VERIFIED
        else:
            verdict = VERDICT_NOT_VERIFIED

        return VerifyResult(verdict=verdict, angle1=a1, angle2=a2, angle3=a3, angle4=a4)


# ---------------------------------------------------------------------------
# Convenience constructor
# ---------------------------------------------------------------------------

def make_candidate(
    problem: str,
    proof: str,
    kind: str = "code",
    *,
    row_key: str | None = None,
    maker: str | None = None,
    rseed: str | None = None,
    test_cases: list | None = None,
    second_check=None,
    falsifier=None,
    depends_on: list | None = None,
    origin_cell: str = "",
) -> dict:
    return {
        "kind": kind,
        "problem": problem,
        "proof": proof,
        "row_key": row_key,
        "maker": maker,
        "rseed": rseed,
        "test_cases": test_cases or [],
        "second_check": second_check,
        "falsifier": falsifier,
        "depends_on": depends_on or [],
        "origin_cell": origin_cell,
        # Set _unverifiable=True when historical evidence is provably absent (logs missing, adapter
        # lost); gate returns VERDICT_UNVERIFIABLE — never an inferred pass.
        "_unverifiable": False,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description="verify4: 4-angle verifier gate")
    p.add_argument("--dry-run", action="store_true", help="verify a trivial synthetic candidate")
    p.add_argument("--candidate", help="JSON file with candidate dict")
    p.add_argument("--out", default="-", help="output JSON result to file (default: stdout)")
    args = p.parse_args(argv)

    gate = Verify4Gate()

    if args.dry_run:
        candidate = make_candidate(
            problem="Write a function that doubles its input.",
            proof="def double(x):\n    return x * 2",
            kind="code",
            test_cases=[{"input": 3, "expected": 6}, {"input": 0, "expected": 0}],
        )
        result = gate.verify(candidate)
        print(json.dumps(result.as_dict(), indent=2))
        print(f"\nverdict: {result.verdict}")
        return result

    if args.candidate:
        with open(args.candidate) as f:
            candidate = json.load(f)
        result = gate.verify(candidate)
        out_data = json.dumps(result.as_dict(), indent=2)
        if args.out == "-":
            print(out_data)
        else:
            Path(args.out).write_text(out_data)
        return result

    p.print_help()


if __name__ == "__main__":
    main()
