# PROOF_LEDGER.md — Frozen Spec v0.1

**Job 15 (replacement) · M1 Part 1**  
Branch: `claude/proof-ledger-job15`  
Amendments: COUNCIL-HIVEMIND-CIVILIZATION-2026-11-29 (Amendment 1) + COUNCIL-HIVEMIND-M1-AMENDED-2026-11-29 (Amendment 2)

---

## Purpose

The ProofLedger is a versioned, append-only JSONL knowledge store for verified proofs and
solutions discovered by HiveMIND members. The 4-Angle Verifier Gate (`scripts/verify4.py`) is
the only allowed entry point. The store enables:

- Inheritance: child cells carry verified proofs from their parents.
- Quarantine cascade: a tainted entry flags all dependents.
- Clean export: generation-to-generation inheritance packs without quarantined rows.
- Reaudit: `scripts/ledger_reaudit.py` can re-run the gate over the whole training corpus.
- Weights-side tracking: TrunkRecord entries track adapter refs, merge recipes, and behavioral gates for rebuilt clade trunks.

**Key design rule:** Fail-closed. Any angle erroring = NOT_VERIFIED, never a silent pass.  
**Task family v0.1 scope:** `h_prog_calc` — ProofLedger v0.1 covers ONE family end-to-end. Full-corpus reaudit is a later GPU/Colab step.

---

## Files Delivered

| File | Purpose |
|---|---|
| `scripts/proof_ledger.py` | `ProofLedger` class + CLI + TrunkRecord |
| `scripts/verify4.py` | `Verify4Gate` class + all 4 angles + UNVERIFIABLE verdict |
| `scripts/ledger_reaudit.py` | Corpus reaudit driver (run on Colab) |
| `tests/test_verify4.py` | Blinded regression + 10 buggy proofs + valid rows |
| `tests/test_proof_ledger.py` | Round-trip, traversal, cascade, export |
| `training/hive_engram.py` | Extended: `gate_rows()`, `depends_on_graph()`, `gate=None` param |
| `team/solo.py` | Extended: `_evidence_authorized()`, upgraded `_winner` |

---

## JSONL Entry Schema

One JSON object per line in `training/data/proof_ledger.jsonl`.  
Two record types: `"record_type": "proof"` and `"record_type": "trunk"`.

### Proof Record

```json
{
  "record_type":             "proof",
  "id":                      "proof_<12-hex>",
  "task_family":             "h_prog_calc",
  "canonical_problem":       "<str>",
  "proof":                   "<str>",
  "kind":                    "<str>",
  "claim":                   "<str>",
  "contract_and_scope":      "<str>",
  "dependency_versions":     {},
  "actual_artifacts":        [],
  "checker_oracle_versions": {},
  "outcomes":                {},
  "test_refs":               ["exam:maker=...:rseed=...", ...],
  "survived_counterexamples": ["<str>", ...],
  "depends_on":              ["proof_<id>", ...],
  "provenance": {
    "origin_cell":           "<str>",
    "verifier_version":      "0.1",
    "timestamp":             "<ISO 8601 UTC>",
    "leakage_check":         "clean|quarantined|unknown"
  },
  "content_hash":            "<sha256 hex>",
  "quarantined":             false,
  "quarantine_reason":       null,
  "verdict":                 "VERIFIED|UNVERIFIABLE"
}
```

`content_hash = sha256(canonical_problem + "\x00" + proof)`

**Amendment 1:** `task_family`, `claim`, `contract_and_scope`, `dependency_versions`,
`actual_artifacts`, `checker_oracle_versions`, `outcomes` fields added.  
**UNVERIFIABLE entries** are stored with explicit `"verdict": "UNVERIFIABLE"` —
historical evidence missing; never counted as a pass.

### Trunk Record (Amendment 2)

```json
{
  "record_type":    "trunk",
  "generation":     "g81",
  "dna":            "t17",
  "adapter_refs":   ["cells/engrams/t17+hive.safetensors", ...],
  "merge_fold_recipe": {"mode": "add", "weight": 0.2, "rank": 8},
  "behavioral_gate": {
    "h_walk_pass":            true,
    "strict_easy_regression": true,
    "retention_rate":         0.97,
    "threshold_retention":    0.95,
    "passed":                 true
  },
  "timestamp": "<ISO 8601 UTC>",
  "notes":     "<str>"
}
```

**Behavioral gate rule (Amendment 2):** any freshly rebuilt clade trunk must pass
`h_walk 5/5` + strict-easy non-regression + ≥95% retention on the Ledger family's
replay suite before replacing the active trunk. Null fields mean the check hasn't run yet.

---

## Three-Way Verdict

| Verdict | Meaning |
|---|---|
| `VERIFIED` | All 4 angles passed, no errors |
| `NOT_VERIFIED` | One or more angles failed or errored |
| `UNVERIFIABLE` | Historical evidence missing; never counted as a pass |

UNVERIFIABLE entries are stored (not rejected) so the absence of evidence is explicit.
Only NOT_VERIFIED is refused by `ProofLedger.add()`.

---

## 4-Angle Verifier Contract

| Angle | Name | Method | Skip allowed? |
|---|---|---|---|
| 1 | Deterministic execution | `exam.remake(maker, rseed)` → check fn | Yes (no maker/rseed) |
| 2 | Metamorphic perturbation | test_cases execution + rename | No |
| 3 | Adversarial falsification | pluggable falsifier, 3-attempt budget | No |
| 4 | Provenance seal | quarantine leakage check + second_check | No |

**Verdict logic:**

```
a1_ok = a1.passed OR (not a1.error AND a1.details["skipped"])
a2_ok = a2.passed OR (not a2.error AND a2.details["skipped"])
VERIFIED iff a1_ok AND a2_ok AND a3.passed AND a4.passed AND no angle has error
Any error field set → NOT_VERIFIED, regardless of passed.
_unverifiable flag set → UNVERIFIABLE (overrides all angles).
```

---

## Candidate Dict Schema

```python
{
  "kind":          str,            # "code" | "math" | "live_facts" | ...
  "problem":       str,            # canonical problem text
  "proof":         str,            # solution / proof text
  "row_key":       str | None,     # sha256 from training/quarantine.key()
  "maker":         str | None,     # exam maker name for Angle 1
  "rseed":         str | None,     # exam rseed for Angle 1
  "depends_on":    list,           # lemma IDs this proof depends on
  "origin_cell":   str,
  "test_cases":    list[dict],     # [{"input": ..., "expected": ...}, ...]
  "falsifier":     callable|None,  # pluggable falsifier for Angle 3
  "second_check":  callable|None,  # for Angle 4 independent verification
  "_unverifiable": bool,           # True → UNVERIFIABLE verdict
}
```

---

## Quarantine Integration

Angle 4 calls `training.quarantine.keys()` (fail-closed: `QuarantineError` if file missing/empty).  
The `row_key` passed to `make_candidate()` must be `training.quarantine.key(row)`:

```python
sha256(json.dumps([row["type"], row["messages"], row["output"], row["rejected"]], sort_keys=True))
```

The 14 currently-quarantined hashes are in `training/data/QUARANTINE.jsonl`.

---

## Blinded Regression Design (Amendment 1.3)

The gate's test suite (`tests/test_verify4.py::TestBlindedrRegression`) runs with and without the
quarantine keys, comparing decisions to the ground-truth manifest. Two first-class metrics:

1. **Sensitivity:** real gate catches 14/14 known-quarantined hashes (required).
2. **Specificity:** real gate false rejection rate on clean rows ≤ 20% (required).

A **reject-everything gate** passes sensitivity (14/14) but fails specificity (100% false rejection).
This test suite therefore cannot be passed by a trivially-rejecting gate.

**Fresh synthetic contamination** (not in QUARANTINE.jsonl): 3 contamination candidates
caught by Angles 1-3 (not Angle 4), confirming content-based rejection works independently
of the quarantine file.

Bars:
- `TestBlindedrRegression::test_sensitivity_14_known_quarantine_with_real_gate` — 14/14 required
- `TestBlindedrRegression::test_specificity_clean_rows_false_rejection_rate` — ≤20% required
- `TestBlindedrRegression::test_synthetic_contamination_caught_by_angles_1_3` — all caught

---

## JSD Policy (Amendment 1.4 + Amendment 2.3)

All JSD values are in **BITS** (log2 base).

```python
# PROVISIONAL_PRE_CALIBRATION: graduation=0.12 bits, retirement=0.15 bits, same_role=0.05 bits
```

- **Population headline** (median of pair medians): body-level diagnostic only. NEVER wired to individual-cell decisions.
- **Per-decision comparators** (graduation, retirement screen): belong to a later calibration run, NOT to this code.
- **NO hardcoded gates**: 0.12/0.15/0.05 carry `PROVISIONAL_PRE_CALIBRATION` label; zero gating effect in this code.
- Per-pair median ≠ headline median-of-medians: different statistics, never mix in one rule.

---

## hive_engram.py Extensions (Amendment 2.1)

New functions added (backwards-compatible, nothing on the generation path by default):

### `gate_rows(rows, gate=None) → (accepted, rejected)`

Filters rows through a Verify4Gate before they enter `hive_rows.jsonl`.
- `gate=None`: all rows pass through (backwards compatible).
- UNVERIFIABLE rows are rejected (fail-closed policy).
- Blocked count is logged.

### `depends_on_graph(home=None) → dict[str, list[str]]`

Reads the logical `depends_on` graph from `hive_index.jsonl`.
Maps `proof_id -> [proof_id, ...]` of logical dependencies.
**Distinct from** the fieldwork bank's all-retrieved-helpers parent digests.

### `update(..., gate=None)`

New `gate=None` parameter (backwards-compatible). If a `Verify4Gate` is passed,
rows are filtered through `gate_rows()` before training. Blocked rows are logged.

---

## team/solo.py Extensions (Amendment 2.1)

### `_evidence_authorized(try_) → bool`

Returns True if the try carries independently-verifiable evidence:
`delivery.get("verify_result", {}).get("verdict") == "VERIFIED"`.

### `_winner` upgrade

Sort key changed from `(repair, lacks_form)` to `(not evidence_authorized, repair, lacks_form)`.
Evidence-authorized delivers (VERIFIED) are preferred over bare-agreement delivers.
Authorship tag and evidence are carried through delivery.

---

## Reaudit Design

`scripts/ledger_reaudit.py` is the corpus reaudit driver. It:

1. Accepts a local JSONL corpus file via `--corpus <path>`.
2. For each row: converts to candidate dict, calls `Verify4Gate.verify()`.
3. Classifies: **accepted** (VERIFIED), **rejected** (NOT_VERIFIED, non-quarantine), **quarantined** (Angle 4 leakage_status = "quarantined").
4. Optionally writes a clean inheritance-pack JSONL (`--pack <path>`).
5. Outputs a JSON report with counts per category and per-row verdict.
6. `--quarantine-only` mode: audits only the 14 known-quarantined hashes (no corpus file needed).
7. `--dry-run`: 3 synthetic rows (1 quarantined, 1 clean, 1 rejected).

**The corpus reaudit RUN must be executed on Colab/Kaggle** where the Drive archive
(`datasets/g80/rows.jsonl`) is mounted. See blocker `REAUDIT_CORPUS_NOT_IN_REPO`.

---

## Blocker / Assumption Ledger

| ID | Type | Description |
|---|---|---|
| `REAUDIT_CORPUS_NOT_IN_REPO` | BLOCKER | Training corpus rows.jsonl is in Drive, not committed. Reaudit run requires Colab/Kaggle. |
| `ANGLE1_EXAM_MAKER_INTERFACE` | ASSUMPTION | `exam.remake(maker, rseed)` returns a tuple whose last element is `check_fn(run, proof) → (bool, str)`. Skips gracefully if no maker/rseed. |
| `QUARANTINE_FAIL_CLOSED` | ASSUMPTION | `training.quarantine.keys()` raises `QuarantineError` on missing/empty/malformed file (fail-closed). |
| `ANGLE2_NO_SANDBOX` | ASSUMPTION | `_run_code()` runs in-process with `ast.parse()` guard only. No OS sandbox. Acceptable for internal training data, not for untrusted code. |
| `ANGLE2_LENGTH_HEURISTIC` | ASSUMPTION | Non-code rows without test_cases use a 3-token minimum length heuristic. Inconclusive (skipped=True), not a hard fail. |
| `ANGLE3_DEFAULT_FALSIFIER` | ASSUMPTION | The default falsifier is deterministic and property-based (off-by-one, negation). No LLM or external oracle. |
| `CONTENT_HASH_SEPARATOR` | ASSUMPTION | `content_hash = sha256(problem + "\x00" + proof)` — NUL byte separator prevents collisions. |
| `DRIVE_CORPUS_PATH` | ASSUMPTION | Drive archive path is `datasets/g80/rows.jsonl`. May differ across generations. |
| `BEHAVIORAL_GATE_DEFERRED` | ASSUMPTION | TrunkRecord.behavioral_gate fields (h_walk_pass, strict_easy_regression, retention_rate) are null until the trunk evaluation run; `passed` is computed from non-null fields only. |

---

## Bars (must all pass before merge)

1. `python -m pytest -q tests` passes (lean suite green).
2. `tests/test_verify4.py::TestBlindedrRegression::test_sensitivity_14_known_quarantine_with_real_gate` — 14/14 required.
3. `tests/test_verify4.py::TestBlindedrRegression::test_specificity_clean_rows_false_rejection_rate` — ≤20% false rejection.
4. `tests/test_verify4.py::TestBlindedrRegression::test_synthetic_contamination_caught_by_angles_1_3` — all caught.
5. `tests/test_verify4.py::TestSyntheticBuggyProofs` — 10/10 buggy proofs rejected.
6. `tests/test_verify4.py::TestValidProofs::test_valid_pass_rate` — ≥80% valid proofs pass.
7. `tests/test_proof_ledger.py` — round-trip add→get→export; quarantine cascade; traversal; TrunkRecord.

---

## What Was NOT Built (by ruling COUNCIL-HIVEMIND-CIVILIZATION-2026-11-29)

The original Job 15 (fusion probe package, Planes 1/2, PR #16, head `53dc2bc`) was downgraded to
an optional later clade diagnostic. No new fusion harness code has been written in this branch.
PR #16 stays as-is in draft state; it must not be extended or merged until the council ruling
is revisited.
