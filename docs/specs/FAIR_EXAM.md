# FAIR_EXAM — Shared Evaluation Harness Spec

**Job 16 — built 2026-11-29**
**Files:** `scripts/fair_exam.py`, `tests/test_fair_exam.py`

---

## Purpose

A single, contract-enforcing evaluation harness used by all arms (trunk, trunk@k, collective).  
Prevents silent failure modes from contaminating results: wall-clock kills scored as wrong answers,  
infinite loops counted as correct, infrastructure errors hidden in pass rates.

---

## Contract Clauses

### 1. Token budget — not wall-clock

`max_new_tokens` (default **1024**) is the generation limit.  The server enforces this via `max_tokens`  
in the `/v1/chat/completions` body.  **A wall-clock timeout NEVER causes a scoring decision.**  
Only an INFRA_ERROR (watchdog hit, server crash) interrupts generation, and those rows are retried.

### 2. Loop-halt detection

```
any 32-token n-gram appearing ≥ 3 consecutive times → LOOP_HALT
```

Implemented in `fair_exam.detect_loop()`.  Tokens are approximated by whitespace-split words  
(the ternary HTTP API does not expose token IDs in the response).  A loop in the generated text  
is classified **before** checking the token cap, so infinite-loop outputs are never silently truncated.

### 3. Outcome classes (exhaustive)

| Class | Meaning | Scored? |
|---|---|---|
| `PASS` | check_fn returned True | Yes (1) |
| `WRONG_CLEAN` | generation complete, check_fn False | Yes (0) |
| `LOOP_HALT` | 32-gram repeated 3× consecutively | Yes (0) |
| `TOKEN_CAP_TRUNC` | `tokens_generated >= max_new_tokens` | Yes (0) |
| `INFRA_ERROR` | crash / watchdog / HTTP error | **No** — retried |

`INFRA_ERROR` rows are **never** counted in the pass-rate denominator.  
Rows where `INFRA_ERROR` persists after retries are emitted with `score=0` but excluded from summary.

### 4. INFRA_ERROR retry semantics

`eval_row()` retries up to `max_retries=2` on any `OSError`, `HTTPException`, `TimeoutError`,  
`URLError`, or `HTTPError` (4xx/5xx from server).  Back-off: 1s, 2s.  
After all retries exhausted, the row is emitted as `INFRA_ERROR`.

### 5. Safety watchdog

```
watchdog_seconds = max(watchdog_factor × (max_new_tokens / expected_tok_per_s), MIN_WATCHDOG_S)
```

Defaults: `watchdog_factor=3.0`, `expected_tok_per_s=10.0`, `MIN_WATCHDOG_S=30`.  
Watchdog hit → `OSError` from urllib → retried → ultimately `INFRA_ERROR` if persistent.  
Never causes a `WRONG_CLEAN` or `TOKEN_CAP_TRUNC`.

### 6. Row schema

Every row emits exactly:

```json
{
  "task_id": "t0",
  "arm": "S_trunk",
  "outcome_class": "PASS",
  "tokens_generated": 42,
  "tok_per_s": 11.3,
  "score": 1
}
```

`tokens_generated` from `usage.completion_tokens` in the ik_llama.cpp response  
(falls back to whitespace-split word count).  `tok_per_s` from `timings.predicted_per_second`.

### 7. S_trunk and S_trunk@k (PACE)

Both arms are always included in a full evaluation run.

**S_trunk** (`arm_trunk`): one forward pass per task through trunk (no cell adapter).

**S_trunk@k** (`arm_trunk_k`): trunk sampled **k** times per task, oracle best  
(PASS if any sample passes; total tokens = sum across all samples).  
k = number of forward passes the collective arm makes per task.

This is the **PACE compute-matched baseline**: if the collective arm is better than S_trunk@k,  
it has gained something a compute-matched trunk would not have achieved alone.

---

## API

```python
from scripts.fair_exam import (
    # outcome constants
    PASS, WRONG_CLEAN, LOOP_HALT, TOKEN_CAP_TRUNC, INFRA_ERROR, OUTCOME_CLASSES,
    # detection
    detect_loop,                     # (text) → bool
    classify_outcome,                # (text, capped, check_fn, task_answer) → (outcome, score)
    # single-row evaluation
    eval_row,                        # (url, task_id, arm, messages, check_fn, ...) → row dict
    # arm runners
    arm_trunk,                       # (url, tasks, max_new_tokens) → [row]
    arm_trunk_k,                     # (url, tasks, k, max_new_tokens) → [row]
    arm_collective,                  # (url, tasks, decode_fn, arm_name, ...) → [row]
    # aggregation
    summarise,                       # (rows) → {arm: stats}
    emergence,                       # (rows, collective_arm, union_arm) → float | None
)
```

`arm_collective` is a wrapper: the caller (e.g. `fusion_probe.py`) supplies `decode_fn(url, messages, max_new_tokens) → dict`  
with `{text, tokens_generated, tok_per_s, capped}`.  The harness enforces contract (loop, cap, retries).

---

## Relationship to other scripts

| Script | Relationship |
|---|---|
| `scripts/fusion_probe.py` | May call `arm_collective()`, `summarise()`, `emergence()` to enforce fair contract on its arms. Currently standalone (noted in Job 15 ledger). Clean refactor: replace `fusion_probe.score_exam_set()` scoring logic with `eval_row()`. **Invasive changes deferred — ledger item.** |
| `scripts/r4_measure.py` | **Does not exist in repo** (see Blocker/Assumption Ledger). |
| `scripts/triage_timeouts.py` | Companion script; shares n-gram logic with `detect_loop()` but operates at coarser granularity on saved transcript files. |

---

## Blocker / Assumption Ledger

| ID | Kind | Detail |
|---|---|---|
| `R4_MEASURE_MISSING` | BLOCKER | `scripts/r4_measure.py` does not exist in the repo. The job spec asked to refactor it; since the file is absent there is nothing to refactor. `fair_exam.py` is designed to be the shared path that any future `r4_measure.py` would call. |
| `FUSION_PROBE_REFACTOR_DEFERRED` | BLOCKER | Refactoring `fusion_probe.score_exam_set()` to call `eval_row()` would change ≈ 150 lines of tested code (outcome classification, retry logic, loop detection). To stay single-variable, the Job 15 script is left as-is; the merge is a separate PR. |
| `TOKEN_APPROX` | ASSUMPTION | 32-token loop-halt uses whitespace-split words as a token proxy. The ternary server does not expose per-token IDs in `/v1/chat/completions`. The approximation may miss loops in languages without whitespace delimiters (e.g. Chinese). Current task distribution is English-dominant. |
| `EXPECTED_TOK_S` | ASSUMPTION | Default `expected_tok_per_s=10.0` is a conservative floor from stage_probe measurements. Callers should pass a calibrated value from recent runs. |
| `R4_TRANSCRIPTS_NOT_IN_REPO` | BLOCKER (triage_timeouts.py) | R4 attempt-3 transcripts lived in the Colab session that ran them; they were not committed. `triage_timeouts.py` works on any `--dir` given, and emits a named-blocker row for each missing transcript ID. Classification counts are therefore 0 / 0 / N (all UNREADABLE) on the repo alone. |
