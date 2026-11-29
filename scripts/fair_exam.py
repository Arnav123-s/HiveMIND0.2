"""fair_exam.py — shared evaluation harness with a fair, deterministic contract.

Contract (all clauses enforced):
  - Token budget:    max_new_tokens (default 1024) limits generation; NEVER wall-clock cap on scoring.
  - Loop halt:       any 32-token n-gram repeating 3+ times consecutively → LOOP_HALT outcome.
  - Outcome classes: PASS | WRONG_CLEAN | LOOP_HALT | TOKEN_CAP_TRUNC | INFRA_ERROR
  - INFRA_ERROR:     crashes / watchdog kills / server restarts — retried, never scored wrong.
  - Watchdog:        configurable; default ≥ 3× expected wall time for the token budget; hit → INFRA_ERROR.
  - Row schema:      task_id, arm, outcome_class, tokens_generated, tok_per_s, score (0 or 1).
  - Baselines:       S_trunk always included; S_trunk@k compute-matched to collective arm's k calls.
  - S_trunk@k:       trunk sampled k times (oracle best), matching collective arm's total forward passes.

Usage:
    python3 scripts/fair_exam.py --arm trunk --seed 0 --n 8
    python3 scripts/fair_exam.py --arm trunk_k --k 5 --seed 0 --n 8
    python3 scripts/fair_exam.py --arm collective --seed 0 --n 8 --dry-run
"""

import http.client
import json
import os
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Outcome class constants
# ---------------------------------------------------------------------------
PASS            = "PASS"
WRONG_CLEAN     = "WRONG_CLEAN"
LOOP_HALT       = "LOOP_HALT"
TOKEN_CAP_TRUNC = "TOKEN_CAP_TRUNC"
INFRA_ERROR     = "INFRA_ERROR"

OUTCOME_CLASSES = (PASS, WRONG_CLEAN, LOOP_HALT, TOKEN_CAP_TRUNC, INFRA_ERROR)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_MAX_NEW_TOKENS   = 1024
DEFAULT_WATCHDOG_FACTOR  = 3.0   # watchdog fires at >= 3× expected wall time
DEFAULT_EXPECTED_TOK_S   = 10.0  # conservative floor when no calibration available
MIN_WATCHDOG_S           = 30    # never less than 30 s regardless of token budget

LOOP_NGRAM_LEN   = 32  # n-gram width for loop detection
LOOP_REPEAT_MIN  = 3   # consecutive occurrences before LOOP_HALT
MAX_RETRIES      = 2   # INFRA_ERROR retry budget per row


# ---------------------------------------------------------------------------
# Loop-halt detector
# ---------------------------------------------------------------------------

def _approx_tokens(text: str) -> list:
    """Split text into approximate token-like units (whitespace + punctuation boundaries)."""
    import re
    return re.findall(r"\S+", text)


def detect_loop(text: str, ngram_len: int = LOOP_NGRAM_LEN, min_repeats: int = LOOP_REPEAT_MIN) -> bool:
    """Return True if any n-gram of `ngram_len` tokens repeats `min_repeats` times consecutively.

    'Consecutively' means three non-overlapping occurrences back-to-back in the token stream.
    """
    toks = _approx_tokens(text)
    if len(toks) < ngram_len * min_repeats:
        return False
    for i in range(len(toks) - ngram_len * min_repeats + 1):
        gram = tuple(toks[i : i + ngram_len])
        consecutive = 1
        pos = i + ngram_len
        while pos + ngram_len <= len(toks):
            if tuple(toks[pos : pos + ngram_len]) == gram:
                consecutive += 1
                if consecutive >= min_repeats:
                    return True
                pos += ngram_len
            else:
                break
    return False


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _post_json(url: str, body: dict, timeout: float) -> dict:
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _watchdog_seconds(max_new_tokens: int, watchdog_factor: float, expected_tok_s: float) -> float:
    expected = max_new_tokens / max(expected_tok_s, 0.1)
    return max(expected * watchdog_factor, MIN_WATCHDOG_S)


# ---------------------------------------------------------------------------
# Single decode call with full contract enforcement
# ---------------------------------------------------------------------------

def _decode(
    url: str,
    messages: list,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    watchdog_s: float | None = None,
    expected_tok_s: float = DEFAULT_EXPECTED_TOK_S,
    watchdog_factor: float = DEFAULT_WATCHDOG_FACTOR,
) -> dict:
    """POST to /v1/chat/completions and return a normalised result dict.

    Returns:
        {
            "text": str,
            "tokens_generated": int,
            "tok_per_s": float,
            "capped": bool,   # server reported n_predict hit
            "error": str | None,
        }
    Raises RuntimeError for server errors that are not timeouts/connection failures.
    """
    if watchdog_s is None:
        watchdog_s = _watchdog_seconds(max_new_tokens, watchdog_factor, expected_tok_s)

    body = {
        "messages": messages,
        "max_tokens": max_new_tokens,
        "temperature": 0.0,
        "top_k": 0,
        "top_p": 1.0,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }

    t0 = time.time()
    raw = _post_json(url + "/v1/chat/completions", body, timeout=watchdog_s)
    elapsed = time.time() - t0

    text = (raw.get("choices", [{}])[0].get("message") or {}).get("content") or ""
    usage = raw.get("usage") or {}
    timings = raw.get("timings") or {}

    tokens_generated = usage.get("completion_tokens", len(_approx_tokens(text)))
    tok_per_s = timings.get("predicted_per_second") or (tokens_generated / elapsed if elapsed > 0 else 0.0)
    capped = tokens_generated >= max_new_tokens

    return {
        "text": text,
        "tokens_generated": tokens_generated,
        "tok_per_s": round(float(tok_per_s), 2),
        "capped": capped,
        "error": None,
    }


# ---------------------------------------------------------------------------
# Outcome classification
# ---------------------------------------------------------------------------

def classify_outcome(text: str, capped: bool, check_fn, task_answer) -> tuple[str, int]:
    """Return (outcome_class, score).  score is 1 on PASS, 0 on everything else."""
    if capped and not text.strip():
        return TOKEN_CAP_TRUNC, 0

    if detect_loop(text):
        return LOOP_HALT, 0

    if capped:
        return TOKEN_CAP_TRUNC, 0

    try:
        ok = bool(check_fn(text, task_answer) if task_answer is not None else check_fn(text))
    except Exception:
        ok = False

    return (PASS if ok else WRONG_CLEAN), (1 if ok else 0)


# ---------------------------------------------------------------------------
# Single row evaluation with retry on INFRA_ERROR
# ---------------------------------------------------------------------------

def eval_row(
    url: str,
    task_id: str,
    arm: str,
    messages: list,
    check_fn,
    task_answer=None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    watchdog_factor: float = DEFAULT_WATCHDOG_FACTOR,
    expected_tok_s: float = DEFAULT_EXPECTED_TOK_S,
    max_retries: int = MAX_RETRIES,
) -> dict:
    """Evaluate one task through one arm.  Retries up to max_retries on INFRA_ERROR.

    Returns a row dict: task_id, arm, outcome_class, tokens_generated, tok_per_s, score.
    """
    watchdog_s = _watchdog_seconds(max_new_tokens, watchdog_factor, expected_tok_s)
    last_error = None

    for attempt in range(max_retries + 1):
        try:
            result = _decode(url, messages, max_new_tokens=max_new_tokens, watchdog_s=watchdog_s)
            outcome, score = classify_outcome(result["text"], result["capped"], check_fn, task_answer)
            return {
                "task_id": task_id,
                "arm": arm,
                "outcome_class": outcome,
                "tokens_generated": result["tokens_generated"],
                "tok_per_s": result["tok_per_s"],
                "score": score,
            }
        except (OSError, http.client.HTTPException, TimeoutError, urllib.error.URLError) as e:
            last_error = str(e)
            if attempt < max_retries:
                time.sleep(2 ** attempt)  # brief back-off before retry
            continue
        except urllib.error.HTTPError as e:
            # HTTP 4xx/5xx from the server: infrastructure fault, not a wrong answer
            last_error = f"HTTP {e.code}: {e.reason}"
            if attempt < max_retries:
                time.sleep(2 ** attempt)
            continue

    # All retries exhausted — emit INFRA_ERROR row (never scored)
    return {
        "task_id": task_id,
        "arm": arm,
        "outcome_class": INFRA_ERROR,
        "tokens_generated": 0,
        "tok_per_s": 0.0,
        "score": 0,
        "error": last_error,
    }


# ---------------------------------------------------------------------------
# S_trunk arm
# ---------------------------------------------------------------------------

def arm_trunk(
    url: str,
    tasks: list,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    system_prompt: str | None = None,
) -> list:
    """Run every task through the trunk (no cell adapter).  Returns list of row dicts.

    Pass the same system_prompt to every arm in a Gate 0 run to satisfy the pinning contract
    (clause 9 of the Gate 0 contract).  None means no system message (bare DNA default).
    """
    rows = []
    for task in tasks:
        messages = []
        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": task["prompt"]})
        row = eval_row(
            url, task["id"], "S_trunk", messages,
            task["check_fn"], task.get("answer"),
            max_new_tokens=max_new_tokens,
        )
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# S_trunk@k arm — PACE compute-matched baseline
# ---------------------------------------------------------------------------

def arm_trunk_k(
    url: str,
    tasks: list,
    k: int,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    system_prompt: str | None = None,
) -> list:
    """S_trunk@k: trunk sampled k times per task, oracle best (PASS if any sample passes).

    k should equal the number of forward passes the collective arm makes per task.
    This is the PACE compute-matched baseline: the collective arm earns nothing if the trunk
    already solves it k-shot.  Pass the same system_prompt as other arms (Gate 0 pinning contract).
    """
    rows = []
    arm_name = f"S_trunk@{k}"
    for task in tasks:
        messages = []
        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": task["prompt"]})
        sample_rows = []
        for _ in range(k):
            row = eval_row(
                url, task["id"], arm_name, messages,
                task["check_fn"], task.get("answer"),
                max_new_tokens=max_new_tokens,
            )
            sample_rows.append(row)
            if row["outcome_class"] == PASS:
                break  # oracle: stop once one sample passes

        # Merge: take best outcome (PASS > anything else)
        passing = [r for r in sample_rows if r["outcome_class"] == PASS]
        best = passing[0] if passing else sample_rows[-1]
        rows.append({
            "task_id": task["id"],
            "arm": arm_name,
            "outcome_class": best["outcome_class"],
            "tokens_generated": sum(r["tokens_generated"] for r in sample_rows),
            "tok_per_s": best["tok_per_s"],
            "score": best["score"],
            "k_samples": len(sample_rows),
        })
    return rows


# ---------------------------------------------------------------------------
# Collective arm placeholder (caller supplies the decode function)
# ---------------------------------------------------------------------------

def arm_collective(
    url: str,
    tasks: list,
    decode_fn,
    arm_name: str = "S_collective",
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    system_prompt: str | None = None,
) -> list:
    """Run the collective arm.  `decode_fn(url, messages, max_new_tokens)` returns a _decode()-style dict.

    The caller (e.g. fusion_probe.py) owns the multi-cell logic; this wrapper enforces the contract
    (loop detection, token cap, INFRA_ERROR retry) around whatever decode_fn produces.

    decode_fn MUST return aggregate tokens_generated across all turns/seats/repairs for this task
    (Gate 0 aggregate token budget clause).  Pass the same system_prompt as other arms.
    """
    rows = []
    for task in tasks:
        messages = []
        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": task["prompt"]})
        last_error = None
        for attempt in range(MAX_RETRIES + 1):
            try:
                result = decode_fn(url, messages, max_new_tokens)
                outcome, score = classify_outcome(result["text"], result["capped"], task["check_fn"], task.get("answer"))
                rows.append({
                    "task_id": task["id"],
                    "arm": arm_name,
                    "outcome_class": outcome,
                    "tokens_generated": result["tokens_generated"],
                    "tok_per_s": result["tok_per_s"],
                    "score": score,
                })
                break
            except (OSError, http.client.HTTPException, TimeoutError, urllib.error.URLError, urllib.error.HTTPError) as e:
                last_error = str(e)
                if attempt < MAX_RETRIES:
                    time.sleep(2 ** attempt)
        else:
            rows.append({
                "task_id": task["id"],
                "arm": arm_name,
                "outcome_class": INFRA_ERROR,
                "tokens_generated": 0,
                "tok_per_s": 0.0,
                "score": 0,
                "error": last_error,
            })
    return rows


# ---------------------------------------------------------------------------
# Score summary helpers
# ---------------------------------------------------------------------------

def summarise(rows: list) -> dict:
    """Aggregate rows by arm.  Excludes INFRA_ERROR rows from pass-rate denominator."""
    from collections import defaultdict
    by_arm: dict = defaultdict(lambda: {"pass": 0, "total": 0, "infra_errors": 0, "loop_halts": 0, "token_caps": 0})
    for r in rows:
        arm = r["arm"]
        oc = r["outcome_class"]
        if oc == INFRA_ERROR:
            by_arm[arm]["infra_errors"] += 1
        else:
            by_arm[arm]["total"] += 1
            by_arm[arm]["pass"] += r["score"]
            if oc == LOOP_HALT:
                by_arm[arm]["loop_halts"] += 1
            elif oc == TOKEN_CAP_TRUNC:
                by_arm[arm]["token_caps"] += 1
    result = {}
    for arm, s in by_arm.items():
        n = s["total"]
        result[arm] = {
            "pass_rate": round(s["pass"] / n, 4) if n else None,
            "pass": s["pass"],
            "total": n,
            "infra_errors": s["infra_errors"],
            "loop_halts": s["loop_halts"],
            "token_caps": s["token_caps"],
        }
    return result


def emergence(rows: list, collective_arm: str = "S_collective", union_arm: str = "S_union") -> float | None:
    """True collective emergence = S_collective pass_rate − S_union pass_rate.

    Returns None if either arm is missing from rows.
    """
    s = summarise(rows)
    if collective_arm not in s or union_arm not in s:
        return None
    pc = s[collective_arm]["pass_rate"]
    pu = s[union_arm]["pass_rate"]
    if pc is None or pu is None:
        return None
    return round(pc - pu, 4)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_dry_tasks(n: int = 4) -> list:
    """Return n trivial tasks for --dry-run (no server needed; check always passes)."""
    return [
        {
            "id": f"dry_{i}",
            "prompt": f"Answer YES to task {i}.",
            "check_fn": lambda text, _=None: "yes" in text.lower(),
            "answer": None,
        }
        for i in range(n)
    ]


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description="fair_exam: contract-enforcing eval harness")
    p.add_argument("--arm", default="trunk", choices=["trunk", "trunk_k"],
                   help="which arm to run (trunk or trunk_k)")
    p.add_argument("--k", type=int, default=5, help="k for S_trunk@k (number of samples)")
    p.add_argument("--url", default="http://127.0.0.1:8096", help="ternary server base URL")
    p.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=8, help="tasks from exam(seed, n)")
    p.add_argument("--dry-run", action="store_true", help="use trivial tasks, no server required")
    p.add_argument("--out", help="write JSON rows to this file")
    args = p.parse_args(argv)

    if args.dry_run:
        tasks = _build_dry_tasks(args.n)
        # In dry-run mode, patch eval_row to return synthetic results without HTTP
        rows = [
            {
                "task_id": t["id"], "arm": args.arm,
                "outcome_class": PASS, "tokens_generated": 10,
                "tok_per_s": 12.5, "score": 1,
            }
            for t in tasks
        ]
    elif args.arm == "trunk":
        from training import exam as exam_mod
        raw_tasks = exam_mod.exam(args.seed, args.n)
        tasks = [
            {"id": t.get("id", f"t{i}"), "prompt": t["task"], "check_fn": t["check"], "answer": t.get("answer")}
            for i, t in enumerate(raw_tasks)
        ]
        rows = arm_trunk(args.url, tasks, max_new_tokens=args.max_new_tokens)
    elif args.arm == "trunk_k":
        from training import exam as exam_mod
        raw_tasks = exam_mod.exam(args.seed, args.n)
        tasks = [
            {"id": t.get("id", f"t{i}"), "prompt": t["task"], "check_fn": t["check"], "answer": t.get("answer")}
            for i, t in enumerate(raw_tasks)
        ]
        rows = arm_trunk_k(args.url, tasks, k=args.k, max_new_tokens=args.max_new_tokens)
    else:
        p.error(f"unknown arm: {args.arm}")

    summary = summarise(rows)
    output = {"rows": rows, "summary": summary}

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(output, indent=2))
        print(f"wrote {len(rows)} rows to {args.out}")
    else:
        print(json.dumps(output, indent=2))

    return output


if __name__ == "__main__":
    main()
