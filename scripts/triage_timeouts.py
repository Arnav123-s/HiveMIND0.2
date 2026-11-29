"""triage_timeouts.py — classify R4 attempt-3 timeout transcripts.

Each transcript is classified as one of:
  SLOW_COHERENT  — the agent was still making progress when it was killed (new steps, new output near end)
  LOOP_FAIL      — the agent was repeating tokens/steps (detected via n-gram or step-level repetition)
  UNREADABLE     — cannot determine either (empty, corrupt, or completely missing)

Usage:
    python3 scripts/triage_timeouts.py --dir runs/exam/worker-evidence/r4
    python3 scripts/triage_timeouts.py --dir /path/to/transcripts [--out triage.json]
    python3 scripts/triage_timeouts.py --dry-run

Blockers:
  R4_TRANSCRIPTS_NOT_IN_REPO: R4 attempt-3 transcripts lived in the Colab session that ran them and
  were not committed to the repo.  This script cannot classify what it cannot read.  Pass --dir to any
  directory holding transcript .md / .txt / .json files, and the script will classify what it finds.
  With no reachable transcripts the output carries a named blocker row for each missing ID.
"""

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Classification labels
SLOW_COHERENT = "SLOW_COHERENT"
LOOP_FAIL     = "LOOP_FAIL"
UNREADABLE    = "UNREADABLE"

LABELS = (SLOW_COHERENT, LOOP_FAIL, UNREADABLE)

# Thresholds
LOOP_NGRAM_LEN   = 20   # shorter than fair_exam.py: step-level n-grams are coarser
LOOP_REPEAT_MIN  = 3
TAIL_LINES       = 30   # lines read from the end of transcript to look for progress signals
PROGRESS_PATTERNS = [
    re.compile(r"\bstep\s+\d+", re.I),
    re.compile(r"\bline\s+\d+", re.I),
    re.compile(r"\biteration\s+\d+", re.I),
    re.compile(r"\battempt\s+\d+", re.I),
    re.compile(r"(?:running|executing|computing|writing|reading|fetching)\b", re.I),
    re.compile(r"```"),          # code block still open
    re.compile(r"\.\.\.\s*$"),   # trailing ellipsis → mid-sentence
]


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------

def _read_transcript(path: Path) -> str | None:
    """Read a transcript file (.md, .txt, .json).  Returns text or None."""
    try:
        raw = path.read_text(errors="replace")
    except OSError:
        return None
    if path.suffix.lower() == ".json":
        try:
            obj = json.loads(raw)
            # Common shapes: list of {"role":…,"content":…} or {"transcript":…}
            if isinstance(obj, list):
                return "\n".join(m.get("content", "") for m in obj if isinstance(m, dict))
            if isinstance(obj, dict):
                return obj.get("transcript") or obj.get("text") or obj.get("output") or raw
        except (json.JSONDecodeError, TypeError):
            return raw
    return raw


# ---------------------------------------------------------------------------
# Loop detection (word-level, same approach as fair_exam.py but shorter grams)
# ---------------------------------------------------------------------------

def _approx_tokens(text: str) -> list:
    return re.findall(r"\S+", text)


def _has_text_loop(text: str) -> bool:
    toks = _approx_tokens(text)
    n = LOOP_NGRAM_LEN
    if len(toks) < n * LOOP_REPEAT_MIN:
        return False
    for i in range(len(toks) - n * LOOP_REPEAT_MIN + 1):
        gram = tuple(toks[i : i + n])
        consecutive = 1
        pos = i + n
        while pos + n <= len(toks):
            if tuple(toks[pos : pos + n]) == gram:
                consecutive += 1
                if consecutive >= LOOP_REPEAT_MIN:
                    return True
                pos += n
            else:
                break
    return False


def _has_step_loop(lines: list) -> bool:
    """Check for repeated identical non-empty lines (step-level repetition)."""
    nonempty = [l.strip() for l in lines if l.strip()]
    if len(nonempty) < LOOP_REPEAT_MIN:
        return False
    n = min(10, len(nonempty) // LOOP_REPEAT_MIN)
    if n < 1:
        return False
    for i in range(len(nonempty) - n * LOOP_REPEAT_MIN + 1):
        gram = tuple(nonempty[i : i + n])
        consecutive = 1
        pos = i + n
        while pos + n <= len(nonempty):
            if tuple(nonempty[pos : pos + n]) == gram:
                consecutive += 1
                if consecutive >= LOOP_REPEAT_MIN:
                    return True
                pos += n
            else:
                break
    return False


# ---------------------------------------------------------------------------
# Progress detection
# ---------------------------------------------------------------------------

def _has_progress_signal(text: str) -> bool:
    """Return True if the tail of the transcript shows active work signals."""
    lines = text.splitlines()
    tail = "\n".join(lines[-TAIL_LINES:])
    return any(pat.search(tail) for pat in PROGRESS_PATTERNS)


# ---------------------------------------------------------------------------
# Single transcript classification
# ---------------------------------------------------------------------------

def classify_transcript(path: Path) -> dict:
    """Return {path, label, reason, blocker}."""
    text = _read_transcript(path)
    if not text or not text.strip():
        return {"path": str(path), "label": UNREADABLE, "reason": "empty or unreadable", "blocker": None}

    if _has_text_loop(text) or _has_step_loop(text.splitlines()):
        return {"path": str(path), "label": LOOP_FAIL, "reason": "repeated n-gram or step detected", "blocker": None}

    if _has_progress_signal(text):
        return {"path": str(path), "label": SLOW_COHERENT, "reason": "progress signal in tail", "blocker": None}

    # Cannot confidently classify as either: fall through to UNREADABLE
    return {"path": str(path), "label": UNREADABLE, "reason": "no loop and no progress signal", "blocker": None}


# ---------------------------------------------------------------------------
# Directory scan
# ---------------------------------------------------------------------------

def triage_directory(transcript_dir: Path, task_ids: list | None = None) -> list:
    """Classify all transcript files in `transcript_dir`.

    If `task_ids` is given, emit a blocker row for each ID with no matching file.
    """
    results = []
    found_paths = set()

    if transcript_dir.is_dir():
        for path in sorted(transcript_dir.iterdir()):
            if path.suffix.lower() in (".md", ".txt", ".json") and path.is_file():
                result = classify_transcript(path)
                results.append(result)
                found_paths.add(path.stem)
    else:
        results.append({
            "path": str(transcript_dir),
            "label": UNREADABLE,
            "reason": "directory does not exist",
            "blocker": "R4_TRANSCRIPTS_NOT_IN_REPO",
        })

    # Emit blocker rows for expected task IDs with no transcript
    if task_ids:
        for tid in task_ids:
            if tid not in found_paths:
                results.append({
                    "path": str(transcript_dir / tid),
                    "label": UNREADABLE,
                    "reason": f"no transcript file found for task {tid}",
                    "blocker": "R4_TRANSCRIPTS_NOT_IN_REPO",
                })

    return results


# ---------------------------------------------------------------------------
# Default R4 transcript path (may not exist)
# ---------------------------------------------------------------------------

def _default_r4_dir() -> Path:
    """Best-guess path where R4 attempt-3 transcripts would live if they had been saved."""
    candidates = [
        ROOT / "runs" / "exam" / "worker-evidence" / "r4",
        ROOT / "runs" / "r4",
        ROOT / "training" / "reports" / "r4",
    ]
    for c in candidates:
        if c.is_dir():
            return c
    return candidates[0]  # return first even if absent (triage_directory handles missing dir)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description="Classify R4 timeout transcripts")
    p.add_argument("--dir", type=Path, help="directory of transcript files (default: auto-detect R4 path)")
    p.add_argument("--out", type=Path, help="write JSON results to this file")
    p.add_argument("--dry-run", action="store_true", help="synthetic test: classify two tiny inline transcripts")
    args = p.parse_args(argv)

    if args.dry_run:
        import tempfile, textwrap
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            (td / "loopy.md").write_text(
                "step 1 done\n" * 40,
            )
            (td / "progressing.md").write_text(
                textwrap.dedent("""\
                    Starting computation...
                    step 1 complete
                    step 2 complete
                    Running analysis on chunk 3...
                """),
            )
            (td / "empty.md").write_text("")
            results = triage_directory(td)
        print(json.dumps(results, indent=2))
        return results

    transcript_dir = args.dir or _default_r4_dir()
    results = triage_directory(transcript_dir)

    blockers = [r for r in results if r.get("blocker")]
    summary = {
        SLOW_COHERENT: sum(1 for r in results if r["label"] == SLOW_COHERENT),
        LOOP_FAIL:     sum(1 for r in results if r["label"] == LOOP_FAIL),
        UNREADABLE:    sum(1 for r in results if r["label"] == UNREADABLE),
        "blockers":    len(blockers),
    }

    output = {
        "transcript_dir": str(transcript_dir),
        "summary": summary,
        "results": results,
    }

    if blockers:
        output["named_blockers"] = [
            {"id": "R4_TRANSCRIPTS_NOT_IN_REPO",
             "detail": (
                 "R4 attempt-3 transcripts were not committed to the repo (they lived in the Colab session). "
                 "Pass --dir <path> to any directory holding .md/.txt/.json transcript files. "
                 f"Affected: {[r['path'] for r in blockers[:5]]}"
             )}
        ]

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(output, indent=2))
        print(f"wrote {len(results)} results to {args.out}")
    else:
        print(json.dumps(output, indent=2))

    return output


if __name__ == "__main__":
    main()
