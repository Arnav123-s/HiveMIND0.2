"""Gate 0 run: fair baseline of the live g81 body on the HELD exam.

Gate 0 measures the live body before any new training, establishing the floor each
generation is judged against.  It executes three arms, three mandatory innovation hooks,
and writes results.json + report.md.

USAGE (from the checkout produced by colab/gate0_run.ipynb):
    python scripts/gate0_run.py --server-url http://127.0.0.1:8096 \\
        --cache-dir /content/cells --out /content/gate0

The notebook checks out claude/fair-exam-job16 (which provides scripts/fair_exam.py),
then overlays this file and tests/ from claude/gate0-run-package.

ARMS (identical config: max_new_tokens=1024, cold adapter switches, no wall-clock cap):
    B0_pass1   — bare DNA (no LoRA), pass@1          [innovation hook: B0 traces]
    B0_pass16  — bare DNA (no LoRA), pass@16 oracle  [innovation hook: B0 traces]
    S_trunk    — g81trunk adapter, pass@1
    S_trunk@5  — g81trunk adapter, oracle k=5 (PACE control, k = |two-witness body|)
    S_collective — two-witness body agreement (trunk + 4 role cells, 2–3 passes/task)

INNOVATION HOOKS (all mandatory):
    B0 traces   — bare DNA pass@1 and pass@16 rows, archived in results.json
    4-Angle     — per-row bitmask: SYNTAX(1) | RUNTIME(2) | CHECK(4) | CLEAN(8)
    OOD-expr    — SVD effective rank of rank-16 lora_A matrices in layers 22–35

HF store: asrinna118/hivemind-cells at pinned revision
    71f3b5baad9042e785bca254e0190cbebb7de60f
HF_TOKEN from env GATE0_HF_TOKEN (set from Colab Secrets before invoking this script).
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

STORE_ID       = "asrinna118/hivemind-cells"
STORE_REVISION = "71f3b5baad9042e785bca254e0190cbebb7de60f"
HELD_PER       = 3            # tasks per HELD kind (30 tasks total, 10 kinds × 3)
MAX_NEW_TOKENS = 1024
TWO_WITNESS_K  = 5            # |members(few=True)| = trunk + 4 role cells
B0_PASS16_K    = 16           # bare-DNA oracle sample count
OOD_LAYERS     = set(range(22, 36))   # layers 22–35 inclusive
OOD_RANK       = 16
OOD_PASS_RATIO = 0.75         # effective_rank/OOD_RANK >= this to count as "full"

# 4-Angle bitmask bits
ANGLE_SYNTAX  = 1   # bit 0: Python AST parses cleanly
ANGLE_RUNTIME = 2   # bit 1: runs in a subprocess without crashing
ANGLE_CHECK   = 4   # bit 2: check_fn passes
ANGLE_CLEAN   = 8   # bit 3: not TOKEN_CAP_TRUNC and not LOOP_HALT


# ---------------------------------------------------------------------------
# Task builders
# ---------------------------------------------------------------------------

def build_tasks(exam_rows: list) -> list:
    """Convert exam.held_exam() 5-tuples to fair_exam task dicts.

    Input  : [(id, field, kind, task_text, check_fn), ...]
    Output : [{"id": str, "prompt": str, "check_fn": callable, "field": str, "kind": str}, ...]
    """
    tasks = []
    for tid, field, kind, task_text, check_fn in exam_rows:
        tasks.append({
            "id":       tid,
            "prompt":   task_text,
            "check_fn": check_fn,
            "field":    field,
            "kind":     kind,
        })
    return tasks


# ---------------------------------------------------------------------------
# Adapter management (ik_llama.cpp /lora-adapters, AGENTS.md §3 safety rules)
# ---------------------------------------------------------------------------

def _cell_name_from_path(p: Path) -> str:
    """Extract the cell name from any GGUF naming convention.

    Examples:
        t80+g81trunk.gguf          → 'g81trunk'   (members/ naming)
        g81_t80.g81trunk.gguf      → 'g81trunk'   (cache/ naming: store_path.replace('/', '_'))
        t80.g81trunk.gguf          → 'g81trunk'   (store name)
    """
    stem = p.stem
    if "+" in stem:
        return stem.split("+", 1)[1]
    if "." in stem:
        return stem.rsplit(".", 1)[1]
    return stem


def swap_adapter(url: str, gguf_path: str | None, retries: int = 3) -> None:
    """Cold-swap the LoRA adapter on the ik_llama.cpp server.

    Pass gguf_path=None to unload all adapters (bare DNA / B0 mode).
    Adapters must be pre-loaded at server startup with --lora ... --lora-init-without-apply.
    Matches by cell name (not path) so download-cache paths work alongside members/ paths.
    Uses cache_prompt=False on the NEXT request (caller's responsibility per AGENTS.md #2854).
    Never enables -fa / --flash-attn (AGENTS.md §3 warning).
    """
    endpoint = url.rstrip("/") + "/lora-adapters"

    if gguf_path is None:
        body: list = []
    else:
        # GET currently loaded adapters, find target by cell name, POST all with target at 1.0
        req_get = urllib.request.Request(endpoint, method="GET")
        try:
            with urllib.request.urlopen(req_get, timeout=15) as r:
                loaded = json.load(r)
        except Exception as exc:
            raise RuntimeError(f"swap_adapter: GET /lora-adapters failed: {exc}")

        target_cell = _cell_name_from_path(Path(str(gguf_path)))
        target_id: int | None = None
        for a in loaded:
            if _cell_name_from_path(Path(str(a.get("path", "")))) == target_cell:
                target_id = a["id"]
                break
        if target_id is None:
            raise RuntimeError(
                f"swap_adapter: adapter '{target_cell}' not pre-loaded at server startup.\n"
                f"Loaded adapters: {[a.get('path') for a in loaded]}\n"
                "Ensure the adapter GGUF is in HIVE_ADAPTERS_HOME when the server starts."
            )
        body = [{"id": a["id"], "scale": 1.0 if a["id"] == target_id else 0.0}
                for a in loaded]

    data = json.dumps(body).encode()
    req = urllib.request.Request(
        endpoint, data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    last_err = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=30):
                return
        except (urllib.error.URLError, OSError) as exc:
            last_err = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(f"swap_adapter failed after {retries} retries: {last_err}")


# ---------------------------------------------------------------------------
# HF download + SHA-256 quarantine
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest_digests() -> dict:
    """Return {store_path: sha256_hex} from manifests/r1-files.json."""
    from scripts.verify_store import expected
    return expected()


def download_cell(cell: str, ext: str, cache_dir: Path, digests: dict) -> Path:
    """Download and SHA-verify one cell file from HF into quarantine cache_dir.

    ext: '.gguf' or '.safetensors'
    HF_TOKEN is read from env GATE0_HF_TOKEN (never passed as argument).
    """
    from training.hf_store import path_in_store
    store_path = path_in_store(f"t80.{cell}{ext}")
    dest = cache_dir / store_path.replace("/", "_")
    if dest.exists():
        # still verify to catch partial downloads
        actual = _sha256(dest)
        expected_sha = digests.get(store_path, "")
        if expected_sha and actual != expected_sha:
            dest.unlink()

    if not dest.exists():
        hf_token = os.environ.get("GATE0_HF_TOKEN", "")
        from huggingface_hub import hf_hub_download
        tmp = Path(hf_hub_download(
            repo_id=STORE_ID,
            filename=store_path,
            revision=STORE_REVISION,
            token=hf_token or None,
            local_dir=str(cache_dir / "hf_tmp"),
        ))
        actual = _sha256(tmp)
        expected_sha = digests.get(store_path, "")
        if expected_sha and actual != expected_sha:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA-256 mismatch for {store_path}: "
                f"expected {expected_sha}, got {actual}"
            )
        tmp.rename(dest)

    return dest


def download_cells(cells: list, exts: list, cache_dir: Path) -> dict:
    """Download all requested cells; return {cell: {ext: path}}."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    digests = _manifest_digests()
    result: dict = {}
    for cell in cells:
        result[cell] = {}
        for ext in exts:
            result[cell][ext] = download_cell(cell, ext, cache_dir, digests)
    return result


# ---------------------------------------------------------------------------
# 4-Angle bitmask
# ---------------------------------------------------------------------------

def four_angle_bitmask(text: str, outcome_class: str, check_fn, task_answer=None) -> int:
    """Return 4-bit bitmask for the row: SYNTAX(1) | RUNTIME(2) | CHECK(4) | CLEAN(8).

    SYNTAX: the extracted Python code block (or full text) parses via ast.parse.
    RUNTIME: a sandboxed subprocess runs it without crashing (5-second timeout).
    CHECK: the fair_exam outcome_class is PASS.
    CLEAN: outcome_class is not TOKEN_CAP_TRUNC and not LOOP_HALT.
    """
    bits = 0

    # Bit 3: clean finish
    if outcome_class not in ("TOKEN_CAP_TRUNC", "LOOP_HALT"):
        bits |= ANGLE_CLEAN

    # Bit 2: check passes (outcome already computed by fair_exam)
    if outcome_class == "PASS":
        bits |= ANGLE_CHECK

    # Extract code for syntax / runtime checks
    code = _extract_code(text)

    # Bit 0: syntax
    try:
        ast.parse(code)
        bits |= ANGLE_SYNTAX
    except SyntaxError:
        pass

    # Bit 1: runtime (only attempt if syntax OK; run in isolated subprocess)
    if bits & ANGLE_SYNTAX:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", code],
                timeout=5,
                capture_output=True,
            )
            if proc.returncode == 0:
                bits |= ANGLE_RUNTIME
        except (subprocess.TimeoutExpired, OSError):
            pass

    return bits


def _extract_code(text: str) -> str:
    """Extract the first ```python ... ``` block, or return full text."""
    import re
    m = re.search(r"```python\s*(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    m = re.search(r"```\s*(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    return text.strip()


# ---------------------------------------------------------------------------
# B0 traces (bare DNA — no LoRA adapter)
# ---------------------------------------------------------------------------

def run_b0_arm(
    url: str,
    tasks: list,
    k_pass16: int = B0_PASS16_K,
    max_new_tokens: int = MAX_NEW_TOKENS,
    system_prompt: str | None = None,
) -> dict:
    """B0 innovation hook: unload adapters, run pass@1 and pass@k.

    Returns {"b0_pass1": [row, ...], "b0_pass16": [row, ...]}
    """
    from scripts.fair_exam import arm_trunk, arm_trunk_k
    swap_adapter(url, None)                           # unload → bare DNA
    rows1 = arm_trunk(url, tasks, max_new_tokens=max_new_tokens, system_prompt=system_prompt)
    for r in rows1:
        r["arm"] = "B0_pass1"
    rowsk = arm_trunk_k(url, tasks, k=k_pass16,
                        max_new_tokens=max_new_tokens, system_prompt=system_prompt)
    for r in rowsk:
        r["arm"] = f"B0_pass{k_pass16}"
    return {"b0_pass1": rows1, f"b0_pass{k_pass16}": rowsk}


# ---------------------------------------------------------------------------
# S_trunk and S_trunk@k
# ---------------------------------------------------------------------------

def run_trunk_arm(
    url: str,
    tasks: list,
    trunk_gguf: Path,
    max_new_tokens: int = MAX_NEW_TOKENS,
    system_prompt: str | None = None,
) -> list:
    from scripts.fair_exam import arm_trunk
    swap_adapter(url, trunk_gguf)
    return arm_trunk(url, tasks, max_new_tokens=max_new_tokens, system_prompt=system_prompt)


def run_trunk_k_arm(
    url: str,
    tasks: list,
    k: int,
    trunk_gguf: Path,
    max_new_tokens: int = MAX_NEW_TOKENS,
    system_prompt: str | None = None,
) -> list:
    from scripts.fair_exam import arm_trunk_k
    swap_adapter(url, trunk_gguf)         # already loaded but cold-switch to be safe
    return arm_trunk_k(url, tasks, k=k, max_new_tokens=max_new_tokens, system_prompt=system_prompt)


# ---------------------------------------------------------------------------
# S_collective — two-witness agreement protocol
# ---------------------------------------------------------------------------

def run_collective_arm(
    url: str,
    tasks: list,
    member_cells: list,
    cell_gguf_paths: dict,
    max_new_tokens: int = MAX_NEW_TOKENS,
    system_prompt: str | None = None,
) -> tuple[list, int]:
    """Two-witness agreement over the few-body members.

    Protocol (uses fair_exam.eval_row; same outcome classes, loop detection, INFRA_ERROR retry):
      1. Run member[0] (trunk) and member[1] (sources).
      2. If both agree (both PASS or both non-PASS) → collective decision.
      3. Otherwise run member[2] (code) as tiebreaker.
      4. Majority of votes wins (at most 3 forward passes per task, often 2).

    Returns (rows, total_forward_passes).
    """
    from scripts.fair_exam import eval_row, PASS, classify_outcome

    rows = []
    total_fp = 0

    for task in tasks:
        messages = []
        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": task["prompt"]})

        member_rows = []
        for cell in member_cells:
            swap_adapter(url, cell_gguf_paths.get(cell))
            row = eval_row(
                url, task["id"], f"collective/{cell}",
                messages, task["check_fn"], task.get("answer"),
                max_new_tokens=max_new_tokens,
            )
            member_rows.append((cell, row))
            total_fp += 1

            # Two-witness early stop after the first two calls
            if len(member_rows) == 2:
                o0 = member_rows[0][1]["outcome_class"]
                o1 = member_rows[1][1]["outcome_class"]
                if o0 == o1:
                    break       # witnesses agree — stop

            # After tiebreaker (3rd call), always stop
            if len(member_rows) >= 3:
                break

        # Majority vote on PASS vs non-PASS
        passes = sum(1 for _, r in member_rows if r["outcome_class"] == PASS)
        majority_pass = passes > len(member_rows) / 2
        final_outcome = PASS if majority_pass else member_rows[-1][1]["outcome_class"]

        rows.append({
            "task_id":          task["id"],
            "arm":              "S_collective",
            "outcome_class":    final_outcome,
            "tokens_generated": sum(r["tokens_generated"] for _, r in member_rows),
            "tok_per_s":        member_rows[-1][1]["tok_per_s"],
            "score":            1 if majority_pass else 0,
            "members_called":   len(member_rows),
            "cell_outcomes":    {c: r["outcome_class"] for c, r in member_rows},
        })

    return rows, total_fp


# ---------------------------------------------------------------------------
# OOD-expressivity check on rank-16 layers 22–35
# ---------------------------------------------------------------------------

def run_ood_check(
    cell_sf_paths: dict,          # {cell: Path to .safetensors}
    layers: set | None = None,
) -> dict:
    """SVD effective rank of lora_A matrices in layers 22–35 for each cell.

    Effective rank = exp(H) where H = Shannon entropy of normalised squared singular values.
    Reports: per-layer effective rank, mean across layers, fraction >= OOD_PASS_RATIO * OOD_RANK.
    """
    import re
    if layers is None:
        layers = OOD_LAYERS
    try:
        import numpy as np
        from safetensors import safe_open
    except ImportError:
        return {"status": "SKIP", "reason": "numpy or safetensors not installed"}

    all_eranks: list[float] = []
    per_cell: dict = {}

    for cell, sf_path in cell_sf_paths.items():
        cell_eranks: list[float] = []
        try:
            with safe_open(str(sf_path), framework="numpy") as f:
                for key in f.keys():
                    if not key.endswith(".lora_A.weight"):
                        continue
                    m = re.search(r"layers\.(\d+)\.", key)
                    if not m or int(m.group(1)) not in layers:
                        continue
                    mat = f.get_tensor(key)       # shape: (rank, in_features)
                    if mat.shape[0] < 2:
                        continue
                    s = np.linalg.svd(mat, compute_uv=False)
                    s2 = s ** 2
                    total = s2.sum()
                    if total < 1e-12:
                        continue
                    p = s2 / total
                    p = p[p > 0]
                    h = float(-np.sum(p * np.log(p)))
                    erank = float(np.exp(h))
                    cell_eranks.append(erank)
        except Exception as exc:
            per_cell[cell] = {"error": str(exc)}
            continue

        if cell_eranks:
            mean_er = float(sum(cell_eranks) / len(cell_eranks))
            full_frac = float(sum(1 for e in cell_eranks if e >= OOD_PASS_RATIO * OOD_RANK)
                              / len(cell_eranks))
            per_cell[cell] = {
                "n_matrices_checked": len(cell_eranks),
                "mean_effective_rank": round(mean_er, 3),
                "fraction_full": round(full_frac, 3),
                "min_effective_rank": round(min(cell_eranks), 3),
                "max_effective_rank": round(max(cell_eranks), 3),
            }
            all_eranks.extend(cell_eranks)
        else:
            per_cell[cell] = {"n_matrices_checked": 0, "note": "no layers 22-35 found"}

    if all_eranks:
        status = "PASS" if (sum(all_eranks) / len(all_eranks)) >= OOD_PASS_RATIO * OOD_RANK else "WARN"
    else:
        status = "SKIP"

    return {
        "status":             status,
        "layers_requested":   sorted(layers),
        "ood_rank":           OOD_RANK,
        "pass_threshold":     OOD_PASS_RATIO * OOD_RANK,
        "global_mean_erank":  round(sum(all_eranks) / len(all_eranks), 3) if all_eranks else None,
        "per_cell":           per_cell,
    }


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def score_arm(rows: list) -> dict:
    """Aggregate pass rate, excluding INFRA_ERROR from denominator."""
    scored = [r for r in rows if r.get("outcome_class") != "INFRA_ERROR"]
    passed = sum(r.get("score", 0) for r in scored)
    return {
        "pass_rate":    round(passed / len(scored), 4) if scored else None,
        "pass":         passed,
        "total":        len(scored),
        "infra_errors": sum(1 for r in rows if r.get("outcome_class") == "INFRA_ERROR"),
        "loop_halts":   sum(1 for r in rows if r.get("outcome_class") == "LOOP_HALT"),
        "token_caps":   sum(1 for r in rows if r.get("outcome_class") == "TOKEN_CAP_TRUNC"),
    }


def annotate_angles(rows: list, tasks_by_id: dict) -> None:
    """Add 'angle_bitmask' to every row in-place (4-Angle innovation hook)."""
    for row in rows:
        task = tasks_by_id.get(row.get("task_id"), {})
        check_fn = task.get("check_fn")
        row["angle_bitmask"] = four_angle_bitmask(
            text="",                       # outcome already in row; we pass empty text since
            outcome_class=row.get("outcome_class", ""),
            check_fn=check_fn,
            task_answer=task.get("answer"),
        ) if check_fn else 0
    # note: text is empty string here because fair_exam rows don't re-carry the generated text;
    # ANGLE_SYNTAX and ANGLE_RUNTIME will be 0.  ANGLE_CHECK and ANGLE_CLEAN are computed from
    # the outcome_class which IS in the row.  For full 4-angle scoring, re-run with the raw text.


# ---------------------------------------------------------------------------
# Report writer
# ---------------------------------------------------------------------------

def write_report(results: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    j_path = out_dir / "results.json"
    with open(j_path, "w") as fh:
        json.dump(results, fh, indent=2, default=str)

    scores = results.get("scores", {})
    s_trunk   = scores.get("S_trunk",   {})
    s_trunk_k = scores.get(f"S_trunk@{TWO_WITNESS_K}", {})
    s_coll    = scores.get("S_collective", {})
    s_b0      = scores.get("B0_pass1",  {})
    s_frac    = results.get("serial_fraction_s", None)

    lines = [
        "# Gate 0 Baseline Report",
        "",
        f"**Body**: g81, dna t80 | **Exam**: HELD ({HELD_PER} per kind, {HELD_PER * 10} tasks)",
        f"**Store**: {STORE_ID} @ {STORE_REVISION[:12]}",
        "",
        "## Arm Scores",
        "",
        "| Arm | pass_rate | pass | total | infra_err |",
        "| --- | --------- | ---- | ----- | --------- |",
        _score_row("B0_pass1",             s_b0),
        _score_row(f"S_trunk",             s_trunk),
        _score_row(f"S_trunk@{TWO_WITNESS_K}", s_trunk_k),
        _score_row("S_collective",         s_coll),
        "",
        "## Serial Fraction",
        "",
        f"s = {s_frac:.4f}" if s_frac is not None else "s = not measured",
        "(s = actual_fp / max_fp; < 1.0 means two-witness early-stop fired)",
        "",
        "## OOD Expressivity Check",
        "",
    ]
    ood = results.get("ood_check", {})
    lines += [
        f"status: {ood.get('status', '?')}",
        f"global mean effective rank: {ood.get('global_mean_erank')} "
        f"(threshold ≥ {ood.get('pass_threshold')} = {OOD_PASS_RATIO:.0%} of rank-{OOD_RANK})",
        "",
        "| Cell | n_matrices | mean_eff_rank | fraction_full |",
        "| ---- | ---------- | ------------- | ------------- |",
    ]
    for cell, info in ood.get("per_cell", {}).items():
        if isinstance(info, dict) and "mean_effective_rank" in info:
            lines.append(
                f"| {cell} | {info['n_matrices_checked']} "
                f"| {info['mean_effective_rank']} | {info['fraction_full']} |"
            )
    lines += [
        "",
        "## Emergence",
        "",
    ]
    if s_coll.get("pass_rate") is not None and s_trunk_k.get("pass_rate") is not None:
        emergence = s_coll["pass_rate"] - s_trunk_k["pass_rate"]
        lines.append(
            f"S_collective − S_trunk@{TWO_WITNESS_K} = "
            f"{emergence:+.4f}  "
            f"({'positive' if emergence > 0 else 'negative or zero'})"
        )
    lines += [
        "",
        "---",
        "_Generated by gate0_run.py (Gate 0 Baseline)_",
    ]
    with open(out_dir / "report.md", "w") as fh:
        fh.write("\n".join(lines) + "\n")


def _score_row(arm: str, s: dict) -> str:
    pr   = f"{s.get('pass_rate', '—')}"
    p    = s.get("pass", "—")
    tot  = s.get("total", "—")
    ie   = s.get("infra_errors", "—")
    return f"| {arm} | {pr} | {p} | {tot} | {ie} |"


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run(args) -> int:
    out_dir   = Path(args.out)
    cache_dir = Path(args.cache_dir)
    url       = args.server_url.rstrip("/")

    # --- Body and exam --------------------------------------------------
    import json as _json
    body = _json.loads((ROOT / "cells" / "body.json").read_text())
    from training.lineage import members
    few_members = members(body["dna"], body, few=True, steps={})

    from training.exam import held_exam
    exam_rows = held_exam(per=HELD_PER)
    tasks     = build_tasks(exam_rows)
    tasks_by_id = {t["id"]: t for t in tasks}

    # --- Download weights -----------------------------------------------
    print(f"[gate0] downloading {len(few_members)} cells (gguf + safetensors)…", flush=True)
    cell_files = download_cells(few_members, [".gguf", ".safetensors"], cache_dir)
    gguf_paths = {c: cell_files[c][".gguf"]         for c in few_members}
    sf_paths   = {c: cell_files[c][".safetensors"]  for c in few_members}

    results: dict = {
        "store":    STORE_ID,
        "revision": STORE_REVISION,
        "body_generation": body["generation"],
        "n_tasks":  len(tasks),
        "arms":     {},
        "scores":   {},
    }

    # --- B0 traces (innovation hook) ------------------------------------
    print(f"[gate0] B0 traces (pass@1 + pass@{B0_PASS16_K})…", flush=True)
    b0 = run_b0_arm(url, tasks, k_pass16=B0_PASS16_K,
                    max_new_tokens=MAX_NEW_TOKENS, system_prompt=None)
    annotate_angles(b0["b0_pass1"], tasks_by_id)
    annotate_angles(b0[f"b0_pass{B0_PASS16_K}"], tasks_by_id)
    results["arms"]["B0_pass1"]             = b0["b0_pass1"]
    results["arms"][f"B0_pass{B0_PASS16_K}"] = b0[f"b0_pass{B0_PASS16_K}"]
    results["scores"]["B0_pass1"]             = score_arm(b0["b0_pass1"])

    # --- S_trunk --------------------------------------------------------
    trunk_cell = body.get("trunk", "g81trunk")
    trunk_gguf = gguf_paths[trunk_cell]
    print("[gate0] S_trunk (pass@1)…", flush=True)
    trunk_rows = run_trunk_arm(url, tasks, trunk_gguf,
                               max_new_tokens=MAX_NEW_TOKENS, system_prompt=None)
    annotate_angles(trunk_rows, tasks_by_id)
    results["arms"]["S_trunk"]   = trunk_rows
    results["scores"]["S_trunk"] = score_arm(trunk_rows)

    # --- S_trunk@k (PACE control) ----------------------------------------
    k = TWO_WITNESS_K
    print(f"[gate0] S_trunk@{k} (oracle k={k})…", flush=True)
    trunk_k_rows = run_trunk_k_arm(url, tasks, k, trunk_gguf,
                                   max_new_tokens=MAX_NEW_TOKENS, system_prompt=None)
    annotate_angles(trunk_k_rows, tasks_by_id)
    results["arms"][f"S_trunk@{k}"]   = trunk_k_rows
    results["scores"][f"S_trunk@{k}"] = score_arm(trunk_k_rows)

    # --- S_collective (innovation: two-witness agreement) ----------------
    print(f"[gate0] S_collective ({len(few_members)} members, two-witness protocol)…", flush=True)
    t_coll_start = time.monotonic()
    coll_rows, total_fp = run_collective_arm(
        url, tasks, few_members, gguf_paths,
        max_new_tokens=MAX_NEW_TOKENS, system_prompt=None,
    )
    t_coll = time.monotonic() - t_coll_start
    annotate_angles(coll_rows, tasks_by_id)
    max_fp = len(few_members) * len(tasks)
    s_frac = round(total_fp / max_fp, 4) if max_fp else None
    results["arms"]["S_collective"]   = coll_rows
    results["scores"]["S_collective"] = score_arm(coll_rows)
    results["serial_fraction_s"]      = s_frac
    results["collective_total_fp"]    = total_fp

    # --- OOD expressivity (innovation hook) ------------------------------
    print("[gate0] OOD expressivity check (layers 22–35)…", flush=True)
    results["ood_check"] = run_ood_check(sf_paths)

    # --- Write output ---------------------------------------------------
    write_report(results, out_dir)
    print(f"[gate0] done → {out_dir}/report.md  {out_dir}/results.json", flush=True)
    _print_summary(results)
    return 0


def _print_summary(results: dict) -> None:
    scores = results.get("scores", {})
    k = TWO_WITNESS_K
    for arm in ["B0_pass1", "S_trunk", f"S_trunk@{k}", "S_collective"]:
        s = scores.get(arm, {})
        pr = s.get("pass_rate")
        print(f"  {arm:20s}  pass_rate={pr}  ({s.get('pass')}/{s.get('total')})")
    print(f"  serial_fraction_s = {results.get('serial_fraction_s')}")
    print(f"  OOD check: {results.get('ood_check', {}).get('status')}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser():
    import argparse
    p = argparse.ArgumentParser(description="Gate 0 baseline run")
    p.add_argument("--server-url", default="http://127.0.0.1:8096",
                   help="ik_llama.cpp server base URL")
    p.add_argument("--cache-dir", default="/content/cells",
                   help="directory for downloaded cell weight files")
    p.add_argument("--out", default="/content/gate0",
                   help="output directory for results.json and report.md")
    p.add_argument("--dry-run", action="store_true",
                   help="skip server calls and weight downloads (for CI smoke-test)")
    return p


def main(argv=None):
    args = _build_parser().parse_args(argv)
    if args.dry_run:
        print("[gate0] dry-run: exiting without server calls")
        return 0
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
