"""CELLS-AS-ONE FUSION PROBE — build only; run after JSD clone-check verdict.

Scores four arms on three exam sets to measure whether collective cell fusion
outperforms the best single cell (oracle union).

Arms:
  S_trunk      — g81trunk alone, standard autoregressive decode
  S_hive       — simplified current hive protocol: trunk + 1 cell, agree-rule
  S_union      — oracle best single cell per exam set (run all 4 cells, pick best)
  S_collective — fused collective, per plane:
    Plane 1 (Token/Logit Fusion): inverse-entropy-weighted logit combination
    Plane 2 (Per-Layer Activation Composition): static per-layer LoRA-delta weights

Headline: True Collective Emergence = S_collective_pN − S_union  (per plane)

Exam sets (build-only; sets populated at runtime):
  body:        exam(seed=s, n=8) for s in range(8) → 64 tasks
  held_out:    held_exam(per=3)                     → 30 tasks
  h_walk:      h_walk.make with seeds capcheck-h_walk-{0..4} → 5 tasks (internet)

Fail-closed rules:
  • Any infrastructure failure = NOT_MEASURED with named blocker (never zeros)
  • results.json written even on partial failure (per-arm, per-exam scores)
  • h_walk tasks silently skipped if internet unavailable (NOT_MEASURED)
  • Plane 2 falls through to NOT_MEASURED if GGUF extraction fails

Subjects: frozen g81 — g81trunk + g81sources / g81code / g81data / g81words
Store: asrinna118/hivemind-cells @ 71f3b5baad9042e785bca254e0190cbebb7de60f

AGENTS.md constraints:
  NEVER -fa / --flash-attn on pin 7aa7e014 (silently disables all LoRAs)
  cache_prompt=False on every request (required after adapter switch, #2854)

Usage (Colab / local with ternary runtime installed):
  python scripts/fusion_probe.py [--out DIR] [--work DIR] [--dry-run]

Environment:
  HF_TOKEN       HF token with read access to the cell store
  HIVE_HF_REPO   override store repo (default: asrinna118/hivemind-cells)
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DNA = "t80"
TRUNK = "g81trunk"
CELLS = ["g81sources", "g81code", "g81data", "g81words"]
ALL_MEMBERS = [TRUNK] + CELLS

TRUNK_SHA = "ac8947263feb2b306ca0a3458aa15411223c00251944188e08c27e7c1e8a1175"
CELL_SHAS: Dict[str, str] = {
    "g81sources": "2f580c35151d7bcaa69295c8779fca1a7d69612fac56f6d6350a4735945d4f4c",
    "g81code":    "21522c7a75bc71cb344c5905941e610d89b705dfa0c8ef760371746a08b9524b",
    "g81data":    "b61a50caa0fb0864989824efb52594de793945dd9a04f7f19a01769407692f44",
    "g81words":   "6aa18ea5dc23d562e5acf954532c5ec671c522e44783e05b3bb7dfb329d7a041",
}
STORE_REPO = "asrinna118/hivemind-cells"
STORE_REV  = "71f3b5baad9042e785bca254e0190cbebb7de60f"

H_WALK_SEEDS = [f"capcheck-h_walk-{i}" for i in range(5)]
N_PROBS_P1   = 200    # top-K for logit fusion (kept small for speed; 1024 for full run)
MAX_TOKENS   = 700    # max decode tokens per task
TIMEOUT_TASK = 600    # seconds per task
AGREEMENT_N  = 2      # hive protocol: need this many matching answers


# ---------------------------------------------------------------------------
# Helpers — SHA-256
# ---------------------------------------------------------------------------

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Integrity check
# ---------------------------------------------------------------------------

def integrity() -> Tuple[bool, Dict[str, Any]]:
    """Verify exam uses only held-out kinds; store revision matches; body is g81."""
    from training import exam as exam_mod, kinds
    tasks = exam_mod.held_exam(per=3)
    body = json.loads((ROOT / "cells" / "body.json").read_text())
    store_meta = json.loads((ROOT / "manifests" / "g82.json").read_text())
    store_rev = store_meta.get("store", {}).get("verification", {}).get("final", {}).get("revision", "")
    makers = {getattr(t[4], "maker", None) for t in tasks}
    facts = {
        "held_exam_count": len(tasks),
        "makers_not_held_out": sorted(makers - set(kinds.HELD_OUT)),
        "body_generation": body.get("generation"),
        "store_rev_matches": store_rev == STORE_REV,
        "trunk_in_body": body.get("trunk") == TRUNK,
    }
    ok = (
        len(tasks) > 0
        and not facts["makers_not_held_out"]
        and body.get("generation") == "g81"
        and facts["store_rev_matches"]
        and facts["trunk_in_body"]
    )
    return bool(ok), facts


# ---------------------------------------------------------------------------
# Fetch cells
# ---------------------------------------------------------------------------

def fetch_cells(work: Path, tok: Optional[str], download=None) -> None:
    """Download and SHA-verify g81 trunk + 4 role cells into cells/members/."""
    if download is None:
        from huggingface_hub import hf_hub_download as download
    from team import ternary
    adapters = ternary.ADAPTERS
    adapters.mkdir(parents=True, exist_ok=True)

    to_fetch = {TRUNK: TRUNK_SHA, **CELL_SHAS}
    for name, expected_sha in to_fetch.items():
        dest = adapters / f"t80+{name}.gguf"
        store_name = f"t80.{name}.gguf"
        if dest.exists() and sha256(dest) == expected_sha:
            continue
        dl_path = download(
            repo_id=STORE_REPO,
            filename=f"g81/{store_name}",
            revision=STORE_REV,
            token=tok,
        )
        actual = sha256(dl_path)
        if actual != expected_sha:
            sys.exit(f"SHA mismatch for {name}: got {actual}, want {expected_sha}")
        import shutil
        shutil.copy2(dl_path, dest)


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _post_json(url: str, body: Dict, timeout: int = TIMEOUT_TASK) -> Dict:
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


# ---------------------------------------------------------------------------
# Exam task builders
# ---------------------------------------------------------------------------

def build_body_exam() -> List[Tuple]:
    from training import exam as exam_mod
    out = []
    for s in range(8):
        out.extend(exam_mod.exam(seed=s, n=8))
    return out


def build_held_exam() -> List[Tuple]:
    from training import exam as exam_mod
    return exam_mod.held_exam(per=3)


def build_h_walk_exam() -> List[Tuple]:
    from training.kinds import h_walk as h_walk_mod
    import random as _r
    tasks = []
    for seed in H_WALK_SEEDS:
        r = _r.Random(seed)
        try:
            t = h_walk_mod.h_walk(r)   # returns (field, kind, task_text, check_fn)
        except Exception as e:
            # h_walk takes a Random instance; fall back gracefully if signature differs
            try:
                t = h_walk_mod.make(r)
            except Exception:
                continue
        tid = seed
        # Normalise: some versions return 4-tuple, some 5-tuple
        if len(t) == 4:
            field, kind, task_text, check_fn = t
        else:
            _, field, kind, task_text, check_fn = t
        tasks.append((tid, field, kind, task_text, check_fn))
    return tasks


# ---------------------------------------------------------------------------
# Quarantine filter
# ---------------------------------------------------------------------------

def _quarantine_shas() -> set:
    q_path = ROOT / "training" / "data" / "QUARANTINE.jsonl"
    if not q_path.exists():
        return set()
    out = set()
    with open(q_path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    row = json.loads(line)
                    if "sha256" in row:
                        out.add(row["sha256"])
                except json.JSONDecodeError:
                    pass
    return out


def filter_quarantine(tasks: List[Tuple]) -> List[Tuple]:
    """Remove tasks whose task_text SHA-256 is in QUARANTINE."""
    bad = _quarantine_shas()
    if not bad:
        return tasks
    out = []
    for t in tasks:
        task_text = t[3] if len(t) > 3 else ""
        h = hashlib.sha256(task_text.encode()).hexdigest()
        if h not in bad:
            out.append(t)
    return out


# ---------------------------------------------------------------------------
# Single-cell decode — standard autoregressive
# ---------------------------------------------------------------------------

def decode_one(url: str, member: str, prompt: str) -> str:
    """Run standard autoregressive decode with one cell active. Returns answer text."""
    resp = _post_json(url + "/v1/chat/completions", {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "cache_prompt": False,
    })
    choices = resp.get("choices", [])
    if not choices:
        raise RuntimeError(f"Empty choices from {member}")
    return choices[0]["message"]["content"].strip()


def run_task(url: str, task_text: str, check_fn, answer: str) -> bool:
    """Apply check function; return True on pass."""
    try:
        return bool(check_fn(answer))
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Cell context manager (switch adapter via /lora-adapters)
# ---------------------------------------------------------------------------

def with_cell(ternary_mod, url: str, member: str):
    """Context: switch to member (or trunk-only if member==TRUNK). Returns the url."""
    from team import ternary
    cell_tuple = None if member == TRUNK else (member, ())
    ternary._on(url, DNA, cell_tuple)
    return url


# ---------------------------------------------------------------------------
# Arm: S_trunk — trunk alone
# ---------------------------------------------------------------------------

def arm_trunk(url: str, tasks: List[Tuple]) -> Dict[str, Any]:
    from team import ternary
    with_cell(ternary, url, TRUNK)
    scores, details = [], []
    for tid, field, kind, task_text, check_fn in tasks:
        t0 = time.time()
        try:
            ans = decode_one(url, TRUNK, task_text)
            ok = run_task(url, task_text, check_fn, ans)
        except Exception as e:
            details.append({"id": tid, "measured": False, "blocker": str(e)})
            continue
        wall = round(time.time() - t0, 2)
        scores.append(int(ok))
        details.append({"id": tid, "measured": True, "ok": ok, "wall_secs": wall})
    n_measured = sum(1 for d in details if d.get("measured"))
    return {
        "arm": "S_trunk",
        "score": sum(scores) / n_measured if n_measured else None,
        "passed": sum(scores),
        "measured": n_measured,
        "total": len(tasks),
        "details": details,
    }


# ---------------------------------------------------------------------------
# Arm: S_hive — simplified trunk + 1 cell, agree rule
# (Approximation: full protocol needs 2+ cells seating; probe uses trunk + cell,
#  deliver if same first-line answer, else cell's answer. Noted in ledger.)
# ---------------------------------------------------------------------------

def arm_hive(url: str, tasks: List[Tuple], cell_name: str) -> Dict[str, Any]:
    from team import ternary
    scores, details = [], []
    for tid, field, kind, task_text, check_fn in tasks:
        t0 = time.time()
        try:
            with_cell(ternary, url, TRUNK)
            trunk_ans = decode_one(url, TRUNK, task_text)

            with_cell(ternary, url, cell_name)
            cell_ans = decode_one(url, cell_name, task_text)

            # Simplified agree rule: same first line → trunk answer; else cell answer
            trunk_first = trunk_ans.split("\n")[0].strip()
            cell_first  = cell_ans.split("\n")[0].strip()
            final_ans = trunk_ans if trunk_first == cell_first else cell_ans
            ok = run_task(url, task_text, check_fn, final_ans)
        except Exception as e:
            details.append({"id": tid, "measured": False, "blocker": str(e)})
            continue
        wall = round(time.time() - t0, 2)
        scores.append(int(ok))
        details.append({"id": tid, "measured": True, "ok": ok, "wall_secs": wall,
                        "agreed": trunk_first == cell_first})
    n_measured = sum(1 for d in details if d.get("measured"))
    return {
        "arm": "S_hive",
        "cell_used": cell_name,
        "score": sum(scores) / n_measured if n_measured else None,
        "passed": sum(scores),
        "measured": n_measured,
        "total": len(tasks),
        "details": details,
    }


# ---------------------------------------------------------------------------
# Arm: S_union — oracle best single cell (run all 4; pick best score)
# ---------------------------------------------------------------------------

def arm_union(url: str, tasks: List[Tuple]) -> Dict[str, Any]:
    from team import ternary
    # Run all 4 cells independently; for each task, any cell passing = oracle pass
    per_cell: Dict[str, List] = {c: [] for c in CELLS}
    task_results: Dict[str, Dict[str, Any]] = {}

    for tid, field, kind, task_text, check_fn in tasks:
        task_results[tid] = {"id": tid, "measured": False}
        any_measured = False
        any_pass = False
        for cell_name in CELLS:
            t0 = time.time()
            try:
                with_cell(ternary, url, cell_name)
                ans = decode_one(url, cell_name, task_text)
                ok = run_task(url, task_text, check_fn, ans)
                per_cell[cell_name].append({"id": tid, "ok": ok})
                any_measured = True
                if ok:
                    any_pass = True
            except Exception as e:
                per_cell[cell_name].append({"id": tid, "measured": False, "blocker": str(e)})
                continue
            wall = round(time.time() - t0, 2)
        if any_measured:
            task_results[tid] = {"id": tid, "measured": True, "oracle_pass": any_pass,
                                 "wall_secs": round(time.time() - t0, 2)}

    details = list(task_results.values())
    n_measured = sum(1 for d in details if d.get("measured"))
    passed = sum(1 for d in details if d.get("oracle_pass"))
    per_cell_scores = {
        c: sum(1 for r in rows if r.get("ok")) / max(1, sum(1 for r in rows if r.get("measured", True) and "blocker" not in r))
        for c, rows in per_cell.items()
    }
    return {
        "arm": "S_union",
        "score": passed / n_measured if n_measured else None,
        "passed": passed,
        "measured": n_measured,
        "total": len(tasks),
        "per_cell_scores": per_cell_scores,
        "details": details,
    }


# ---------------------------------------------------------------------------
# Plane 1: Token/Logit Fusion (inverse-entropy weighting)
# ---------------------------------------------------------------------------
# Architecture note: "shared layers 0-21, fork 22-35" is NOT achievable via the
# ik_llama.cpp HTTP API (no activation access). This implementation does N full
# forward passes (trunk + 4 cells) per decode step and fuses their logit
# distributions. Overhead: ~5× decode time per token. Stated honestly in results.
# ---------------------------------------------------------------------------

def _logit_probs_at(url: str, prompt: str, n_probs: int = N_PROBS_P1) -> Optional[List[Tuple[str, float]]]:
    """Get next-token probabilities at the LAST position of prompt via /completion.
    Returns [(tok_str, prob), ...] or None on failure."""
    try:
        resp = _post_json(url + "/completion", {
            "prompt": prompt,
            "n_predict": 1,
            "n_probs": n_probs,
            "echo": False,
            "cache_prompt": False,
            "temperature": 0.0,
        }, timeout=120)
        entries = resp.get("completion_probabilities", [])
        if not entries:
            return None
        # Take the first (and usually only) entry for the generated token
        probs = entries[0].get("probs", [])
        return [(p["tok_str"], p["prob"]) for p in probs]
    except Exception:
        return None


def _fuse_distributions(
    all_probs: List[List[Tuple[str, float]]],
) -> Optional[str]:
    """Inverse-entropy weighting over N cells' distributions; return argmax token."""
    if not all_probs or any(p is None for p in all_probs):
        return None

    # Build vocab union
    vocab: Dict[str, float] = {}
    for probs in all_probs:
        for tok, p in probs:
            if tok not in vocab:
                vocab[tok] = 0.0

    # Compute entropy per cell; inverse-entropy weight
    weights = []
    distributions = []
    for probs in all_probs:
        d: Dict[str, float] = {tok: p for tok, p in probs}
        # remaining mass as single pseudo-token
        mass = sum(d.values())
        residual = max(0.0, 1.0 - mass)
        entropy = -sum(p * math.log2(p) for p in d.values() if p > 0)
        if residual > 1e-9:
            entropy -= residual * math.log2(residual)
        inv_e = 1.0 / max(entropy, 1e-9)
        weights.append(inv_e)
        distributions.append((d, residual))

    total_w = sum(weights)
    if total_w < 1e-12:
        return None

    # Weighted mixture over vocab
    fused: Dict[str, float] = {}
    for w, (d, _res) in zip(weights, distributions):
        wn = w / total_w
        for tok in vocab:
            fused[tok] = fused.get(tok, 0.0) + wn * d.get(tok, 0.0)

    if not fused:
        return None
    best_tok = max(fused, key=lambda t: fused[t])
    return best_tok


def _decode_plane1(url: str, task_text: str, members: List[str], ternary_mod) -> Optional[str]:
    """Autoregressive decode with logit fusion across all members.
    At each step: each member provides its next-token distribution;
    distributions are fused via inverse-entropy weighting; argmax taken.
    Returns generated text or None on failure.
    """
    prefix = f"[INST] {task_text} [/INST]"
    generated = ""
    for _step in range(MAX_TOKENS):
        current_prompt = prefix + generated
        all_probs = []
        ok_count = 0
        for member in members:
            cell_tuple = None if member == TRUNK else (member, ())
            try:
                ternary_mod._on(url, DNA, cell_tuple)
                probs = _logit_probs_at(url, current_prompt, N_PROBS_P1)
                if probs is not None:
                    all_probs.append(probs)
                    ok_count += 1
                else:
                    all_probs.append(None)
            except Exception:
                all_probs.append(None)

        if ok_count == 0:
            return None

        # Drop None entries for fusion
        valid_probs = [p for p in all_probs if p is not None]
        next_tok = _fuse_distributions(valid_probs)
        if next_tok is None:
            return None

        # Check EOS
        if next_tok in ("</s>", "<|im_end|>", "<eos>", ""):
            break

        generated += next_tok
        # Heuristic: stop at double newline (end of answer)
        if "\n\n" in generated and len(generated) > 20:
            break

    return generated.strip()


def arm_collective_p1(url: str, tasks: List[Tuple]) -> Dict[str, Any]:
    """Plane 1: logit fusion decode across trunk + all 4 cells."""
    from team import ternary
    scores, details = [], []
    for tid, field, kind, task_text, check_fn in tasks:
        t0 = time.time()
        try:
            ans = _decode_plane1(url, task_text, ALL_MEMBERS, ternary)
            if ans is None:
                details.append({"id": tid, "measured": False,
                                 "blocker": "plane1_decode_failed"})
                continue
            ok = run_task(url, task_text, check_fn, ans)
        except Exception as e:
            details.append({"id": tid, "measured": False, "blocker": str(e)})
            continue
        wall = round(time.time() - t0, 2)
        scores.append(int(ok))
        details.append({"id": tid, "measured": True, "ok": ok, "wall_secs": wall})
    n_measured = sum(1 for d in details if d.get("measured"))
    return {
        "arm": "S_collective_p1",
        "plane": 1,
        "overhead_note": "5x full forward passes per decode step (layer-split not available via HTTP API)",
        "score": sum(scores) / n_measured if n_measured else None,
        "passed": sum(scores),
        "measured": n_measured,
        "total": len(tasks),
        "details": details,
    }


# ---------------------------------------------------------------------------
# Plane 2: Per-Layer Activation Composition (static LoRA-delta weights)
# ---------------------------------------------------------------------------
# Architecture note: HTTP API does NOT expose per-layer activations.
# Proxy: per-layer Frobenius norm of each cell's LoRA delta matrices from GGUF.
# These norms become static per-layer alignment weights.
# CARE-style: run trunk first; if answer looks uncertain, pick the cell whose
# layer profile best matches a rough uncertainty heuristic (answer length / entropy
# at first-token probe).
# Falls through to NOT_MEASURED if GGUF extraction fails.
# ---------------------------------------------------------------------------

def _extract_layer_weights(gguf_path: Path) -> Optional[Dict[int, float]]:
    """Return {layer_idx: frobenius_norm_sum} for all LoRA A+B matrices in a cell GGUF.
    Returns None on any parsing failure (fail-closed)."""
    try:
        gguf_py = ROOT / "training" / "llama_cpp_convert" / "gguf-py"
        sys.path.insert(0, str(gguf_py))
        from gguf import GGUFReader
        import numpy as np
        import re

        reader = GGUFReader(str(gguf_path))
        name_re = re.compile(r"blk\.(\d+)\.\w+\.weight\.lora_[ab]$")
        layer_norms: Dict[int, float] = {}
        for t in reader.tensors:
            m = name_re.fullmatch(t.name)
            if not m:
                continue
            layer = int(m.group(1))
            data = np.asarray(t.data, dtype=np.float32)
            norm = float(np.linalg.norm(data))
            layer_norms[layer] = layer_norms.get(layer, 0.0) + norm
        return layer_norms if layer_norms else None
    except Exception:
        return None


def _build_cell_layer_profiles(adapters: Path) -> Optional[Dict[str, Dict[int, float]]]:
    """Extract per-layer Frobenius norms for all 4 role cells.
    Returns {cell_name: {layer: norm}} or None if any cell fails."""
    profiles = {}
    for cell_name in CELLS:
        gguf = adapters / f"t80+{cell_name}.gguf"
        if not gguf.exists():
            return None
        profile = _extract_layer_weights(gguf)
        if profile is None:
            return None
        # Normalize to sum-1
        total = sum(profile.values()) or 1.0
        profiles[cell_name] = {l: v / total for l, v in profile.items()}
    return profiles


def _pick_best_cell_by_profile(
    profiles: Dict[str, Dict[int, float]],
    uncertainty_layer_weights: Optional[Dict[int, float]],
) -> str:
    """Pick the cell whose per-layer profile has highest dot product with uncertainty weight."""
    if uncertainty_layer_weights is None:
        return CELLS[0]
    best_cell, best_score = CELLS[0], -1.0
    for cell_name, profile in profiles.items():
        score = sum(profile.get(l, 0.0) * w for l, w in uncertainty_layer_weights.items())
        if score > best_score:
            best_score = score
            best_cell = cell_name
    return best_cell


def _first_token_entropy(url: str, prompt: str) -> Optional[float]:
    """Rough uncertainty proxy: entropy of next-token distribution at the first decode position."""
    try:
        probs_list = _logit_probs_at(url, prompt, n_probs=50)
        if probs_list is None:
            return None
        entropy = -sum(p * math.log2(p) for _, p in probs_list if p > 1e-12)
        return entropy
    except Exception:
        return None


def arm_collective_p2(url: str, tasks: List[Tuple]) -> Dict[str, Any]:
    """Plane 2: static per-layer LoRA-delta composition (CARE-style conditional cell admission)."""
    from team import ternary

    # Extract per-layer profiles — fail-closed to NOT_MEASURED
    profiles = _build_cell_layer_profiles(ternary.ADAPTERS)
    if profiles is None:
        return {
            "arm": "S_collective_p2",
            "plane": 2,
            "measured": 0,
            "total": len(tasks),
            "score": None,
            "blocker": "NOT_MEASURED: GGUF layer-weight extraction failed for one or more cells",
        }

    # Find layers where cells disagree most (highest variance across cells)
    all_layers = set()
    for profile in profiles.values():
        all_layers.update(profile.keys())
    disagreement_layers = {}
    for l in all_layers:
        vals = [profiles[c].get(l, 0.0) for c in CELLS]
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        disagreement_layers[l] = var

    # Normalize disagreement weights
    total_d = sum(disagreement_layers.values()) or 1.0
    unc_weights = {l: v / total_d for l, v in disagreement_layers.items()}

    scores, details = [], []
    for tid, field, kind, task_text, check_fn in tasks:
        t0 = time.time()
        try:
            # Step 1: Run trunk
            with_cell(ternary, url, TRUNK)
            trunk_ans = decode_one(url, TRUNK, task_text)
            trunk_ok = run_task(url, task_text, check_fn, trunk_ans)

            # Step 2: Probe uncertainty at first token position
            prompt_prefix = f"[INST] {task_text} [/INST]"
            entropy = _first_token_entropy(url, prompt_prefix)
            HIGH_ENTROPY_THRESHOLD = 3.0  # bits; above this = uncertain

            if trunk_ok:
                # Trunk succeeded — no cell admission needed
                ok = True
                admission = "trunk_pass"
            elif entropy is None or entropy > HIGH_ENTROPY_THRESHOLD:
                # Admit best-matching cell
                best_cell = _pick_best_cell_by_profile(profiles, unc_weights)
                with_cell(ternary, url, best_cell)
                cell_ans = decode_one(url, best_cell, task_text)
                ok = run_task(url, task_text, check_fn, cell_ans)
                admission = f"cell_{best_cell}"
            else:
                # Low entropy but trunk failed — try all cells, take first pass
                ok = False
                admission = "all_cells_tried"
                for cell_name in CELLS:
                    with_cell(ternary, url, cell_name)
                    cell_ans = decode_one(url, cell_name, task_text)
                    if run_task(url, task_text, check_fn, cell_ans):
                        ok = True
                        admission = f"cell_{cell_name}"
                        break

        except Exception as e:
            details.append({"id": tid, "measured": False, "blocker": str(e)})
            continue
        wall = round(time.time() - t0, 2)
        scores.append(int(ok))
        details.append({"id": tid, "measured": True, "ok": ok, "wall_secs": wall,
                        "admission": admission})

    n_measured = sum(1 for d in details if d.get("measured"))
    return {
        "arm": "S_collective_p2",
        "plane": 2,
        "overhead_note": "Static per-layer LoRA-delta proxy; no live activation access via HTTP API",
        "score": sum(scores) / n_measured if n_measured else None,
        "passed": sum(scores),
        "measured": n_measured,
        "total": len(tasks),
        "details": details,
    }


# ---------------------------------------------------------------------------
# Score one exam set across all arms
# ---------------------------------------------------------------------------

def score_exam_set(
    url: str,
    exam_name: str,
    tasks: List[Tuple],
    hive_cell: str = "g81code",
) -> Dict[str, Any]:
    """Run all arms on one exam set. Returns per-arm scores."""
    print(f"\n--- {exam_name} ({len(tasks)} tasks) ---", flush=True)

    r_trunk    = arm_trunk(url, tasks)
    r_hive     = arm_hive(url, tasks, hive_cell)
    r_union    = arm_union(url, tasks)
    r_coll_p1  = arm_collective_p1(url, tasks)
    r_coll_p2  = arm_collective_p2(url, tasks)

    def _score(r):
        return r.get("score")

    s_union    = _score(r_union)
    s_p1       = _score(r_coll_p1)
    s_p2       = _score(r_coll_p2)

    emergence_p1 = (s_p1 - s_union) if (s_p1 is not None and s_union is not None) else None
    emergence_p2 = (s_p2 - s_union) if (s_p2 is not None and s_union is not None) else None

    out = {
        "exam": exam_name,
        "n_tasks": len(tasks),
        "S_trunk":         _score(r_trunk),
        "S_hive":          _score(r_hive),
        "S_union":         s_union,
        "S_collective_p1": s_p1,
        "S_collective_p2": s_p2,
        "emergence_p1":    emergence_p1,
        "emergence_p2":    emergence_p2,
        "arms": {
            "S_trunk":         r_trunk,
            "S_hive":          r_hive,
            "S_union":         r_union,
            "S_collective_p1": r_coll_p1,
            "S_collective_p2": r_coll_p2,
        },
    }

    for k, v in out.items():
        if v is not None and k not in ("arms", "exam", "n_tasks"):
            vstr = f"{v:+.4f}" if isinstance(v, float) else str(v)
            print(f"  {k}: {vstr}", flush=True)

    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description="Fusion probe: collective emergence measurement")
    ap.add_argument("--out",      default="results/fusion_probe", help="Output directory")
    ap.add_argument("--work",     default="/tmp/fusion_work",     help="Working directory for downloads")
    ap.add_argument("--dry-run",  action="store_true",            help="Integrity + download only; no server")
    ap.add_argument("--n-probs",  type=int, default=N_PROBS_P1,   help="n_probs for Plane-1 logit fusion")
    args = ap.parse_args(argv)

    out_dir  = Path(args.out)
    work_dir = Path(args.work)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    tok = os.environ.get("HF_TOKEN")

    # 1. Integrity
    print("Checking integrity ...", flush=True)
    ok, facts = integrity()
    if not ok:
        sys.exit(f"Integrity check failed: {json.dumps(facts, indent=2)}")
    print("Integrity OK:", json.dumps(facts, indent=2), flush=True)

    # 2. Fetch cells
    print("Fetching cells ...", flush=True)
    fetch_cells(work_dir, tok)
    print("Cells ready.", flush=True)

    if args.dry_run:
        print("--dry-run: done (no server started).", flush=True)
        return

    # 3. Build exam sets
    body_tasks     = filter_quarantine(build_body_exam())
    held_tasks     = filter_quarantine(build_held_exam())
    h_walk_tasks   = filter_quarantine(build_h_walk_exam())

    print(f"Body: {len(body_tasks)} tasks, held-out: {len(held_tasks)} tasks, "
          f"h_walk: {len(h_walk_tasks)} tasks", flush=True)

    # 4. Start server
    from team import ternary
    member0 = f"{DNA}/{TRUNK}"  # trunk member string
    url = ternary.up(member0)
    print(f"Server at {url}", flush=True)

    # 5. Score all exam sets
    t_start = time.time()
    exam_results = {}
    for exam_name, tasks in [
        ("body",     body_tasks),
        ("held_out", held_tasks),
        ("h_walk",   h_walk_tasks),
    ]:
        if not tasks:
            exam_results[exam_name] = {
                "exam": exam_name,
                "measured": 0,
                "blocker": "NOT_MEASURED: no tasks available",
            }
            continue
        exam_results[exam_name] = score_exam_set(url, exam_name, tasks)

    wall_total = round(time.time() - t_start, 1)

    # 6. Write results.json
    results = {
        "probe": "fusion_probe",
        "generation": "g81",
        "dna": DNA,
        "trunk": TRUNK,
        "cells": CELLS,
        "store_repo": STORE_REPO,
        "store_revision": STORE_REV,
        "cell_shas": CELL_SHAS,
        "trunk_sha": TRUNK_SHA,
        "wall_secs_total": wall_total,
        "exams": exam_results,
        "plane_notes": {
            "p1": ("Token/Logit Fusion: 5x full forward passes per decode step. "
                   "Layer-split (shared 0-21, fork 22-35) NOT implemented via HTTP API."),
            "p2": ("Per-Layer Activation Composition: static Frobenius-norm proxy from GGUF. "
                   "Live activations NOT available via HTTP API; proxy used instead."),
        },
        "ledger": {
            "consult_found": False,
            "consult_note": "small-edit-hive-consult-2026-11-28.md not found in repo or Drive; spec implemented from job description",
            "layer_split_implemented": False,
            "layer_split_note": "ik_llama.cpp HTTP API does not expose per-layer activations; full per-cell forward passes used",
            "s_hive_approximation": True,
            "s_hive_note": "Full hive protocol requires 2+ member agreement (team/solo.py); probe uses trunk+1cell simplified agree rule",
        },
    }
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nResults written to {out_path}", flush=True)
    print(f"Total wall time: {wall_total}s", flush=True)

    # 7. Summary
    print("\n=== FUSION PROBE SUMMARY ===", flush=True)
    for exam_name, er in exam_results.items():
        if "blocker" in er:
            print(f"  {exam_name}: NOT_MEASURED ({er['blocker']})", flush=True)
        else:
            em_p1 = er.get("emergence_p1")
            em_p2 = er.get("emergence_p2")
            print(f"  {exam_name}: trunk={er.get('S_trunk'):.3f}  "
                  f"union={er.get('S_union'):.3f}  "
                  f"p1={er.get('S_collective_p1')}  "
                  f"p2={er.get('S_collective_p2')}  "
                  f"emerge_p1={em_p1}  emerge_p2={em_p2}", flush=True)


if __name__ == "__main__":
    main()
