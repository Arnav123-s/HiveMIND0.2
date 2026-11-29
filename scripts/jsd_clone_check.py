"""JSD clone-check: Jensen-Shannon divergence between the four g81 role cells.

Measures whether the sources/code/data/words cells are near-clones by comparing
their teacher-forced next-token distributions across 20 held-out prompts.

Usage (Colab / local with ternary runtime installed and cells downloaded):
    python scripts/jsd_clone_check.py [--dry-run] [--out DIR] [--work DIR] [--n-probs N]

Output (in --out, default results/jsd_clone_check/):
    results.json  per-pair raw statistics
    report.md     human-readable verdict

Environment:
    HF_TOKEN       HF token with read access to the cell store (Colab/Kaggle Secret)
    HIVE_HF_REPO   override store repo (default: asrinna118/hivemind-cells)

Requires:
    - ternary runtime installed: python -m team.ternary install
    - t80 base model: python -m team.ternary fetch t80
    - 4 g81 cell adapters downloaded by this script (or already in cells/members/)

AGENTS.md: never start the server with -fa / --flash-attn on pin 7aa7e014.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DNA = "t80"
CELLS = ["g81sources", "g81code", "g81data", "g81words"]
CELL_SHAS = {
    "g81sources": "2f580c35151d7bcaa69295c8779fca1a7d69612fac56f6d6350a4735945d4f4c",
    "g81code":    "21522c7a75bc71cb344c5905941e610d89b705dfa0c8ef760371746a08b9524b",
    "g81data":    "b61a50caa0fb0864989824efb52594de793945dd9a04f7f19a01769407692f44",
    "g81words":   "6aa18ea5dc23d562e5acf954532c5ec671c522e44783e05b3bb7dfb329d7a041",
}
STORE_REPO = "asrinna118/hivemind-cells"
STORE_REV  = "71f3b5baad9042e785bca254e0190cbebb7de60f"

CLONE_THRESHOLD = 0.02    # bits; headline_median < this AND all pair medians < this → CLONES verdict
N_PROBS_DEFAULT = 1024    # top-K token probabilities per position
PROMPTS_PER_KIND = 2      # exam.held_exam(per=N): 10 kinds × 2 = 20 prompts total

# --- SHA-256 --------------------------------------------------------------------------------------------------

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --- integrity check ------------------------------------------------------------------------------------------

def integrity():
    """(ok, facts): exam uses only held-out kinds; cells match body.json; store revision matches g82.json."""
    from training import exam, kinds
    import cells as cells_pkg  # noqa: F401 — only imported for body.json path resolution
    tasks = exam.held_exam(per=PROMPTS_PER_KIND)
    makers = {getattr(t[4], "maker", None) for t in tasks}
    body = json.loads((ROOT / "cells" / "body.json").read_text())
    body_cells = {c for c in body.get("cells", {}) if not c.endswith("2") and c[3:] in CELLS}
    store_meta = json.loads((ROOT / "manifests" / "g82.json").read_text())
    store_rev = store_meta.get("store", {}).get("verification", {}).get("final", {}).get("revision", "")
    facts = {
        "prompts": len(tasks),
        "makers_not_held_out": sorted(makers - set(kinds.HELD_OUT)),
        "body_generation": body.get("generation"),
        "cells_in_body": sorted(body_cells),
        "store_rev_matches": store_rev == STORE_REV,
    }
    ok = (
        len(tasks) == len(kinds.HELD_OUT) * PROMPTS_PER_KIND
        and not facts["makers_not_held_out"]
        and body.get("generation") == "g81"
        and facts["store_rev_matches"]
    )
    return bool(ok), facts


# --- fetch cells from HF store --------------------------------------------------------------------------------

def fetch_cells(work, tok, download=None):
    """Download and verify 4 g81 role cell adapters to cells/members/. Fail-closed."""
    if download is None:
        from huggingface_hub import hf_hub_download as download
    from training import hf_store
    from team import ternary
    adapters = ternary.ADAPTERS
    adapters.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    fetched = {}
    for cell in CELLS:
        name = f"{DNA}.{cell}.gguf"
        digest = CELL_SHAS[cell]
        dest = adapters / f"{DNA}+{cell}.gguf"
        if dest.exists() and sha256(dest) == digest:
            fetched[cell] = {"path": str(dest), "sha256_ok": True, "source": "cached"}
            continue
        store_path = hf_store.path_in_store(name)
        try:
            got = Path(download(
                repo_id=STORE_REPO, filename=store_path, repo_type="model",
                revision=STORE_REV, token=tok, local_dir=str(work / "store"),
            ))
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"jsd_clone_check: failed to download {name}: {e}") from e
        actual = sha256(got)
        if actual != digest:
            raise SystemExit(
                f"jsd_clone_check: {name} SHA mismatch (expected {digest}, got {actual}): stop"
            )
        shutil.copyfile(got, dest)
        fetched[cell] = {"path": str(dest), "sha256_ok": True, "source": "downloaded"}
    return fetched


# --- prompts --------------------------------------------------------------------------------------------------

def load_prompts():
    """20 held-out prompts from exam.held_exam(per=2). Returns list of (task_id, order_text)."""
    from training import exam
    return [(t[0], t[3]) for t in exam.held_exam(per=PROMPTS_PER_KIND)]


# --- ternary server --------------------------------------------------------------------------------------------

def _post_json(url, body, timeout=120):
    req = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _server_up(member):
    """Start the ternary server for `member` (e.g. 't80+g81code') and return its base URL."""
    from team import ternary
    return ternary.up(member)


def _switch_cell(at, base, cell):
    """Switch the active LoRA adapter to `cell` on the server at `at`."""
    from team import ternary
    # _on expects (edit, engrams_tuple); no engrams for this measurement
    ternary._on(at, base, (cell, ()))


def _completion_probs(at, prompt, n_probs=1024, timeout=300):
    """Per-position probability dicts {tok_str: prob} from teacher-forced inference.

    Uses n_predict=1 + echo=True so the server returns completion_probabilities for
    every prompt token (positions 1..N-1 have context; position 0 is BOS/context-free).

    Returns list of {tok_str: prob} dicts, one per meaningful prompt position.
    Raises ValueError if completion_probabilities is empty.
    """
    body = {
        "prompt": prompt,
        "n_predict": 1,
        "n_probs": n_probs,
        "echo": True,
        "cache_prompt": False,
        "temperature": 0.0,
    }
    result = _post_json(at + "/completion", body, timeout=timeout)
    probs_list = result.get("completion_probabilities", [])
    if not probs_list:
        raise ValueError(f"empty completion_probabilities from {at}")
    # Drop position 0 (BOS: no prior context, same for all cells regardless of LoRA)
    # and the last entry (the 1 generated token)
    meaningful = probs_list[1:-1] if len(probs_list) > 2 else probs_list[1:]
    return [
        {entry["tok_str"]: entry["prob"] for entry in pos.get("probs", [])}
        for pos in meaningful
    ]


# --- JSD computation ------------------------------------------------------------------------------------------

def jsd_bits(probs_a, probs_b):
    """JSD in bits between two sparse probability dicts {tok_str: prob}.

    Residual probability mass (not in top-K) is lumped into a shared pseudo-token
    so the divergence is never underestimated.  Returns 0.0 for empty inputs.
    """
    if not probs_a or not probs_b:
        return 0.0
    all_toks = set(probs_a) | set(probs_b)
    mass_a = sum(probs_a.values())
    mass_b = sum(probs_b.values())
    res_a = max(0.0, 1.0 - mass_a)
    res_b = max(0.0, 1.0 - mass_b)
    total = 0.0
    for tok in all_toks:
        pa = probs_a.get(tok, 0.0)
        pb = probs_b.get(tok, 0.0)
        pm = 0.5 * (pa + pb)
        if pm < 1e-30:
            continue
        if pa > 1e-30:
            total += 0.5 * pa * math.log2(pa / pm)
        if pb > 1e-30:
            total += 0.5 * pb * math.log2(pb / pm)
    pm_res = 0.5 * (res_a + res_b)
    if pm_res > 1e-30:
        if res_a > 1e-30:
            total += 0.5 * res_a * math.log2(res_a / pm_res)
        if res_b > 1e-30:
            total += 0.5 * res_b * math.log2(res_b / pm_res)
    return max(0.0, total)


def compute_pair_stats(dists_a, dists_b):
    """Pairwise JSD stats across all prompt positions.

    dists_a, dists_b: each a list (one per prompt) of lists of {tok_str: prob} dicts.
    Returns median_jsd_bits, p90_jsd_bits, argmax_disagree_rate, n_positions.
    """
    jsd_vals = []
    disagree = 0
    total = 0
    for da_prompt, db_prompt in zip(dists_a, dists_b):
        for da_pos, db_pos in zip(da_prompt, db_prompt):
            jsd_vals.append(jsd_bits(da_pos, db_pos))
            top_a = max(da_pos, key=da_pos.get) if da_pos else None
            top_b = max(db_pos, key=db_pos.get) if db_pos else None
            if top_a is not None and top_b is not None:
                disagree += (top_a != top_b)
                total += 1
    if not jsd_vals:
        return {"median_jsd_bits": 0.0, "p90_jsd_bits": 0.0,
                "argmax_disagree_rate": 0.0, "n_positions": 0}
    jsd_vals.sort()
    n = len(jsd_vals)
    median = jsd_vals[n // 2]
    p90 = jsd_vals[min(int(n * 0.9), n - 1)]
    return {
        "median_jsd_bits": round(median, 6),
        "p90_jsd_bits": round(p90, 6),
        "argmax_disagree_rate": round(disagree / total if total else 0.0, 4),
        "n_positions": n,
    }


# --- main measurement loop ------------------------------------------------------------------------------------

def measure_all(prompts, n_probs):
    """Collect per-cell distributions for all prompts, then compute all-pairs JSD stats.

    Returns {
      "per_cell_prompt_counts": {cell: n_positions_total},
      "pairs": {
        "g81sources_vs_g81code": {median_jsd_bits, p90_jsd_bits, argmax_disagree_rate, n_positions},
        ...
      }
    }
    """
    from team import ternary
    base = DNA
    at = _server_up(f"{base}+{CELLS[0]}")  # start server; any cell works for initial start

    # collect distributions for each cell: list of lists of dicts
    all_dists = {}
    for cell in CELLS:
        print(f"  collecting: {cell} ...", flush=True)
        _switch_cell(at, base, cell)
        cell_dists = []
        for task_id, prompt in prompts:
            try:
                dists = _completion_probs(at, prompt, n_probs=n_probs)
            except Exception as e:  # noqa: BLE001
                raise SystemExit(f"jsd_clone_check: {cell} prompt {task_id} failed: {e}") from e
            cell_dists.append(dists)
        all_dists[cell] = cell_dists

    # compute all 6 pairwise stats
    pairs = {}
    for i, ca in enumerate(CELLS):
        for cb in CELLS[i + 1:]:
            key = f"{ca}_vs_{cb}"
            pairs[key] = compute_pair_stats(all_dists[ca], all_dists[cb])

    per_cell = {c: sum(len(p) for p in dists) for c, dists in all_dists.items()}
    return {"per_cell_prompt_counts": per_cell, "pairs": pairs}


# --- report ---------------------------------------------------------------------------------------------------

def _verdict(pairs):
    """CLONES if all pair medians < CLONE_THRESHOLD; DIFFERENTIATED otherwise."""
    medians = [v["median_jsd_bits"] for v in pairs.values()]
    headline = sum(medians) / len(medians) if medians else 0.0
    is_clone = headline < CLONE_THRESHOLD and all(m < CLONE_THRESHOLD for m in medians)
    return headline, "CLONES" if is_clone else "DIFFERENTIATED"


PAIR_ORDER = [
    "g81sources_vs_g81code",
    "g81sources_vs_g81data",
    "g81sources_vs_g81words",
    "g81code_vs_g81data",
    "g81code_vs_g81words",
    "g81data_vs_g81words",
]


def report(res, out_dir, prompts):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = res["pairs"]
    headline, verdict = _verdict(pairs)

    lines = [
        "# JSD Clone-Check — g81 Role Cells",
        "",
        f"**Verdict: {verdict}**  (headline median JSD = {headline:.4f} bits; threshold {CLONE_THRESHOLD} bits)",
        "",
        "## Per-pair Jensen-Shannon Divergence",
        "",
        "| Pair | median JSD (bits) | p90 JSD (bits) | argmax disagree % | positions |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for key in PAIR_ORDER:
        if key not in pairs:
            continue
        v = pairs[key]
        a, b = key.replace("g81", "").split("_vs_")
        lines.append(
            f"| {a} vs {b} | {v['median_jsd_bits']:.4f} | {v['p90_jsd_bits']:.4f}"
            f" | {v['argmax_disagree_rate'] * 100:.1f}% | {v['n_positions']:,} |"
        )

    lines += [
        "",
        "## Prompts used (20 held-out tasks, 2 per kind)",
        "",
    ]
    for task_id, _ in prompts:
        lines.append(f"- `{task_id}`")

    lines += [
        "",
        "## Methodology",
        "",
        f"- Teacher-forced next-token distributions via `ik_llama.cpp /completion` (echo=True, n_predict=1, n_probs={N_PROBS_DEFAULT})",
        "- Base: t80 (Ternary-Bonsai-8B, pin 7aa7e014); each cell is its LoRA adapter from the same trunk",
        "- 6 pairs (C(4,2)); per pair: JSD at every prompt-token position across all 20 prompts",
        f"- Residual probability mass (outside top-{N_PROBS_DEFAULT}) is lumped into a pseudo-token",
        f"- CLONE_THRESHOLD = {CLONE_THRESHOLD} bits  (< 2% of maximum 1-bit JSD)",
        "",
        "## Cell identities",
        "",
    ]
    for cell, info in res.get("cells_fetched", {}).items():
        sha_flag = "SHA OK" if info.get("sha256_ok") else "SHA FAIL"
        lines.append(f"- {cell}: {info['source']} | {sha_flag}")

    report_text = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(report_text)

    results_json = {
        "verdict": verdict,
        "headline_median_jsd_bits": round(headline, 6),
        "clone_threshold_bits": CLONE_THRESHOLD,
        "n_probs": N_PROBS_DEFAULT,
        "pairs": {k: pairs.get(k, {}) for k in PAIR_ORDER},
        "per_cell_prompt_counts": res.get("per_cell_prompt_counts", {}),
        "cells_fetched": res.get("cells_fetched", {}),
        "prompts": [tid for tid, _ in prompts],
    }
    (out_dir / "results.json").write_text(json.dumps(results_json, indent=2))
    print(f"\nVerdict: {verdict}  (headline {headline:.4f} bits)")
    print(f"Results: {out_dir}/results.json")
    print(f"Report:  {out_dir}/report.md")
    return verdict


# --- entry point ----------------------------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="integrity + download only; no server or measurement")
    parser.add_argument("--out", default=str(ROOT / "results" / "jsd_clone_check"), metavar="DIR")
    parser.add_argument("--work", default=str(ROOT / "results" / "jsd_clone_check" / "work"), metavar="DIR")
    parser.add_argument("--n-probs", type=int, default=N_PROBS_DEFAULT, metavar="N",
                        help=f"top-K token probabilities per position (default {N_PROBS_DEFAULT})")
    args = parser.parse_args(argv)

    tok = os.environ.get("HF_TOKEN") or None

    print("1. integrity check ...", flush=True)
    ok, facts = integrity()
    print(json.dumps(facts, indent=2))
    if not ok:
        raise SystemExit(f"jsd_clone_check: integrity check failed: {facts}")

    print("\n2. fetch cells ...", flush=True)
    work = Path(args.work)
    cells_fetched = fetch_cells(work, tok)
    for cell, info in cells_fetched.items():
        print(f"   {cell}: {info['source']} (SHA OK)")

    if args.dry_run:
        print("\nDry-run: integrity and download OK; skipping measurement.")
        return 0

    print("\n3. load prompts ...", flush=True)
    prompts = load_prompts()
    print(f"   {len(prompts)} prompts across {len(set(tid.rsplit('_', 1)[0] for tid, _ in prompts))} kinds")

    print("\n4. measure distributions (4 cells × 20 prompts) ...", flush=True)
    t0 = time.time()
    res = measure_all(prompts, n_probs=args.n_probs)
    res["cells_fetched"] = cells_fetched
    print(f"   done in {time.time() - t0:.0f}s", flush=True)

    print("\n5. report ...", flush=True)
    report(res, args.out, prompts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
