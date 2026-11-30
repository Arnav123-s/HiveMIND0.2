"""Controls 1 and 2 for the JSD clone check: self-pair and positive control.

Loads the backbone once to run both controls efficiently, then exits:

  Control 1 — Self-pair (g81code vs itself):
    Every JSD value across all 20 prompts must be exactly 0.0 bits.
    Non-zero means the pipeline is non-deterministic or has a bug.

  Control 2 — Positive control (g81trunk vs g81code):
    g81trunk is a known-distinct fifth subject (the joined generation trunk,
    not a role cell).  Its JSD against g81code must be far above the
    0.0001-bit clone floor; at or below the floor voids the run.

Both controls use the identical load path as the main script: same
fetch_inputs helpers, read_adapter, activate_cell, encode_prompt,
answer_logits, pair_token_metrics.  Only the cell names differ.

Usage (run after the main jsd_clone_check.py pass):
    python scripts/ctrl_model_controls.py [--out DIR] [--cache-dir DIR]

Writes:
    <out>/ctrl_self_pair.json
    <out>/ctrl_positive.json
"""
import argparse
import fcntl
import json
import math
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SELF_PAIR_CELL       = "g81code"   # any role cell works; code is representative
POSITIVE_CELL        = "g81trunk"  # the joined generation trunk — a known-distinct fifth subject
CLONE_THRESHOLD_BITS = 1e-4        # same floor as the main script


def _write(path, obj):
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(obj, indent=2) + "\n")
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def run(args):
    sp_path  = args.out / "ctrl_self_pair.json"
    pos_path = args.out / "ctrl_positive.json"

    sp = {
        "status": "NOT MEASURED", "blocker": "startup",
        "control": "self_pair", "subject_cell": SELF_PAIR_CELL,
        "token_count": None, "nonzero_count": None, "max_deviation_bits": None,
    }
    pos = {
        "status": "NOT MEASURED", "blocker": "startup",
        "control": "positive", "positive_cell": POSITIVE_CELL,
        "reference_cell": SELF_PAIR_CELL, "threshold_bits": CLONE_THRESHOLD_BITS,
        "token_count": None, "median_jsd_bits": None,
        "p90_jsd_bits": None, "argmax_disagreement_rate": None,
    }
    _write(sp_path, sp)
    _write(pos_path, pos)

    def stage(name):
        for rec, path_ in ((sp, sp_path), (pos, pos_path)):
            if rec["status"] == "NOT MEASURED":
                rec["blocker"] = f"interrupted during {name}"
        _write(sp_path, sp)
        _write(pos_path, pos)

    try:
        from scripts.jsd_clone_check import (
            build_prompts, load_backbone, read_adapter, activate_cell,
            encode_prompt, answer_logits, pair_token_metrics,
            STORE, STORE_REVISION,
        )
        from scripts import verify_store
        from training import hf_store
        from huggingface_hub import hf_hub_download

        stage("prompt build")
        prompts = build_prompts()

        stage("backbone load")
        tokenizer, model, adapter = load_backbone()

        # Fetch and SHA-verify SELF_PAIR_CELL and POSITIVE_CELL.
        # Cache hits reuse files already downloaded by the main run.
        checkpoints = {}
        digests = verify_store.expected()
        for cell_name in (SELF_PAIR_CELL, POSITIVE_CELL):
            stage(f"checkpoint fetch and verify for {cell_name}")
            store_path   = hf_store.path_in_store(f"t80.{cell_name}.safetensors")
            expected_sha = digests.get(store_path)
            if not expected_sha:
                raise ValueError(f"no expected SHA-256 for {store_path} in manifests/r1-files.json")
            checkpoint = Path(hf_hub_download(
                repo_id=STORE, revision=STORE_REVISION, repo_type="model",
                filename=store_path, cache_dir=str(args.cache_dir),
                token=os.environ.get("HF_TOKEN"),
            ))
            actual_sha = verify_store.sha(checkpoint)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"SHA-256 mismatch for {store_path}: {actual_sha} != {expected_sha}"
                )
            checkpoints[cell_name] = checkpoint

        stage("adapter load")
        factors = {c: read_adapter(adapter, cp) for c, cp in checkpoints.items()}

        # ── Control 1: self-pair ──────────────────────────────────────────────
        sp["blocker"] = "interrupted during self-pair teacher forcing"
        _write(sp_path, sp)

        sp_bits = []
        for prompt in prompts:
            sp["blocker"] = f"interrupted during self-pair on {prompt['id']}"
            _write(sp_path, sp)
            header, answer = encode_prompt(tokenizer, prompt)
            activate_cell(adapter, factors[SELF_PAIR_CELL])
            logits = answer_logits(model, header, answer)
            bits, _ = pair_token_metrics(logits, logits)   # identical inputs → JSD must be 0
            sp_bits.extend(bits)

        nonzero = [b for b in sp_bits if b != 0.0]
        sp.update(
            token_count=len(sp_bits),
            nonzero_count=len(nonzero),
            max_deviation_bits=max(sp_bits) if sp_bits else 0.0,
        )
        if nonzero:
            raise ValueError(
                f"self-pair returned {len(nonzero)}/{len(sp_bits)} nonzero JSD values; "
                f"max = {max(nonzero):.6e} bits (expected exactly 0)"
            )
        sp.update(status="PASS", blocker=None)
        _write(sp_path, sp)
        print(f"PASS — self-pair: all {len(sp_bits)} positions returned JSD exactly 0.0 bits")

        # ── Control 2: positive control ───────────────────────────────────────
        pos["blocker"] = "interrupted during positive-control teacher forcing"
        _write(pos_path, pos)

        pos_bits, pos_dis = [], []
        for prompt in prompts:
            pos["blocker"] = f"interrupted during positive-control on {prompt['id']}"
            _write(pos_path, pos)
            header, answer = encode_prompt(tokenizer, prompt)
            cell_logits = {}
            for cell in (POSITIVE_CELL, SELF_PAIR_CELL):
                activate_cell(adapter, factors[cell])
                cell_logits[cell] = answer_logits(model, header, answer)
            bits, disagreements = pair_token_metrics(
                cell_logits[POSITIVE_CELL], cell_logits[SELF_PAIR_CELL]
            )
            pos_bits.extend(bits)
            pos_dis.extend(disagreements)

        ordered = sorted(pos_bits)
        p_pos   = (len(ordered) - 1) * 0.90
        lo, hi  = ordered[math.floor(p_pos)], ordered[math.ceil(p_pos)]
        p90     = lo + (hi - lo) * (p_pos - math.floor(p_pos))
        median  = statistics.median(ordered)

        pos.update(
            token_count=len(pos_bits),
            median_jsd_bits=median,
            p90_jsd_bits=p90,
            argmax_disagreement_rate=sum(pos_dis) / len(pos_dis),
        )
        if median <= CLONE_THRESHOLD_BITS:
            raise ValueError(
                f"positive control median = {median:.10g} bits "
                f"(<= floor {CLONE_THRESHOLD_BITS:g} bits): "
                f"{POSITIVE_CELL} vs {SELF_PAIR_CELL} appear identical — pipeline void"
            )
        pos.update(status="PASS", blocker=None)
        _write(pos_path, pos)
        print(
            f"PASS — positive: {POSITIVE_CELL} vs {SELF_PAIR_CELL}: "
            f"median = {median:.10g} bits  p90 = {p90:.10g} bits  "
            f"(above {CLONE_THRESHOLD_BITS:g}-bit floor)"
        )
        return 0

    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        for rec, path_ in ((sp, sp_path), (pos, pos_path)):
            if rec["status"] == "NOT MEASURED":
                raw = rec.get("blocker", "startup")
                rec["blocker"] = f"{raw.removeprefix('interrupted during ')}: {msg}"
                try:
                    _write(path_, rec)
                except Exception:
                    pass
        print(f"FAIL — {msg}", file=sys.stderr)
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",       type=Path,
                        default=ROOT / "runs" / "jsd_clone_check")
    parser.add_argument("--cache-dir", type=Path,
                        default=ROOT / "runs" / "jsd_clone_check_store")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        with (args.out / ".ctrl_model.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return run(args)
    except (ImportError, OSError) as exc:
        print(f"NOT MEASURED — {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
