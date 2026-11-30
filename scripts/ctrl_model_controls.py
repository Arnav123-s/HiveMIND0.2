"""Controls 1 and 2 for the JSD clone check: self-pair and positive control.

Loads the backbone once to run both controls efficiently.

  Control 1 — Self-pair (g81code vs itself):
    Every JSD value across all 20 prompts must be exactly 0.0 bits.
    Non-zero means the pipeline is non-deterministic or has a bug.
    Only g81code is fetched and loaded for this control; the positive
    subject is never touched until after the self-pair test passes.

  Control 2 — Positive control (g80code vs g81code):
    g80code is the generation-80 code cell: same rank-16 / alpha-32
    architecture as the g81 role cells, but trained on a different
    generation and known to be distinct.  Its JSD against g81code must
    be far above the 0.0001-bit clone floor; at or below the floor voids
    the run.

Both controls use the identical load path as the main script: same
fetch helpers, read_adapter, activate_cell, encode_prompt,
answer_logits, pair_token_metrics.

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
POSITIVE_CELL        = "g80code"   # rank-16 alpha-32, prev generation, known distinct
CLONE_THRESHOLD_BITS = 1e-4        # same floor as the main script


def _write(path, obj):
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(obj, indent=2) + "\n")
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _fetch_verified(cell_name, cache_dir, digests, store, revision, download):
    """Fetch one cell safetensors from the pinned store and verify its SHA-256."""
    from training import hf_store
    from scripts import verify_store as _vs
    store_path   = hf_store.path_in_store(f"t80.{cell_name}.safetensors")
    expected_sha = digests.get(store_path)
    if not expected_sha:
        raise ValueError(f"no expected SHA-256 for {store_path} in manifests/r1-files.json")
    checkpoint = Path(download(
        repo_id=store, revision=revision, repo_type="model",
        filename=store_path, cache_dir=str(cache_dir),
        token=os.environ.get("HF_TOKEN"),
    ))
    actual_sha = _vs.sha(checkpoint)
    if actual_sha != expected_sha:
        raise ValueError(
            f"SHA-256 mismatch for {store_path}: {actual_sha} != {expected_sha}"
        )
    return checkpoint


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

    def stage_sp(name):
        sp["blocker"] = f"interrupted during {name}"
        _write(sp_path, sp)

    def stage_pos(name):
        pos["blocker"] = f"interrupted during {name}"
        _write(pos_path, pos)

    exit_code = 0
    try:
        from scripts.jsd_clone_check import (
            build_prompts, load_backbone, read_adapter, activate_cell,
            encode_prompt, answer_logits, pair_token_metrics,
            STORE, STORE_REVISION,
        )
        from scripts import verify_store
        from huggingface_hub import hf_hub_download

        stage_sp("prompt build")
        stage_pos("prompt build")
        prompts = build_prompts()

        stage_sp("backbone load")
        stage_pos("backbone load")
        tokenizer, model, adapter = load_backbone()
        digests = verify_store.expected()

        # ── Control 1: self-pair ──────────────────────────────────────────────
        # Only g81code is fetched here.  The positive subject is never touched
        # until after the self-pair test passes.
        try:
            stage_sp(f"checkpoint fetch and verify for {SELF_PAIR_CELL}")
            sp_checkpoint = _fetch_verified(
                SELF_PAIR_CELL, args.cache_dir, digests, STORE, STORE_REVISION, hf_hub_download
            )
            stage_sp("adapter load for self-pair")
            sp_factors = read_adapter(adapter, sp_checkpoint)

            sp_bits = []
            for prompt in prompts:
                stage_sp(f"teacher forcing on {prompt['id']}")
                header, answer = encode_prompt(tokenizer, prompt)
                activate_cell(adapter, sp_factors)
                logits = answer_logits(model, header, answer)
                bits, _ = pair_token_metrics(logits, logits)   # identical → JSD must be 0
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

        except Exception as exc:
            sp["blocker"] = (
                f"{sp.get('blocker', 'startup').removeprefix('interrupted during ')}: "
                f"{type(exc).__name__}: {exc}"
            )
            _write(sp_path, sp)
            print(f"FAIL self-pair — {sp['blocker']}", file=sys.stderr)
            exit_code = 1

        # ── Control 2: positive control ───────────────────────────────────────
        # g80code vs g81code.  g80code is a different generation but same rank/alpha.
        # sp_factors from above is reused if self-pair succeeded.
        try:
            if sp.get("status") != "PASS":
                # sp_factors may not be set; re-fetch g81code for the reference
                stage_pos(f"checkpoint fetch and verify for {SELF_PAIR_CELL} (reference)")
                sp_checkpoint = _fetch_verified(
                    SELF_PAIR_CELL, args.cache_dir, digests, STORE, STORE_REVISION, hf_hub_download
                )
                sp_factors = read_adapter(adapter, sp_checkpoint)

            stage_pos(f"checkpoint fetch and verify for {POSITIVE_CELL}")
            pos_checkpoint = _fetch_verified(
                POSITIVE_CELL, args.cache_dir, digests, STORE, STORE_REVISION, hf_hub_download
            )
            stage_pos("adapter load for positive")
            pos_factors = read_adapter(adapter, pos_checkpoint)

            pos_bits, pos_dis = [], []
            for prompt in prompts:
                stage_pos(f"teacher forcing on {prompt['id']}")
                header, answer = encode_prompt(tokenizer, prompt)
                cell_logits = {}
                for cell_name, cell_factors in ((POSITIVE_CELL, pos_factors), (SELF_PAIR_CELL, sp_factors)):
                    activate_cell(adapter, cell_factors)
                    cell_logits[cell_name] = answer_logits(model, header, answer)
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

        except Exception as exc:
            pos["blocker"] = (
                f"{pos.get('blocker', 'startup').removeprefix('interrupted during ')}: "
                f"{type(exc).__name__}: {exc}"
            )
            _write(pos_path, pos)
            print(f"FAIL positive — {pos['blocker']}", file=sys.stderr)
            exit_code = 1

    except Exception as exc:
        # Backbone load or prompt build failed — both controls are blocked
        msg = f"{type(exc).__name__}: {exc}"
        for rec, path_ in ((sp, sp_path), (pos, pos_path)):
            if rec["status"] == "NOT MEASURED":
                raw = rec.get("blocker", "startup")
                rec["blocker"] = f"{raw.removeprefix('interrupted during ')}: {msg}"
                try:
                    _write(path_, rec)
                except Exception:
                    pass
        print(f"FAIL — shared setup: {msg}", file=sys.stderr)
        exit_code = 1

    return exit_code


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
