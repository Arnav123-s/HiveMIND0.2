"""Controls 1 and 2 for the JSD clone check: self-pair and positive control.

Loads the backbone once to run both controls efficiently.

  Control 1 — Self-pair (g81code vs itself):
    Every JSD value across all 20 prompts must be at or below 1e-12 bits
    (float64 rounding noise ceiling).  Above that is a pipeline bug.
    Only g81code is fetched and loaded for this control; the positive
    subject is never touched until after the self-pair test passes.

  Control 2 — Positive control (bare base model vs g81code):
    The backbone is run with all lora_B weights zeroed (null factors),
    so delta_W = 0 and the model behaves as pure ternary base.  Its
    JSD against g81code must meet: median >= 1e-3 bits (10x clone
    floor) OR p90 >= 0.05 bits.  Failing both voids the run.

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

SELF_PAIR_CELL           = "g81code"          # any role cell works; code is representative
POSITIVE_LABEL           = "base_no_adapter"  # bare backbone: lora_B zeroed, same load path
CLONE_THRESHOLD_BITS     = 1e-4               # same floor as the main script
SELF_PAIR_TOLERANCE_BITS = 1e-12              # float64 rounding noise ceiling; above is a bug
POSITIVE_THRESHOLD_BITS  = CLONE_THRESHOLD_BITS * 10  # 1e-3 bits: 10x clone floor
POSITIVE_P90_THRESHOLD   = 0.05               # bits: p90 bar for detecting a real difference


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
        "control": "positive", "positive_subject": POSITIVE_LABEL,
        "reference_cell": SELF_PAIR_CELL,
        "pass_bar": (f"median >= {POSITIVE_THRESHOLD_BITS:g} bits "
                     f"OR p90 >= {POSITIVE_P90_THRESHOLD:g} bits"),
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

            exceeding = [b for b in sp_bits if b > SELF_PAIR_TOLERANCE_BITS]
            sp.update(
                token_count=len(sp_bits),
                exceeding_count=len(exceeding),
                max_deviation_bits=max(sp_bits) if sp_bits else 0.0,
                tolerance_bits=SELF_PAIR_TOLERANCE_BITS,
            )
            if exceeding:
                raise ValueError(
                    f"self-pair returned {len(exceeding)}/{len(sp_bits)} positions above "
                    f"tolerance {SELF_PAIR_TOLERANCE_BITS:g} bits; "
                    f"max = {max(exceeding):.6e} bits"
                )
            sp.update(status="PASS", blocker=None)
            _write(sp_path, sp)
            print(
                f"PASS — self-pair: all {len(sp_bits)} positions within "
                f"{SELF_PAIR_TOLERANCE_BITS:g}-bit tolerance  "
                f"(max = {sp.get('max_deviation_bits', 0.0):.6e} bits)"
            )

        except Exception as exc:
            sp["blocker"] = (
                f"{sp.get('blocker', 'startup').removeprefix('interrupted during ')}: "
                f"{type(exc).__name__}: {exc}"
            )
            _write(sp_path, sp)
            print(f"FAIL self-pair — {sp['blocker']}", file=sys.stderr)
            exit_code = 1

        # ── Control 2: positive control ───────────────────────────────────────
        # Bare base model (lora_B zeroed via null factors) vs g81code.
        # Zero-B factors produce delta_W = 0 for every projection, so the
        # model runs as pure ternary base.  Bar (stated before run):
        # median >= 1e-3 bits (10x clone floor) OR p90 >= 0.05 bits.
        try:
            import torch as _torch

            if sp.get("status") != "PASS":
                # sp_factors may not be set; re-fetch g81code for the reference
                stage_pos(f"checkpoint fetch and verify for {SELF_PAIR_CELL} (reference)")
                sp_checkpoint = _fetch_verified(
                    SELF_PAIR_CELL, args.cache_dir, digests, STORE, STORE_REVISION, hf_hub_download
                )
                sp_factors = read_adapter(adapter, sp_checkpoint)

            # Build null factors: same keys as sp_factors, lora_B zeroed, lora_A unchanged.
            # delta_W = (alpha/r) * B @ A = 0 when B = 0 → pure base model output.
            stage_pos("building null factors (lora_B zeroed) for base model run")
            null_factors = {
                name: _torch.zeros_like(tensor) if name.endswith(".lora_B.weight") else tensor
                for name, tensor in sp_factors.items()
            }
            activate_cell(adapter, null_factors)

            # Base model logits for all prompts
            base_logits = {}
            for prompt in prompts:
                stage_pos(f"base model teacher forcing on {prompt['id']}")
                header, answer = encode_prompt(tokenizer, prompt)
                base_logits[prompt["id"]] = answer_logits(model, header, answer)

            # Re-activate g81code as the reference
            stage_pos(f"activating {SELF_PAIR_CELL} for positive reference")
            activate_cell(adapter, sp_factors)

            pos_bits, pos_dis = [], []
            for prompt in prompts:
                stage_pos(f"g81code teacher forcing on {prompt['id']}")
                header, answer = encode_prompt(tokenizer, prompt)
                ref_logits = answer_logits(model, header, answer)
                bits, disagreements = pair_token_metrics(
                    base_logits[prompt["id"]], ref_logits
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
            passes = median >= POSITIVE_THRESHOLD_BITS or p90 >= POSITIVE_P90_THRESHOLD
            if not passes:
                raise ValueError(
                    f"positive control: {POSITIVE_LABEL} vs {SELF_PAIR_CELL}: "
                    f"median = {median:.10g} bits  p90 = {p90:.10g} bits — "
                    f"neither bar met (median >= {POSITIVE_THRESHOLD_BITS:g} bits "
                    f"OR p90 >= {POSITIVE_P90_THRESHOLD:g} bits): "
                    f"adapter not detectable against bare base — pipeline void"
                )
            pos.update(status="PASS", blocker=None)
            _write(pos_path, pos)
            print(
                f"PASS — positive: {POSITIVE_LABEL} vs {SELF_PAIR_CELL}: "
                f"median = {median:.10g} bits  p90 = {p90:.10g} bits"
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
