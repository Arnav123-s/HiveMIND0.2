#!/usr/bin/env python3
"""P3-family S-W2 benchmark. Run on a hosted Google Colab CPU runtime only.

Each measured phase runs in a fresh process so peak RSS covers inference without
a resident dense reference. Missing inputs, backend support, and failed parity
are explicitly reported, not silently substituted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import traceback

from checkpoint_inputs import (LEGACY_P3_SHA256, directory_inputs, read_manifest,
                               resolve_packed_sha256, sha256_file)
from portable import available_cpus, peak_rss_bytes

PACKED_BYTES = 10_616_832
STREAM_BYTES = 367_014_333
HELD_TAIL_BYTES = 2 * 1024 * 1024
CTX = 512
BLOCKS = 256
GPU_BPB = 2.1606125036691757
P3_COMMIT = "cb3909eaee8dd3aee69f972aab0ebeba32c65287"
HERE = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    return sha256_file(path)


def write_json(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def git_rev() -> str | None:
    try:
        p = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"],
                           capture_output=True, text=True)
    except FileNotFoundError:
        return None
    return p.stdout.strip() if p.returncode == 0 else None


def hosted_colab() -> bool:
    # Hosted Colab exposes these runtime properties. Merely installing the
    # google-colab Python package locally is not enough.
    return Path("/content").is_dir() and any(k in os.environ for k in (
        "COLAB_RELEASE_TAG", "COLAB_BACKEND_VERSION", "COLAB_JUPYTER_IP", "COLAB_GPU"
    ))


def _linux_text(path):
    if sys.platform.startswith("linux"):
        try:
            return Path(path).read_text()
        except OSError:
            pass
    return ""


def hardware() -> dict:
    fields = {}
    cpu = _linux_text("/proc/cpuinfo").partition("\n\n")[0]
    for line in cpu.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            fields[k.strip()] = v.strip()
    affinity = sorted(available_cpus())
    flags = fields.get("flags", "").split()
    return {
        "model": fields.get("model name") or platform.processor() or platform.machine(),
        "flags": flags,
        "avx512f": "avx512f" in flags,
        "avx512_vpopcntdq": "avx512_vpopcntdq" in flags,
        "allowed_cpu_ids": affinity,
        "all_threads": len(affinity),
        "logical_cpu_count": os.cpu_count(),
        "cgroup_cpu_max": _linux_text("/sys/fs/cgroup/cpu.max").strip() or None,
    }


def held_blocks(path: Path, source: str, *, held_only: bool = False,
                expected_eval_sha256=None):
    import numpy as np
    size = path.stat().st_size
    count = BLOCKS * CTX
    if held_only:
        if size not in (count, HELD_TAIL_BYTES):
            raise ValueError(f"Held file must be {count} scored bytes or the full "
                             f"{HELD_TAIL_BYTES}-byte eval tail, got {size}")
        start = 0
    else:
        if size != STREAM_BYTES:
            raise ValueError(f"P3 summary requires {STREAM_BYTES} bytes, got {size}; "
                             "the 350,000,000-byte runner default differs")
        start = size - HELD_TAIL_BYTES
    with path.open("rb") as file:
        file.seek(start)
        if expected_eval_sha256 is not None:
            tail_size = size if held_only else HELD_TAIL_BYTES
            tail = file.read(tail_size)
            if len(tail) != tail_size or hashlib.sha256(tail).hexdigest() != expected_eval_sha256:
                raise ValueError("Eval slice SHA-256 mismatch")
            data = tail[:count]
        else:
            data = file.read(count)
    if len(data) != count:
        raise ValueError("Short held-out read")
    return np.frombuffer(data, dtype=np.uint8).astype(np.int64).reshape(BLOCKS, CTX), {
        "source": source, "file": str(path), "file_bytes": size, "file_sha256": sha256(path),
        "file_offset": start, "held_slice_bytes": count,
        "held_slice_sha256": hashlib.sha256(data).hexdigest(),
        "verified_eval_slice_sha256": expected_eval_sha256,
        "blocks": BLOCKS, "context": CTX, "scored_tokens": BLOCKS * (CTX - 1),
    }


def load_held(args):
    if args.data_file:
        return held_blocks(args.data_file, args.data_source,
                           expected_eval_sha256=args.expected_eval_sha256)
    if args.heldout_file:
        return held_blocks(args.heldout_file, args.data_source, held_only=True,
                           expected_eval_sha256=args.expected_eval_sha256)
    raise ValueError("Original bytes.u8 or exported held-out slice is missing")


def test_prompt(args, length):
    import numpy as np
    if args.data_file or args.heldout_file:
        try:
            blocks, provenance = load_held(args)
            return blocks[0, :length][None, :], provenance["held_slice_sha256"]
        except (OSError, ValueError):
            if (args.expected_eval_sha256 is not None
                    or args.expected_packed_sha256 != LEGACY_P3_SHA256):
                raise
    # Parity and throughput do not require the original GPU held-out text.
    # Fixed synthetic byte IDs test 256 causal positions without pretending
    # they are the original held-out corpus.
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (1, length), dtype=np.int64), "fixed_numpy_pcg64_seed_0"


def logits(model, tokens):
    import numpy as np
    out = np.asarray(model(tokens))
    if out.shape != (*tokens.shape, 256) or not np.isfinite(out).all():
        raise ValueError(f"Invalid/nonfinite logits shape {out.shape}")
    return out


def parity(model, args) -> dict:
    import numpy as np
    tokens, source = test_prompt(args, 256)
    actual = logits(model, tokens)
    expected = np.asarray(model.reference(tokens))
    if expected.shape != actual.shape or not np.isfinite(expected).all():
        raise ValueError("Invalid/nonfinite reference logits")
    agree = int(np.count_nonzero(actual.argmax(-1) == expected.argmax(-1)))
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    return {
        "tokens": 256, "input_source": source,
        "input_sha256": hashlib.sha256(tokens.astype(np.uint8).tobytes()).hexdigest(),
        "argmax_matches": agree, "argmax_agreement_pct": agree / 256 * 100,
        "max_abs_logit_diff": float(diff.max()),
        "mean_abs_logit_diff": float(diff.mean()),
        "pass": agree == 256 and float(diff.max()) <= 1e-3,
    }


def evaluate(model, args) -> dict:
    import numpy as np
    blocks, provenance = load_held(args)
    total_nats = 0.0
    started = time.perf_counter()
    elapsed_per_block = []
    block_nats = []
    # Same 256 independent causal sequences as GPU eval; batch=1 for memory
    # control. Cross-entropy is summed in float64 to avoid accumulation drift.
    for i, block in enumerate(blocks):
        t = time.perf_counter()
        output = logits(model, block[None, :]).astype(np.float64)[0, :-1]
        shifted = output - output.max(axis=-1, keepdims=True)
        nats = np.log(np.exp(shifted).sum(axis=-1)) - shifted[np.arange(CTX - 1), block[1:]]
        v = float(nats.sum())
        block_nats.append(v)
        total_nats += v
        elapsed_per_block.append(time.perf_counter() - t)
        if (i + 1) % 16 == 0:
            print(f"held-out {i + 1}/{BLOCKS} blocks", flush=True)
    bpb = total_nats / (BLOCKS * (CTX - 1) * math.log(2))
    return {
        **provenance, "negative_log_likelihood_nats": total_nats,
        "nats_per_block": block_nats, "seconds_per_block": elapsed_per_block,
        "bpb": bpb, "gpu_reference_bpb": args.gpu_reference_bpb,
        "absolute_bpb_diff_from_gpu_reference": (abs(bpb - args.gpu_reference_bpb)
                                                 if args.gpu_reference_bpb is not None else None),
        "absolute_bpb_diff_from_2_161": abs(bpb - 2.161),
        "seconds": time.perf_counter() - started,
        "pass": args.data_source == "original" and abs(bpb - 2.161) <= 0.01,
        "provisional": args.data_source != "original",
    }


def throughput(model, args) -> dict:
    import numpy as np
    prompt, source = test_prompt(args, args.prompt_tokens)
    # Report both prefill and batch-one greedy generation. Use model's cached
    # generation if exposed, otherwise the fully correct full-context forward.
    def decode():
        if hasattr(model, "generate"):
            generated = np.asarray(model.generate(prompt.copy(), args.decode_tokens))
            return generated
        tokens = prompt.copy()
        for _ in range(args.decode_tokens):
            token = logits(model, tokens)[:, -1, :].argmax(-1)[:, None]
            tokens = np.concatenate([tokens, token], axis=1)
        return tokens

    prefill, _ = test_prompt(args, CTX)
    logits(model, prefill)
    decode()
    prefill_s, decode_s, output_hashes = [], [], []
    for _ in range(args.repeats):
        t = time.perf_counter()
        logits(model, prefill)
        prefill_s.append(time.perf_counter() - t)
        t = time.perf_counter()
        generated = decode()
        decode_s.append(time.perf_counter() - t)
        if generated.size not in (args.decode_tokens, args.prompt_tokens + args.decode_tokens):
            raise ValueError("Greedy generation did not return expected number of tokens")
        if not ((generated >= 0) & (generated < 256)).all():
            raise ValueError("Greedy generation returned invalid byte token IDs")
        output_hashes.append(hashlib.sha256(generated.astype(np.uint8).tobytes()).hexdigest())
    if len(set(output_hashes)) != 1:
        raise ValueError("Timed greedy runs yielded differing output bytes")
    return {
        "metric": "batch-one greedy decode including prompt prefill",
        "decode_api": "model.generate" if hasattr(model, "generate") else "full-context forward",
        "input_source": source, "prompt_tokens": args.prompt_tokens,
        "generated_tokens_per_run": args.decode_tokens, "warmup_runs": 1,
        "repeats": args.repeats, "decode_seconds": decode_s,
        "tokens_per_second": args.decode_tokens / statistics.median(decode_s),
        "decode_output_sha256": output_hashes,
        "prefill_tokens_per_run": CTX, "prefill_seconds": prefill_s,
        "prefill_tokens_per_second": CTX / statistics.median(prefill_s),
    }


def worker(args):
    result = {"phase": args.worker, "status": "FAILED", "threads": args.threads,
              "requested_backend": args.backend}
    try:
        import torch
        if torch.cuda.is_available():
            raise RuntimeError("GPU runtime detected; select CPU in Colab")
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        from p3_engine import P3Model
        model = P3Model(args.packed, args.scales, args.shared,
                        expected_packed_sha256=args.expected_packed_sha256,
                        threads=args.threads, backend=args.backend, bitorder=args.bitorder)
        result["actual_backend"] = model.actual_backend
        with torch.inference_mode():
            if args.worker == "parity":
                result.update(parity(model, args))
            elif args.worker == "bpb":
                result.update(evaluate(model, args))
            else:
                result.update(throughput(model, args))
        result["status"] = "MEASURED"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
    finally:
        # Include Python, PyTorch, model, warmups and measured operations.
        result["peak_rss_kib"] = peak_rss_bytes() // 1024
        write_json(args.output, result)
    return 0 if result["status"] == "MEASURED" else 1


def orchestrate(args):
    result = {
        "status": "BLOCKED", "hosted_colab_detected": hosted_colab(),
        "git_commit": git_rev(), "training_reference_commit": P3_COMMIT,
        "reference_notebook": ("https://colab.research.google.com/drive/1IYlppJcWm37QEr83DNzBwX403GNWExcm"
                               if args.expected_packed_sha256 == LEGACY_P3_SHA256 else None),
        "export_manifest": str(args.manifest) if args.manifest else None,
        "expected_packed_sha256": args.expected_packed_sha256,
        "expected_gpu_bpb": args.gpu_reference_bpb,
        "hardware": hardware() if hosted_colab() and not args.audit_only else None,
        "input_checks": {}, "phases": {}, "gate": None, "blockers": [],
        "measurements": {"argmax_agreement_pct": None, "max_abs_logit_diff": None,
                         "bpb": None, "tokens_per_second_single": None,
                         "tokens_per_second_all": None, "tokens_per_second_scalar": None,
                         "peak_rss_kib": None, "throughput_actual_backend": None},
        "heldout_protocol": {"original_stream_bytes": STREAM_BYTES,
                             "tail_bytes": HELD_TAIL_BYTES,
                             "slice_offset": STREAM_BYTES - HELD_TAIL_BYTES,
                             "slice_bytes": BLOCKS * CTX, "blocks": BLOCKS,
                             "context": CTX, "scored_tokens": BLOCKS * (CTX - 1)},
        "requirements": {"argmax_agreement_pct": 100, "max_abs_logit_diff_lte": 1e-3,
                         "absolute_bpb_diff_from_2_161_lte": 0.01},
    }
    def save():
        write_json(args.output, result)
    def block(message):
        result["blockers"].append(message)
        save()
    save()
    if args.colab_blocker:
        block(args.colab_blocker)
    if args.audit_only:
        block("Input audit only; no inference benchmarks executed on the development VM.")
    elif not result["hosted_colab_detected"]:
        block("Hosted Colab runtime not detected; no inference benchmarks executed.")
    try:
        import torch
        result["audit_torch_version"] = torch.__version__
        result["audit_python_version"] = sys.version
        result["input_checks"]["packed"] = {
            "size": args.packed.stat().st_size, "sha256": sha256(args.packed)}
        if result["input_checks"]["packed"] != {"size": PACKED_BYTES,
                                                 "sha256": args.expected_packed_sha256}:
            raise ValueError("Packed weight size or SHA-256 mismatch")
        result["input_checks"]["scales"] = {"size": args.scales.stat().st_size,
                                            "sha256": sha256(args.scales)}
        from p3_engine import inspect_export
        result["input_checks"]["export_audit"] = inspect_export(
            args.packed, args.scales, expected_packed_sha256=args.expected_packed_sha256,
            shared_state_path=args.shared if args.shared and args.shared.is_file() else None)
        result["input_checks"]["bitorder"] = args.bitorder
        result["input_checks"]["bitorder_provenance"] = "P3/P3b export np.packbits default MSB-first"
        result["input_checks"]["beta_offsets"] = "Present: layer_0_beta through layer_47_beta in scales JSON"
        if not args.shared or not args.shared.is_file():
            block("Trained embedding and LayerNorm tensors missing; packed bits + scales JSON omit them.")
        else:
            result["input_checks"]["shared"] = {"size": args.shared.stat().st_size,
                                                 "sha256": sha256(args.shared)}
        if args.data_file or args.heldout_file:
            try:
                _, provenance = load_held(args)
                result["input_checks"]["heldout"] = provenance
            except (OSError, ValueError) as exc:
                block(f"Held-out file invalid: {exc}")
                if (args.expected_eval_sha256 is not None
                        or args.expected_packed_sha256 != LEGACY_P3_SHA256):
                    return 1
        else:
            block("Original bytes.u8 / exported held-out slice not provided.")
            if (args.expected_eval_sha256 is not None
                    or args.expected_packed_sha256 != LEGACY_P3_SHA256):
                return 1
        save()
    except Exception as exc:
        block(f"{type(exc).__name__}: {exc}")
        return 1
    if args.audit_only or not result["hosted_colab_detected"] or not args.shared or not args.shared.is_file():
        return 1
    if torch.cuda.is_available():
        block("GPU runtime detected; choose CPU runtime")
        return 1

    def phase(name, task, threads, backend):
        path = args.output.with_name(f"{args.output.stem}.{name}.json")
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", task,
               "--packed", str(args.packed), "--scales", str(args.scales),
               "--shared", str(args.shared), "--output", str(path),
               "--expected-packed-sha256", args.expected_packed_sha256,
               "--threads", str(threads), "--backend", backend,
               "--prompt-tokens", str(args.prompt_tokens), "--decode-tokens", str(args.decode_tokens),
               "--repeats", str(args.repeats), "--data-source", args.data_source]
        for flag, val in (("--manifest", args.manifest), ("--bitorder", args.bitorder),
                          ("--data-file", args.data_file),
                          ("--heldout-file", args.heldout_file)):
            if val is not None:
                cmd += [flag, str(val)]
        env = dict(os.environ)
        env.update({k: str(threads) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                               "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
        print("+", " ".join(cmd), flush=True)
        # Unlink stale phase output so a process crash cannot be mistaken for
        # results from a previous run.
        path.unlink(missing_ok=True)
        process = subprocess.run(cmd, env=env)
        if path.exists():
            current = json.loads(path.read_text())
        else:
            current = {"status": "FAILED", "error": "worker did not write result"}
        current["exit_code"] = process.returncode
        result["phases"][name] = current
        metrics = result["measurements"]
        if current.get("status") == "MEASURED":
            if name == "parity":
                metrics["argmax_agreement_pct"] = current["argmax_agreement_pct"]
                metrics["max_abs_logit_diff"] = current["max_abs_logit_diff"]
            elif name == "heldout_bpb":
                metrics["bpb"] = current["bpb"]
            elif name in ("avx512_single", "avx512_all", "scalar_single"):
                key = {"avx512_single": "single", "avx512_all": "all",
                       "scalar_single": "scalar"}[name]
                metrics["tokens_per_second_" + key] = current["tokens_per_second"]
                metrics["peak_rss_kib"] = max(metrics["peak_rss_kib"] or 0, current["peak_rss_kib"])
        save()
        return current

    h = result["hardware"]
    all_threads = h["all_threads"]
    vector_supported = h["avx512f"] and h["avx512_vpopcntdq"]
    parity_res = phase("parity", "parity", all_threads, "auto")
    if parity_res["status"] != "MEASURED":
        block("Parity worker failed; subsequent phases cannot validate this export.")
        return 1
    if args.data_file or args.heldout_file:
        phase("heldout_bpb", "bpb", all_threads, "auto")
    else:
        result["phases"]["heldout_bpb"] = {"status": "BLOCKED", "bpb": None,
                                           "error": "Exact GPU held-out text missing"}
        save()
    if vector_supported:
        phase("avx512_single", "throughput", 1, "avx512")
        phase("avx512_all", "throughput", all_threads, "avx512")
    else:
        for name in ("avx512_single", "avx512_all"):
            result["phases"][name] = {"status": "BLOCKED", "tokens_per_second": None,
                                       "error": "AVX-512F + VPOPCNTDQ unavailable"}
        save()
    phase("scalar_single", "throughput", 1, "scalar")
    scalar_all = phase("scalar_all", "throughput", all_threads, "scalar")
    if not vector_supported:
        single = result["phases"]["scalar_single"]
        if single.get("status") == "MEASURED" and scalar_all.get("status") == "MEASURED":
            metrics = result["measurements"]
            metrics["tokens_per_second_single"] = single["tokens_per_second"]
            metrics["tokens_per_second_all"] = scalar_all["tokens_per_second"]
            metrics["peak_rss_kib"] = max(single["peak_rss_kib"], scalar_all["peak_rss_kib"])
            metrics["throughput_actual_backend"] = "scalar"
    else:
        result["measurements"]["throughput_actual_backend"] = "avx512"
    bp = result["phases"]["heldout_bpb"]
    result["gate"] = (bool(parity_res.get("pass") and bp.get("pass"))
                      if bp.get("status") == "MEASURED" and not bp.get("provisional") else None)
    required = ("parity", "heldout_bpb", "scalar_single", "scalar_all")
    if vector_supported:
        required += ("avx512_single", "avx512_all")
    else:
        result["blockers"].append("AVX-512F + VPOPCNTDQ unavailable on this Colab CPU; timings are scalar fallback.")
    complete = all(result["phases"].get(n, {}).get("status") == "MEASURED" for n in required)
    result["status"] = ("KEEP" if result["gate"] else "FAIL"
                        ) if complete and result["gate"] is not None else "PARTIAL"
    for name in required:
        item = result["phases"].get(name, {})
        if item.get("status") != "MEASURED":
            result["blockers"].append(f"{name}: {item.get('error', 'not measured')}")
    save()
    return 0 if result["status"] == "KEEP" else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--packed", type=Path)
    p.add_argument("--scales", type=Path)
    p.add_argument("--export-dir", type=Path, help="Directory containing a complete p3/p3b export")
    p.add_argument("--export-prefix", help="Select an export family if the directory contains several")
    p.add_argument("--manifest", type=Path, help="Export summary JSON containing packed_sha256")
    p.add_argument("--expected-packed-sha256", "--expected-sha256",
                   help="Expected packed file digest (defaults to original P3)")
    p.add_argument("--shared", type=Path, help="Exact trained shared state (.npz or .pt)")
    data = p.add_mutually_exclusive_group()
    data.add_argument("--data-file", type=Path, help="Original 367014333-byte bytes.u8")
    data.add_argument("--heldout-file", type=Path, help="Exact first 131072 bytes or full 2 MiB eval tail")
    p.add_argument("--data-source", choices=["original", "reconstructed-unverified"], default="original")
    p.add_argument("--bitorder", choices=["big", "little"], default="big",
                   help="Original export uses np.packbits default big-endian")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--audit-only", action="store_true",
                   help="Validate export without running any model on this machine")
    p.add_argument("--colab-blocker", help="Observed Colab access blocker (audit-only)")
    p.add_argument("--prompt-tokens", type=int, default=32)
    p.add_argument("--decode-tokens", type=int, default=32)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--worker", choices=["parity", "bpb", "throughput"], help=argparse.SUPPRESS)
    p.add_argument("--threads", type=int, default=1, help=argparse.SUPPRESS)
    p.add_argument("--backend", choices=["auto", "avx512", "scalar"], default="auto",
                   help=argparse.SUPPRESS)
    args = p.parse_args()
    try:
        if args.export_dir is not None:
            if args.packed is not None or args.scales is not None:
                p.error("--export-dir cannot be combined with --packed/--scales")
            inputs = directory_inputs(args.export_dir, args.export_prefix)
            args.packed, args.scales = inputs["packed"], inputs["scales"]
            args.shared = args.shared or inputs["shared"]
            args.manifest = args.manifest or inputs["manifest"]
            if args.data_file is None and args.heldout_file is None:
                args.heldout_file = inputs["heldout"]
        elif args.export_prefix is not None:
            p.error("--export-prefix requires --export-dir")
        if args.packed is None or args.scales is None:
            p.error("Provide --export-dir or both --packed and --scales")
        manifest = read_manifest(args.manifest)
        args.expected_packed_sha256 = resolve_packed_sha256(args.expected_packed_sha256, manifest)
        args.expected_eval_sha256 = manifest.get("eval_slice_sha256")
        args.gpu_reference_bpb = manifest.get("held_bpb_final", GPU_BPB
                                              if args.expected_packed_sha256 == LEGACY_P3_SHA256 else None)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    if not (1 <= args.prompt_tokens < CTX and 1 <= args.decode_tokens <= CTX - args.prompt_tokens
            and args.repeats >= 1 and args.threads >= 1):
        p.error("Invalid benchmark context, token count, repeats or threads")
    if args.colab_blocker and not args.audit_only:
        p.error("--colab-blocker requires --audit-only")
    if args.worker:
        if args.audit_only or not hosted_colab():
            p.error("Hosted Colab runtime is required")
        return worker(args)
    return orchestrate(args)


if __name__ == "__main__":
    raise SystemExit(main())
