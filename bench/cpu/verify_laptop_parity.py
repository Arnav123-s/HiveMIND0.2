"""Compare standalone against a clean, pinned S-W13d or S-W13e worktree on real P3b."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

BASE = "c558b5c4bd7e6889a369e48f90d2afcf904586b4"
TUNER_FINAL = "1bca26003236f63ccf8411d524a5e33e3173386c"
ROOT = Path(__file__).resolve().parents[2]


def shard_hashes(machine, held):
    # Match BinaryTransformerEngine::evaluate_blocks and the S-W11 scalar receipt.
    from p3b_gate import BLOCKS, SHARD

    hashes = []
    for offset in range(0, BLOCKS, SHARD):
        digest = hashlib.sha256()
        for i in range(offset, offset + SHARD):
            digest.update(machine.infer(held[i*512:(i+1)*512])[:-1])
        hashes.append(digest.hexdigest())
    return hashes


def projected_w13_sha256(store):
    """Reconstruct the W13 NPZ in memory for the first bare learning window.

    The active sw9-2 object also includes a receipt and the pending stream.
    Compare every field of the original object, in its original order.
    The real saved and rollback generation IDs are checked separately.
    """
    import numpy as np
    from checkpoint_inputs import P3B_HASHES

    if store.step != 8 or store.parent != P3B_HASHES or store.flags:
        raise ValueError("expected the first unflagged publication")
    state = store.state()
    fields = {name: state[name] for name, _ in store._tensors()}
    for key in ("cpu_rng", "rng", "schema", "base", "packed", "source", "step", "cursor", "replay"):
        fields[key] = state[key]
    fields["schema"] = np.array("sw9-1-u64")
    buffer = io.BytesIO()
    np.savez(buffer, parent=store.parent, **fields)
    return hashlib.sha256(buffer.getbuffer()).hexdigest()


def worker(root, export, folder, mode, stage, threads):
    # Import every runtime component, including both native libraries, from this arm.
    sys.path.insert(0, str(root / "bench/cpu"))
    from standalone import Standalone, limit_process
    from checkpoint_inputs import p3b_inputs

    if root == ROOT:
        limit_process(deep_adapt=mode == "deep-adapt")
    else:
        limit_process()  # W13 reference has only the legacy address-space limit.
    p3b_inputs(export)
    import numpy as np

    held = (export / "p3b_eval_slice.bin").read_bytes()
    result = {}

    def probe(label):
        logits = machine.infer(held[:512])
        if not np.isfinite(logits).all():
            raise ValueError("nonfinite logits")
        np.save(folder / f"{mode}-{label}.npy", logits, allow_pickle=False)
        store = machine.store
        # Include the complete installed FP32 last block (including norms)
        # in the default mode, or all 48 installed projections in deep mode.
        weights = hashlib.sha256()
        for parameter in store.update.model.parameters():
            weights.update(parameter.detach().contiguous().numpy())
        row = dict(logits=hashlib.sha256(logits).hexdigest(), head=store.head,
                   step=store.step, cursor=store.cursor, weights_sha256=weights.hexdigest())
        if mode == "default" and hasattr(store, "state_key"):
            row.update(uuid=store.uuid, sequence=store.sequence, parent=store.parent,
                       restored_from=store.restored_from, state_key=store.state_key,
                       projected_w13_sha256=projected_w13_sha256(store) if store.step else store.state_key)
        result[label] = row

    with Standalone(export, folder / "store", threads=threads, deep_adapt=mode == "deep-adapt") as machine:
        result["plan"] = machine.engine.plan
        if stage == "learn":
            probe("initial")
            if mode == "default":
                result["shards"] = shard_hashes(machine, held)
            result["losses"] = machine.learn((root / "README.md").read_bytes()[4096:5121])
            probe("saved")
        elif stage == "reload":
            probe("reloaded")
            machine.rollback()
            probe("rollback")
        else:
            probe("reopened")
    return result


def measure(root, export, folder, threads):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_WAIT_POLICY="PASSIVE",
               MKL_CBWR="AVX2", MKL_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads))
    folder.mkdir()
    rows = {}
    for mode in ("default", "deep-adapt"):
        rows[mode] = {}
        for stage in ("learn", "reload", "reopen"):
            print(root, mode, stage, flush=True)
            cmd = [sys.executable, "-I", __file__, export, folder, "--worker", root, mode, stage,
                   "--threads", str(threads)]
            rows[mode][stage] = json.loads(subprocess.check_output(cmd, cwd=root, env=env))
    return rows


def comparable(row, *, project=False):
    return (row["step"], row["cursor"], row["logits"], row["weights_sha256"],
            row["projected_w13_sha256"] if project else row["head"])


def evaluate_mode(rows, folder, mode, *, publications):
    import numpy as np
    from checkpoint_inputs import P3B_HASHES

    learn, reload, reopen = (rows[k] for k in ("learn", "reload", "reopen"))
    initial, saved = learn["initial"], learn["saved"]
    arrays = {label: np.load(folder / f"{mode}-{label}.npy", allow_pickle=False)
              for label in ("initial", "saved", "reloaded", "rollback", "reopened")}

    def error(a, b):
        return float(np.abs(arrays[a] - arrays[b]).max())

    errors = {"reload": error("saved", "reloaded"), "rollback": error("initial", "rollback"),
              "reopen": error("initial", "reopened")}
    rolled = reload["rollback"]
    if publications:
        history = (initial["uuid"] == saved["uuid"] == rolled["uuid"]
                   and (initial["sequence"], saved["sequence"], rolled["sequence"]) == (0, 1, 2)
                   and initial["parent"] == saved["parent"] == initial["state_key"] == P3B_HASHES
                   and initial["projected_w13_sha256"] == P3B_HASHES
                   and initial["restored_from"] is saved["restored_from"] is None
                   and rolled["head"] not in (P3B_HASHES, saved["head"])
                   and rolled["parent"] == saved["state_key"] == saved["head"]
                   and rolled["restored_from"] == rolled["state_key"] == P3B_HASHES
                   and comparable(initial, project=True) == comparable(rolled, project=True))
    else:
        history = initial == rolled
    probes = (initial, saved, reload["reloaded"], rolled, reopen["reopened"])
    authenticated = all(np.isfinite(data).all() and hashlib.sha256(data).hexdigest() == row["logits"]
                        for data, row in zip(arrays.values(), probes, strict=True))
    passed = (initial["head"] == P3B_HASHES and initial["step"] == initial["cursor"] == 0
              and saved["head"] != initial["head"] and saved["logits"] != initial["logits"]
              and saved["weights_sha256"] != initial["weights_sha256"]
              and saved["step"] == len(learn["losses"]) == 8 and saved["cursor"] == 1024
              and saved == reload["reloaded"] and history and rolled == reopen["reopened"]
              and authenticated and not any(errors.values()))
    return dict(max_abs_errors=errors, passed=passed, trials=rows)


def compare(arms, folder, pinned, reference=BASE):
    base, candidate = arms["base"], arms["candidate"]
    hashes = base["default"]["learn"]["shards"]
    actual = candidate["default"]["learn"]["shards"]
    exact = sum(a == b for a, b in zip(hashes, actual, strict=True))
    modes = {}
    for mode in ("default", "deep-adapt"):
        results = {k: evaluate_mode(rows[mode], folder / k, mode,
                                    publications=(k == "candidate" and mode == "default"))
                   for k, rows in arms.items()}
        control, trial = base[mode]["learn"], candidate[mode]["learn"]
        equal = (control["losses"] == trial["losses"] and
                 all(comparable(control[k]) == comparable(trial[k], project=mode == "default")
                     for k in ("initial", "saved")))
        # sw9-2 changes the serialized receipt. Report actual IDs separately
        # from equality of all bytes represented by the older sw9-1-u64 schema.
        saved, reference_saved = trial["saved"], control["saved"]
        comparisons = dict(losses=control["losses"] == trial["losses"],
                           weights=saved["weights_sha256"] == reference_saved["weights_sha256"],
                           logits=saved["logits"] == reference_saved["logits"],
                           publication=saved["head"] == reference_saved["head"])
        if mode == "default":
            comparisons["projected_w13"] = saved["projected_w13_sha256"] == reference_saved["head"]
        modes[mode] = dict(results=results, learning_exact=equal, saved_exact=comparisons,
                           passed=equal and all(r["passed"] for r in results.values()))
    passed = hashes == pinned and exact == len(hashes) == 32 and all(r["passed"] for r in modes.values())
    return dict(reference=reference, exact_logit_hashes=exact, pinned_scalar_exact=hashes == pinned,
                modes=modes, passed=passed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("export", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--baseline", choices=(BASE, TUNER_FINAL), default=BASE,
                   help="exact reference commit (default S-W13d)")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        root, mode, stage = args.worker
        result = worker(Path(root), args.export, args.output, mode, stage, args.threads)
        print(json.dumps(result, allow_nan=False))
        return
    if args.reference is None or args.threads < 1:
        p.error("supply --reference and a positive fixed --threads count")
    reference = args.reference.resolve()

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=reference, text=True,
                                       env=dict(os.environ, GIT_ALLOW_PROTOCOL="file",
                                                GIT_NO_LAZY_FETCH="1")).strip()

    if git("rev-parse", "HEAD") != args.baseline or git("status", "--porcelain", "--untracked-files=no"):
        p.error("reference must be a clean worktree at " + args.baseline)
    scalar = reference / "results/speed/w11/d5fb8f1-scalar.json"
    pinned = [s["logits_sha256"] for s in json.loads(scalar.read_text())["shards"]]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        arms = {k: measure(root, args.export.resolve(), folder / k, args.threads)
                for k, root in (("base", reference), ("candidate", ROOT))}
        report = compare(arms, folder, pinned, args.baseline)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not report["passed"]:
        raise SystemExit("P3b laptop parity failed")
    print("PASS 32/32 exact hashes and zero reload/rollback error in both modes")


if __name__ == "__main__":
    main()
