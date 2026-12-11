"""Read-only K11 stop proof against the pinned K1 base.

This is NOT a training runner. No Torch, model, optimizer, GPU, corpus download,
or substitution. The source probe uses repository prose solely as a witnessed
causal-prefix collision, not as an experiment fixture. No scored observations.
"""
import argparse
import collections
import csv
import hashlib
import json
import random
from pathlib import Path

from training.experiments import core_k1

HERE = Path(__file__).resolve().parent
BASE = "736ec1bec118f8e7a6153eb19014108840ae6e84"
K9 = "175f2fab9304ff50ce1a66ea222d60800af8584a"
PINS = {
    "core_k1.py": "f81f985a01655b2c9a6c0183c76056f603ec5d1d8a3e3f4a387706b21ffb96b9",
    "core_k1_manifest.json": "4a02e3d6416c50cad60005efbdde4c74c7f36065cd1935bea1bae844b1a40c7e",
    "CORE_K1.md": "3cf973bdfb52d126771c3caf2e91777116a1ce57fa9b1c4d5cef32b28049cc80",
    "micro_lab.py": "69cf564a4bfaafc946ae0b0ec2c9b75ce4cad8742d0e8d00a9f8029f65cf7553",
    "run_binary_chassis.py": "0d3906a214fdff14091f8b4e3319adb89fddf000cebf928d83fee5cd88cafc04",
    "EQUAL_BYTES.md": "74639169d54b4dee09835171dc7293f1dec62532f27970927d08adebb59358e1",
    "run_binary.py": "9b165974b622fe351f09211722e287f17f08dd57f378097699adc628d7921da9",
}
PRESET = HERE / "core_k11_preset.json"


def hash_bytes(b):
    return hashlib.sha256(b).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def verify_base_files():
    result = {}
    for filename, expected in PINS.items():
        path = HERE / filename
        actual = hash_bytes(path.read_bytes())
        if actual != expected:
            raise RuntimeError(f"{filename} differs from base {BASE}; stop")
        result[filename] = {"sha256": actual, "bytes": path.stat().st_size}
    return result


def summarize_conflicts(patterns):
    audit = core_k1.check_conflicts(patterns)
    conflicts = audit.pop("contradictions")
    counts = collections.Counter(len(prefix) // 2 for prefix, *rest in conflicts)
    return dict(audit, windows=sum(map(len, patterns.values())),
                inconsistent_assignments=len(conflicts),
                inconsistent_by_prefix_length={str(i): counts[i] for i in range(1, core_k1.M["context"] + 1)},
                first_five=[list(c) for c in conflicts[:5]])


def prose_witness():
    """Use exact base CORE_K1.md raw bytes. Diagnostic only, never A/B/D."""
    data = (HERE / "CORE_K1.md").read_bytes()
    n = len(data)
    ctx = core_k1.M["context"]
    midpoint = n // 2
    halves = {"first": (0, midpoint), "second": (midpoint, n)}
    starts = {name: list(range(start, end - ctx)) for name, (start, end) in halves.items()}
    patterns = {name: [data[i:i + ctx + 1].hex() for i in offs] for name, offs in starts.items()}
    # Link a concrete K1 contradiction to true raw-byte offsets. Every window
    # resets positional index to zero; future bytes are causally masked.
    seen = {}
    witness = None
    for i in starts["first"]:
        x, y = data[i], data[i + 1]
        if x in seen and data[seen[x] + 1] != y:
            j = seen[x]
            witness = {
                "prefix_hex": bytes([x]).hex(),
                "first_target": data[j + 1], "second_target": y,
                "offsets": [j, i],
                "raw_windows_hex": [data[j:j + ctx + 1].hex(), data[i:i + ctx + 1].hex()],
                "relative_position": 0, "same_reset": True,
                "location": "first half only",
            }
            break
        seen.setdefault(x, i)
    if witness is None:
        raise RuntimeError("pinned prose no longer reproduces the expected conflict")
    # The first ordinary batch selection rule from K1 (uniform with
    # replacement). Each seed is a separate diagnostic; do not pool it.
    first_batches = []
    for seed in core_k1.M["seeds"]:
        rng = random.Random(seed)
        offsets = [rng.choice(starts["first"]) for _ in range(core_k1.M["batch"])]
        batch = [data[i:i + ctx + 1].hex() for i in offsets]
        first_batches.append({"seed": seed, "offsets": offsets,
                              "batch_payload_sha256": hash_bytes(b"".join(bytes.fromhex(w) for w in batch)),
                              **summarize_conflicts({"first": batch})})
    return {
        "role": "DIAGNOSTIC ONLY; NOT the v2 A/B source or D shard; no model or training",
        "file": "training/experiments/CORE_K1.md", "base_commit": BASE,
        "source_sha256": hash_bytes(data), "bytes": n,
        "serialization": "exact tracked file bytes; no decoding, filtering, label changes or added identities",
        "partition_offsets_half_open": halves, "reset_rule": "each 9-byte window independently resets to relative position 0",
        "context_bytes": ctx, "all_context_positions_supervised": True,
        "all_windows": summarize_conflicts(patterns), "first_one_byte_collision": witness,
        "first_batch_diagnostics": first_batches,
    }


def source_registration():
    # Null is intentional. The K1 and K9 experiment is synthetic. The other
    # runner supplies only an unversioned recipe, not the immutable bytes or
    # document offsets. No data were chosen based on collision counts/scores.
    return {
        "status": "BLOCKED_NOT_REGISTERED",
        "governing_spec": "k12-test-repair-v2.md section 2 and 5; v1 section 3",
        "paired_current_best": "Move 1 Tiny / MuonBiVote used by unchanged K1/K9",
        "current_best_real_byte_source": None,
        "reference_only_data_recipe": {
            "dataset": "HuggingFaceFW/fineweb-edu", "config": "sample-10BT", "split": "train", "language": "en",
            "serialization": "row['text'].encode('utf-8', 'ignore') + b'\\n' in streamed order; truncate to data-mb*1,000,000 (default 350 MB)",
            "file": "training/experiments/run_binary_chassis.py:45-60",
            "not_a_pin": "No release revision, manifest or document offsets are recorded by that recipe. The referenced chassis train.py is missing."
        },
        "release_revision": None,
        "serialized_source_sha256": None,
        "source_bytes": None,
        "source_document_offsets": None,
        "source_manifest_in_order": None,
        "A": {"stream_sha256": None, "byte_offsets": None, "train_cut": None, "panel_offsets": None, "ordinary_batch_offsets": None},
        "B": {"stream_sha256": None, "byte_offsets": None, "train_cut": None, "panel_offsets": None, "ordinary_batch_offsets": None},
        "D": {"first_eligible_unused_shard_ids": None, "shard_sha256": None, "serialized_sha256": None,
              "document_offsets": None, "train_cut": None, "panel_offsets": None, "bank_occurrence_offsets": None},
        "missing": ["Immutable current-best real-byte source and SHA-256", "Upstream corpus release and ordered shard/document manifest",
                    "A/B byte offsets, document resets and held-out panels", "First eligible independently sourced unused D shard(s) with hashes and disjointness audit",
                    "Zero-contradiction audit of all actual scheduled training/eval contexts under the existing loss/reset rule"],
        "selected_model_shape": None, "parameter_count": None, "t4_profile": None,
        "numeric_battery_time_estimate_seconds": None,
        "training_authorized_by_preflight": False,
    }


RESULT_COLUMNS = ["seed", "arm", "status", "raw_half_life_steps", "raw_censored", "phase_balanced_half_life_steps", "phase_balanced_censored",
                  "A_cohort_M", "A_sentinel_M", "A_operating_mean_retention", "A_399plus_retention", "A_400minus_retention", "A_min_retention", "A_min_tick",
                  "B_gain_kept", "A_bpb_mean", "A_bpb_399plus", "A_bpb_400minus", "B_bpb_mean", "B_bpb_399plus", "B_bpb_400minus", "D_qualification",
                  "charged_B_wall_s", "end_to_end_wall_s", "ordinary_B_updates", "extra_B_updates", "optimizer_B_updates", "peak_host_bytes", "peak_device_bytes",
                  "replay_payload_bytes", "replay_allocated_bytes", "cpu_fit_evidence", "R_minus_N", "R_minus_C", "promotion"]


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    preset = json.loads(PRESET.read_text(encoding="utf-8"))
    pins = verify_base_files()
    synthetic = core_k1.windows()
    k1_audit = summarize_conflicts(synthetic)
    witness = prose_witness()
    registration = source_registration()
    report = {
        "status": "STOPPED BEFORE TRAINING / NOT RUN",
        "promotion": "UNASSESSED", "R_minus_N": "UNASSESSED", "R_minus_C": "UNASSESSED",
        "base_commit": BASE, "k9_reference_commit": K9,
        "pinned_base_file_sha256": pins, "preset_sha256": hash_bytes(PRESET.read_bytes()),
        "reasons": [
            "K1 is a synthetic periodic oracle; K1/K9 have no immutable real-byte data pin and no held-out panels.",
            "K1 cross-entropy supervises every reset-local position, including the one-byte context. Real prose can assign different true next bytes to the same effective prefix; the original checker rejects them. Keeping the source fixed and dropping/relabeling/masking contradictory targets would violate v2 or change the learning objective.",
            "The only documented full-scale real-byte recipe is not an immutable paired source; its original chassis is missing. Substituting the exploratory port would change the trainer. No independently sourced D shard can be identified as eligible without the fixed source and its ordered manifest.",
        ],
        "evidence": {
            "K1_generated_patterns_per_stream": {key: len(rows) for key, rows in synthetic.items()},
            "K1_train_eval_pattern_overlap_per_stream": {key: len(set(rows)) for key, rows in synthetic.items()},
            "K1_context_bytes": core_k1.M["context"], "K1_loss_rule": "F.cross_entropy(logits.reshape(-1, ml.VOCAB), x[:,1:].reshape(-1))",
            "K1_conflict_audit": k1_audit, "diagnostic_witness_file": "causal-prefix-witness.json",
            "reference_chassis_train_py_exists_in_checkout": (HERE / "train.py").exists(),
        },
        "actual_training_updates": 0, "actual_scored_seeds": 0, "gpu_profile_attempted": False,
        "data_registration_file": "source-registration.json", "results_file": "results-not-run.csv",
        "note": "Diagnostic text is not the required corpus, not independent background, and not an observed K11 retention result. A zero-conflict verified fixture or amended spec is needed. No model PASS or KILL inference."
    }
    write_json(out / "preflight.json", report)
    write_json(out / "causal-prefix-witness.json", witness)
    write_json(out / "source-registration.json", registration)
    (out / "preset.json").write_bytes(PRESET.read_bytes())
    with (out / "results-not-run.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        for seed in preset["seed_order"]:
            for arm in preset["arm_order_by_seed"][str(seed)]:
                writer.writerow({"seed": seed, "arm": arm, "status": "NOT RUN", "promotion": "UNASSESSED",
                                 "R_minus_N": "UNASSESSED", "R_minus_C": "UNASSESSED"})
    print("STOPPED BEFORE TRAINING; all 9 arm/seed rows NOT RUN")
    print("K1 synthetic conflicts:", k1_audit["inconsistent_assignments"])
    print("Diagnostic true-prose conflicts:", witness["all_windows"]["inconsistent_assignments"])
    print("First-batch diagnostic conflicts (seed, total, length-1):",
          [(r["seed"], r["inconsistent_assignments"], r["inconsistent_by_prefix_length"]["1"]) for r in witness["first_batch_diagnostics"]])
    print("No registered A/B/D; no score, model shape or T4 estimate. See source-registration.json.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="fresh output directory")
    run(parser.parse_args().out)


if __name__ == "__main__":
    main()
