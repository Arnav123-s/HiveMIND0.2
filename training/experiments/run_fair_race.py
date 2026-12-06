"""Paired fixed-step race. Run the smoke gate before any full pair."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SMOKE_SEED = 4101
SMOKE_STEPS = 300
FULL_STEPS = 3084
BYTE_TOLERANCE = 0.02
BPB_BAND = 0.35
ARMS = (("bivote", 768), ("layered", 1088))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signature(data):
    return {"data_sha256": sha(data),
            "code_sha256": {name: sha(HERE / name) for name in
                            ("train.py", "run_binary_chassis.py", "run_fair_race.py")}}


def command(arm, dim, seed, steps, data, out):
    return [sys.executable, str(HERE / "run_binary_chassis.py"),
            "--arm", arm, "--dim", str(dim), "--seed", str(seed),
            "--steps", str(steps), "--layers", "12", "--ctx", "512",
            "--batch", "12", "--gamma", "0.98", "--tau", "64",
            "--votes", "32", "--order", "stream", "--data-file", str(data),
            "--out", str(out), "--race-record"]


def verify_pair(rows, seed, steps, data_sha256):
    if len(rows) != 2:
        raise ValueError("expected exactly one record per arm")
    for row, (arm, dim) in zip(rows, ARMS):
        expected = dict(arm=arm, dim=dim, seed=seed, status="DONE", steps=steps,
                        ctx=512, batch=12, layers_n=12, order="stream", votes=32,
                        gamma=.98, tau=64, route_d=False, fast_sync=False,
                        fast_fp16=False, fast_ns3=False, targets=steps * 12 * 512,
                        data_sha256=data_sha256, held_scored=256 * 512,
                        text_bytes=steps * 12 * 513, linear_weights=144 * dim * dim)
        for key, value in expected.items():
            if row.get(key) != value:
                raise ValueError(f"{arm}: {key} expected {value}, got {row.get(key)}")
        if row.get("margin_gate") or not Path(row["checkpoint"]).is_file():
            raise ValueError(f"{arm}: unlocked configuration or missing checkpoint")
        if not all(math.isfinite(row[k]) for k in ("held_bpb0", "held_bpb")):
            raise ValueError(f"{arm}: non-finite BPB")
        if row["trainer_state_bytes"] != sum(row["state_bytes_breakdown"].values()):
            raise ValueError(f"{arm}: inconsistent byte inventory")
        if row["trainer_state_bytes"] <= 0 or row["flips"] < 0:
            raise ValueError(f"{arm}: invalid state or move count")
    b, t = rows
    for key in ("data_bytes", "train_end", "held_sha256", "text_bytes",
                "stream_passes", "stream_position", "device", "device_name", "torch_version"):
        if b[key] != t[key]:
            raise ValueError(f"pair mismatch: {key}")
    gap = abs(t["trainer_state_bytes"] - b["trainer_state_bytes"]) / b["trainer_state_bytes"]
    if gap > BYTE_TOLERANCE:
        raise ValueError(f"native trainer-state mismatch {gap:.6%} exceeds {BYTE_TOLERANCE:.0%}")
    return gap


def smoke_gate(rows):
    b, t = rows
    if not all(r["held_bpb"] < r["held_bpb0"] for r in rows):
        raise ValueError("smoke failed: both arms must improve from step 0")
    gap = abs(t["held_bpb"] - b["held_bpb"])
    if gap > BPB_BAND:
        raise ValueError(f"smoke failed: BPB gap {gap!r} > {BPB_BAND}")
    return gap


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--data-file", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.smoke and a.seed != SMOKE_SEED:
        ap.error(f"smoke requires seed {SMOKE_SEED}")
    data, root = a.data_file.resolve(), a.out.resolve()
    if not data.is_file() or data.stat().st_size < 2_000_000 + 12 * 512 + 1:
        ap.error("existing raw byte data file with a 2 MB held tail and at least one train batch required")
    sig = signature(data)
    gate = root / "smoke_gate.json"
    steps = SMOKE_STEPS if a.smoke else FULL_STEPS
    if not a.smoke:
        try:
            proof = json.loads(gate.read_text())
            if proof["signature"] != sig:
                raise ValueError("smoke data/code fingerprint differs")
            verify_pair(proof["rows"], SMOKE_SEED, SMOKE_STEPS, sig["data_sha256"])
            smoke_gate(proof["rows"])
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            runtime = {"device": device, "torch_version": str(torch.__version__),
                       "device_name": torch.cuda.get_device_name() if device == "cuda" else "cpu"}
            for key, value in runtime.items():
                if proof["rows"][0][key] != value:
                    raise ValueError(f"full runtime differs from smoke: {key}")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            ap.error(f"full race blocked: passing matching smoke required ({exc})")
    pair = root / f"seed_{a.seed}_steps_{steps}"
    # Never overwrite prior results/checkpoints or accidentally combine attempts.
    pair.mkdir(parents=True, exist_ok=False)
    rows = []
    for arm, dim in ARMS:
        subprocess.run(command(arm, dim, a.seed, steps, data, pair), check=True)
        row = json.loads((pair / "results.jsonl").read_text().splitlines()[-1])
        rows.append(row)
        with (root / "results.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        if row.get("status") != "DONE":
            raise SystemExit(f"{arm} failed; see {pair / 'results.jsonl'}")
    if signature(data) != sig:
        raise SystemExit("data or code changed during pair")
    try:
        byte_gap = verify_pair(rows, a.seed, steps, sig["data_sha256"])
        report = {"seed": a.seed, "steps": steps, "native_byte_relative_gap": byte_gap,
                  "bivote_bpb": rows[0]["held_bpb"], "layered_bpb": rows[1]["held_bpb"]}
        if a.smoke:
            report["smoke_bpb_gap"] = smoke_gate(rows)
            gate.write_text(json.dumps({"signature": sig, "rows": rows}, indent=2) + "\n")
        else:
            for row in rows:
                for key in ("device", "device_name", "torch_version"):
                    if row[key] != proof["rows"][0][key]:
                        raise ValueError(f"full run differs from smoke: {key}")
        print("PAIR", json.dumps(report), flush=True)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
