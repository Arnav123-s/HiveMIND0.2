"""S-W19 pinned workers, parity checks and paired T4 judging.

The command line only runs CPU parity. Colab calls the three stages explicitly.
"""
import argparse
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

import numpy as np

BASE = "4e8c4dad75a28b2b113fc7ec44c1207f00132073"
REPO = Path(__file__).resolve().parents[2]
EXP = "training/experiments"
SOURCES = ("train.py", "fp16_matmul.py", "speed_w1_race.py", "speed_w3_race.py")
FUSION = ("bivote_fuse.py", "bivote_fuse_cpu.c", "bivote_fuse_triton.py")
PLAN = ((0, "AB"), (1, "BA"), (2, "AB"))
SPEED_LINE, QUALITY_LINE = 1.04, .01
FIELDS = ("evidence_sha256", "packed_bits_sha256", "flips", "rng_sha256",
          "draws_sha256", "governor_sha256")


def git(*args):
    return subprocess.check_output(["git", "-C", REPO, *args])


def save(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def compare(a, b, left, right):
    """Every step is hashed. Also count final differences directly."""
    if len(a["checkpoints"]) != 201 or len(b["checkpoints"]) != 201:
        raise ValueError("Missing parity checkpoints")
    mismatches = {}
    for field in FIELDS:
        mismatches[field] = [i for i, (x, y) in enumerate(zip(a["checkpoints"], b["checkpoints"]))
                             if x[field] != y[field]]
    for row in (a, b):
        if not all(step["draws_sha256"] for step in row["checkpoints"][1:]):
            raise ValueError("Missing rounding draw trace")
    with np.load(left) as x, np.load(right) as y:
        for key in ("evidence", "packed_bits", "rng"):
            if x[key].shape != y[key].shape or x[key].dtype != y[key].dtype:
                raise ValueError(f"State layout changed for {key}")
        xor = x["packed_bits"] ^ y["packed_bits"]
        diffs = dict(evidence_entries=int(np.count_nonzero(x["evidence"] != y["evidence"])),
                     packed_bit_bytes=int(np.count_nonzero(xor)),
                     logical_bits=int(np.unpackbits(xor).sum()),
                     flip_total_delta=b["flips"] - a["flips"],
                     rng_bytes=int(np.count_nonzero(x["rng"] != y["rng"])))
    initial = a["initial_sha256"] == b["initial_sha256"]
    ok = initial and not any(mismatches.values()) and not any(diffs.values())
    return dict(status="PASS" if ok else "FAIL", checkpoints=201, initial_state_equal=initial,
                mismatches=mismatches, final_differences=diffs)


def validate(row, mode, arm, seed, candidate):
    cpu = mode in ("cpu", "cpu_plain")
    exact = cpu or mode == "parity"
    updates = 200 if exact else (105 if mode == "timing" else 2000)
    expected = dict(mode=mode, seed=seed, arm=arm, revision=BASE if arm == "A" else candidate,
                    status="DONE", attempted=updates, updates=updates,
                    nan_events=0, inf_events=0, overflow_events=0,
                    geometry=[12, 64, 32, 4] if cpu else [12, 768, 512, 12],
                    binary_weights=589824 if cpu else 84934656, tensor_cores=not cpu,
                    margin_gate=mode != "cpu_plain", device_stats=mode != "cpu_plain",
                    backend=("native_cpu" if cpu else "triton_cuda") if arm == "B" else "eager",
                    loss_scale=1 if cpu else 256)
    if exact:
        expected.update(fused_calls=9600 if arm == "B" else 0, draw_tensors=9600,
                        draw_values=expected["binary_weights"] * 200)
    elif mode == "timing":
        expected.update(warmup=5, timed=100)
    else:
        expected.update(train_targets=12288000, held_targets=131072)
    for key, value in expected.items():
        if row[key] != value:
            raise ValueError(f"{mode}/{seed}/{arm}: invalid {key} = {row[key]}")
    flags = row["flags"]
    if (flags["deterministic"] != exact or flags["cudnn_deterministic"] != exact
            or flags["cublas"] != (":4096:8" if exact else None) or flags["warn_only"]
            or flags["cudnn_benchmark"] or flags["fp32_matmul_precision"] != "highest"):
        raise ValueError("Invalid worker math flags")
    if not cpu:
        env = row["runtime"]
        if ("T4" not in env["gpu"] or env["capability"] != [7, 5] or not env["gpu_uuid"]
                or flags["fp16_probe"]["overflow_probe_observed"] != 23_040_000.):
            raise ValueError("Unverified T4 or FP32 accumulation")
    if not exact:
        metric = row["ms_per_step" if mode == "timing" else "held_bpb"]
        if not math.isfinite(metric) or metric <= 0:
            raise ValueError("Missing or non-finite trial metric")


def paired(rows, mode, candidate):
    if mode not in ("timing", "quality") or len(rows) != 6:
        raise ValueError("Expected all three pairs")
    fields = ("fixture_sha256",) if mode == "timing" else (
        "corpus_sha256", "train_prefix_sha256", "held_sha256")
    pairs = []
    for i, (seed, order) in enumerate(PLAN):
        trials = rows[2*i:2*i+2]
        for row, arm in zip(trials, order):
            validate(row, mode, arm, seed, candidate)
            for k in (*fields, "runtime", "flags"):
                if not row[k] or row[k] != rows[0][k]:
                    raise ValueError(f"Different or missing {k}")
        a, b = sorted(trials, key=lambda r: r["arm"])
        if not a["initial_sha256"] or a["initial_sha256"] != b["initial_sha256"]:
            raise ValueError("Unmatched initial state")
        pair = dict(seed=seed, order=order)
        if mode == "timing":
            x, y = a["ms_per_step"], b["ms_per_step"]
            pair.update(A_ms=x, B_ms=y, saved_ms=x-y, speedup=x/y)
        else:
            x, y = a["held_bpb"], b["held_bpb"]
            pair.update(A_bpb=x, B_bpb=y, delta_bpb=y-x)
        pairs.append(pair)
    if mode == "timing":
        speed = statistics.median(p["speedup"] for p in pairs)
        return dict(pairs=pairs, median_paired_speedup=speed, minimum=SPEED_LINE,
                    status="PASS" if speed >= SPEED_LINE else "FAIL")
    # Keep the inclusive decimal boundary inclusive even for e.g. 2.02 - 2.01.
    a, b = (sum(Decimal(str(p[k])) for p in pairs) for k in ("A_bpb", "B_bpb"))
    ok = abs(b-a) <= len(pairs) * Decimal(str(QUALITY_LINE))
    return dict(pairs=pairs, A_mean_bpb=float(a/3), B_mean_bpb=float(b/3),
                delta_mean_bpb=float((b-a)/3), absolute_limit=QUALITY_LINE,
                status="PASS" if ok else "FAIL")


class Race:
    def __init__(self, candidate, out):
        self.candidate = git("rev-parse", "--verify", candidate + "^{commit}").decode().strip()
        git("merge-base", "--is-ancestor", BASE, self.candidate)
        self.out = Path(out).resolve()
        self.out.mkdir(parents=True, exist_ok=False)
        self.summary = dict(control=BASE, candidate=self.candidate, decision="PENDING",
                            health=dict(nan_events=0, inf_events=0, overflow_events=0))
        self.runtime = None
        self.write()

    def write(self):
        save(self.out / "summary.json", self.summary)

    def worker(self, mode, arm, seed, work, data=None, corpus_sha=None):
        revision = BASE if arm == "A" else self.candidate
        name = f"{mode}-{seed}-{arm}"
        folder = work / name
        folder.mkdir()
        hashes = {}
        # Even lazy imports and the C compiler see only this arm's Git objects.
        for file in (*SOURCES, *(() if arm == "A" else FUSION), "speed_w19_worker.py"):
            sha = self.candidate if file == "speed_w19_worker.py" else revision
            source = git("show", f"{sha}:{EXP}/{file}")
            (folder / file).write_bytes(source)
            hashes[file] = hashlib.sha256(source).hexdigest()
        output = self.out / (name + ".json")
        trial = dict(mode=mode, seed=seed, arm=arm, revision=revision, source_sha256=hashes,
                     corpus_sha256=corpus_sha)
        request = dict(trial=trial, out=str(output), scratch=str(work / (arm + ".npz")),
                       data=str(data) if data else None)
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        env.pop("TRITON_INTERPRET", None)
        env.pop("CUBLAS_WORKSPACE_CONFIG", None)
        if mode in ("cpu", "cpu_plain", "parity"):
            env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        print(name, revision, flush=True)
        proc = subprocess.run([sys.executable, "speed_w19_worker.py", json.dumps(request)],
                              cwd=folder, env=env)
        if proc.returncode:
            self.summary.update(decision="STOP", failed_worker=name)
            if output.exists():
                failed = json.loads(output.read_text())
                if failed["status"] == "NONFINITE":
                    self.summary.update(decision="DROP", numerical_failure=name)
                    for key in self.summary["health"]:
                        self.summary["health"][key] += failed[key]
            self.write()
            proc.check_returncode()
        row = json.loads(output.read_text())
        validate(row, mode, arm, seed, self.candidate)
        if self.runtime is None:
            self.runtime = row["runtime"]
        if row["runtime"] != self.runtime or row["corpus_sha256"] != corpus_sha:
            raise ValueError("Device, runtime or corpus changed during this run")
        return row

    def finish_stage(self, mode, result):
        self.summary[mode] = result
        if result["status"] != "PASS":
            self.summary["decision"] = "DROP"
        elif mode == "quality":
            self.summary["decision"] = "KEEP"
        self.write()
        print(json.dumps(result, indent=2), flush=True)
        if result["status"] != "PASS":
            raise RuntimeError(f"DROP at {mode}, see {self.out}")

    def parity(self, mode="parity"):
        if (mode not in ("cpu", "cpu_plain", "parity")
                or self.summary["decision"] != "PENDING" or mode in self.summary):
            raise ValueError("Start a fresh run for a new parity check")
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            a = self.worker(mode, "A", 0, work)
            checks = {}
            for arm, key in (("OFF", "default_off"), ("B", "fused")):
                b = self.worker(mode, arm, 0, work)
                if not a["fixture_sha256"] or a["fixture_sha256"] != b["fixture_sha256"]:
                    raise ValueError("Unpaired parity fixture")
                checks[key] = compare(a, b, work / "A.npz", work / (arm + ".npz"))
                if checks[key]["status"] != "PASS":
                    break
        ok = len(checks) == 2 and all(c["status"] == "PASS" for c in checks.values())
        self.finish_stage(mode, dict(status="PASS" if ok else "FAIL", **checks,
                                     fixture_sha256=a["fixture_sha256"], final=a["checkpoints"][-1]))

    def pairs(self, mode, data=None):
        if (mode not in ("timing", "quality") or mode in self.summary
                or self.summary["decision"] != "PENDING"
                or self.summary.get("parity", {}).get("status") != "PASS"
                or (mode == "quality" and self.summary.get("timing", {}).get("status") != "PASS")):
            raise RuntimeError("Run parity, timing and quality once each, in order")
        sha = None
        if mode == "quality":
            data = Path(data).resolve()
            if data.stat().st_size != 350_000_000:
                raise ValueError("Expected W3's 350 MB stream")
            with data.open("rb") as f:
                sha = hashlib.file_digest(f, "sha256").hexdigest()
            self.summary["corpus_sha256"] = sha
            self.write()
        rows = []
        with tempfile.TemporaryDirectory() as temp:
            for seed, order in PLAN:
                for arm in order:
                    row = self.worker(mode, arm, seed, Path(temp), data, sha)
                    rows.append(row)
                    print({k: row[k] for k in ("ms_per_step", "held_bpb", "flips") if k in row})
                if rows[-1]["initial_sha256"] != rows[-2]["initial_sha256"]:
                    raise RuntimeError("Mismatched pair")
        self.finish_stage(mode, paired(rows, mode, self.candidate))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", default="HEAD")
    parser.add_argument("--out", type=Path, required=True, help="New CPU receipt directory")
    args = parser.parse_args()
    run = Race(args.candidate, args.out)
    run.parity("cpu")
    run.parity("cpu_plain")
    run.summary.update(cpu_parity="PASS", decision="T4_NOT_RUN")
    run.write()
    print("FP32 CPU PARITY PASS", run.out)
