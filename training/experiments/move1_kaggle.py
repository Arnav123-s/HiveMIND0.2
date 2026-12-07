"""Kaggle orchestration: provenance, exact prior control, durable snapshots.

The experiment itself is move1_consensus.py, not duplicated in the notebook.
No training data, checkpoint, or credential is sent anywhere unless the user
explicitly supplies an existing private checkpoint dataset ID.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

from training.experiments import move1_consensus as screen

REPO = Path(__file__).resolve().parents[2]
ARCHIVE = "move1-state.tar.gz"
SOURCE = screen.REPORTS / "move1-consensus.json"
SOURCE_WEIGHTS = screen.REPORTS / "move1-consensus-best-completed-A-sub-101.pt"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def artifact_name(name):
    return name in {"manifest.json", "pilot.json", "pilot.pt"} or bool(
        re.fullmatch(r"(sub|add|mul)-(101|202|303|404|505)-[ABCD]\.(json|pt)", name))


def seed_prior(scratch, output, *, reuse_control, source=SOURCE, source_weights=SOURCE_WEIGHTS):
    """Keep all 15 original records verbatim as values; never retune the pilot."""
    original = json.loads(source.read_text())
    control = [c for c in original["cells"] if c["arm"] == "A"]
    expected = {(task, seed) for task in screen.TASKS for seed in screen.SEEDS}
    if (len(control) != len(expected) or
            {(c["task"], c["seed"]) for c in control} != expected or
            any(c["steps"] != screen.STANDARD["steps"] for c in control) or
            original["standard"] != screen.STANDARD):
        raise ValueError("archived control is not the complete standard 15-cell arm")
    pilot = original["pilot"]
    if pilot["cap"] != 569:
        raise ValueError("the precommitted pilot cap must remain 569")
    output.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    archived = output / "move1-consensus-cloud-control.json"
    shutil.copyfile(source, archived)

    def seed_json(path, value):
        if path.exists():
            if json.loads(path.read_text()) != value:
                raise ValueError(f"resume conflicts with archived record: {path}")
        else:
            screen.atomic_json(path, value)

    seed_json(scratch / "pilot.json", pilot)
    if reuse_control:
        for c in control:
            seed_json(scratch / f"{c['task']}-{c['seed']}-A.json", c)
        # Only representative A/101/sub weights are needed for best-arm
        # selection. The A journals are already complete and never resumed.
        path = scratch / "sub-101-A.pt"
        if path.exists():
            if digest(path) != digest(source_weights):
                raise ValueError("representative archived control checkpoint differs")
        else:
            shutil.copyfile(source_weights, path)
    return original


def backup_tar(scratch, destination):
    """Snapshot complete atomic files using open descriptors (no partial .tmp)."""
    tmp = destination.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz", compresslevel=3) as tar:
        for path in sorted(scratch.iterdir()):
            if not path.is_file() or not artifact_name(path.name):
                continue
            with path.open("rb") as f:
                stat = os.fstat(f.fileno())
                member = tarfile.TarInfo(name=path.name)
                member.size, member.mtime = stat.st_size, stat.st_mtime
                tar.addfile(member, f)
    os.replace(tmp, destination)
    return destination


def restore_tar(source, scratch):
    """Restore a user-selected snapshot; reject paths, symlinks, and conflicts."""
    scratch.mkdir(parents=True, exist_ok=True)
    with tarfile.open(source, "r:gz") as tar:
        members = tar.getmembers()
        names = [m.name for m in members]
        if (len(names) != len(set(names)) or "manifest.json" not in names or
                any(not m.isfile() or not artifact_name(m.name) for m in members)):
            raise ValueError("unexpected or unsafe checkpoint archive")
        for member in members:
            destination = scratch / member.name
            temporary = scratch / (member.name + ".restore")
            with tar.extractfile(member) as reader, temporary.open("wb") as writer:
                shutil.copyfileobj(reader, writer)
            if destination.exists():
                if digest(destination) != digest(temporary):
                    temporary.unlink()
                    raise ValueError(f"restore would overwrite different file: {destination}")
                temporary.unlink()
            else:
                os.replace(temporary, destination)


def dataset_download(dataset, scratch):
    """A pre-created private Kaggle dataset may initially contain a placeholder."""
    with tempfile.TemporaryDirectory() as temp:
        subprocess.run(["kaggle", "datasets", "download", "-d", dataset,
                        "-p", temp, "--unzip"], check=True, timeout=600)
        archive = Path(temp) / ARCHIVE
        if archive.exists():
            restore_tar(archive, scratch)
            return True
        return False


def dataset_upload(dataset, archive):
    """Update an existing private dataset; never create or publish a public one."""
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        shutil.copyfile(archive, path / ARCHIVE)
        (path / "dataset-metadata.json").write_text(json.dumps({"id": dataset}) + "\n")
        subprocess.run(["kaggle", "datasets", "version", "-p", temp, "-m",
                        "Move1 atomic checkpoint snapshot"], check=True, timeout=600)


def gpu_preflight():
    """Fail before the grid if the CUDA scorer disagrees with scalar forwards."""
    import torch
    from training.experiments import micro_lab as lab
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU accelerator; CPU fallback is disabled")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(401)
    tr = lab.BiVote(lab.Tiny(), ortho=True, gamma=.98)
    batches = [lab.make_batch("sub", random.Random(i), screen.STANDARD["bs"])
               for i in range(4)]
    scorer = screen.ExactScorer(tr, batches, "cuda")
    coordinates = [(i, r, c) for i in range(len(tr.layers))
                   for r, c in ((0, 0), (1, 2), (2, 1))]
    scalar = [scorer.delta(c) for c in coordinates]
    batched = scorer.deltas(coordinates)
    maximum = max(abs(a-b) for a, b in zip(scalar, batched))
    if maximum > 2e-5 or any((a < 0) != (b < 0) for a, b in zip(scalar, batched)):
        raise RuntimeError(f"CUDA exact scoring preflight disagreed: max error {maximum}")
    print(f"CUDA scorer preflight: {len(coordinates)} flips, same sign, max delta error {maximum:.3g}", flush=True)
    return dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0),
                cpu_capability=torch.backends.cpu.get_cpu_capability(),
                preflight_max_abs_delta_error=maximum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="Kaggle working directory, not the cloned repo")
    parser.add_argument("--resume", type=Path, help="prior move1-state.tar.gz")
    parser.add_argument("--dataset", help="existing PRIVATE Kaggle dataset owner/slug")
    parser.add_argument("--rerun-control", action="store_true",
                        help="fresh Kaggle A results; original A stays in cloud-control JSON")
    parser.add_argument("--hours", type=float, default=10)
    parser.add_argument("--backup-minutes", type=float, default=60)
    args = parser.parse_args()
    if args.hours <= 0 or args.backup_minutes <= 0:
        parser.error("positive session duration and backup cadence required")
    if args.dataset and not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", args.dataset):
        parser.error("dataset must be owner/slug")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    args.scratch.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.resume:
        restore_tar(args.resume, args.scratch)
    elif args.dataset and not (args.scratch / "manifest.json").exists():
        dataset_download(args.dataset, args.scratch)

    cwd = REPO
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, text=True).strip()
    runtime = gpu_preflight()
    match_runtime = {k: v for k, v in runtime.items() if k != "preflight_max_abs_delta_error"}
    manifest = dict(source_revision=revision, reuse_control=not args.rerun_control,
                    archived_control_sha256=digest(SOURCE), pilot_cap=569,
                    runtime=match_runtime, standard=screen.STANDARD, arms=list(screen.ARMS),
                    tasks=list(screen.TASKS), seeds=list(screen.SEEDS))
    manifest_path = args.scratch / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous != manifest:
            raise ValueError(f"Resume manifest mismatch. Use original commit {previous['source_revision']}, "
                             "same accelerator/PyTorch and control reuse mode; do not mix runs.")
    else:
        if any(artifact_name(p.name) for p in args.scratch.iterdir()):
            raise ValueError("existing journals without a manifest; use an empty scratch directory")
        screen.atomic_json(manifest_path, manifest)

    reports = args.output / "training" / "reports"
    prior = seed_prior(args.scratch, reports, reuse_control=not args.rerun_control)
    result_path = reports / "move1-consensus.json"
    archive = args.output / ARCHIVE
    command = [sys.executable, "-u", "-m", "training.experiments.move1_consensus",
               "--scratch", str(args.scratch), "--output", str(result_path), "--device", "cuda"]

    def consolidate():
        subprocess.run(command + ["--report-only"], cwd=cwd, check=True)
        result = json.loads(result_path.read_text())
        result["execution"] = dict(manifest=manifest, cuda_preflight=runtime,
                                   preserved_control_file="move1-consensus-cloud-control.json")
        if args.rerun_control:
            result["archived_control_cells"] = prior["cells"]
        screen.atomic_json(result_path, result)
        report = result_path.with_suffix(".md")
        note = ("## Execution provenance\n\n"
                f"Source commit: `{revision}`. Kaggle GPU: {runtime['gpu']}, "
                f"PyTorch {runtime['torch']}. "
                + ("All 15 archived Cloud CPU control records are included unchanged in the paired grid; "
                   "only B/C/D are newly run. Because the training host/PyTorch may differ from Cloud, "
                   "rerun control on the same Kaggle runtime if results are near a bar. "
                   if not args.rerun_control else
                   "All four arms are freshly run on Kaggle; the original Cloud control is separately archived. ")
                + "The CPU trainer is unchanged; CUDA accelerates the exact scorer. "
                "Resume checks source revision, backend, seed set and reuse mode.\n\n")
        report.write_text(report.read_text().replace("## Disclaimer\n", note + "## Disclaimer\n"))

    def snapshot(*, upload):
        consolidate()
        backup_tar(args.scratch, archive)
        if upload and args.dataset:
            dataset_upload(args.dataset, archive)
        print(f"Saved {archive} ({archive.stat().st_size / 2**20:.1f} MiB)", flush=True)

    # Test backup access before starting expensive GPU work.
    snapshot(upload=bool(args.dataset))
    start = time.monotonic()
    deadline = start + args.hours * 3600
    next_backup = start + args.backup_minutes * 60
    child = subprocess.Popen(command + ["--no-publish"], cwd=cwd)
    timed_out = False
    try:
        while child.poll() is None:
            if time.monotonic() >= deadline:
                timed_out = True
                print("Session budget reached; saving the latest atomic checkpoints.", flush=True)
                break
            if time.monotonic() >= next_backup:
                snapshot(upload=bool(args.dataset))
                next_backup = time.monotonic() + args.backup_minutes * 60
            time.sleep(5)
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        snapshot(upload=bool(args.dataset))
    result = json.loads(result_path.read_text())
    print(f"{result['completed_cells']}/60 complete. Results: {result_path}", flush=True)
    if child.returncode and not timed_out:
        raise SystemExit(child.returncode)


if __name__ == "__main__":
    main()
