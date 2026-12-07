import json
from pathlib import Path
import tarfile

import pytest
import torch

from training.experiments import move1_consensus as screen
from training.experiments import move1_kaggle as kaggle


def test_archive_reuses_all_measured_cells_and_preserves_source(tmp_path):
    original = json.loads(kaggle.SOURCE.read_text())
    scratch = tmp_path / "scratch"
    output = tmp_path / "reports"
    kaggle.seed_prior(scratch, output, reuse_control=True)
    assert (output / "move1-consensus-cloud-control.json").read_bytes() == kaggle.SOURCE.read_bytes()
    for c in original["cells"]:
        assert json.loads((scratch / f"{c['task']}-{c['seed']}-A.json").read_text()) == c
    assert len(list(scratch.glob("*-A.json"))) == 15
    assert json.loads((scratch / "pilot.json").read_text()) == original["pilot"]
    assert kaggle.digest(scratch / "sub-101-A.pt") == kaggle.digest(kaggle.SOURCE_WEIGHTS)
    # Repeat is inert; publication can use the representative control weights.
    kaggle.seed_prior(scratch, output, reuse_control=True)
    result = screen.publish(scratch, original["pilot"], output / "results.json")
    assert result["completed_cells"] == 15 and result["status"] == "incomplete"
    assert result["cells"] == original["cells"]
    assert result["provisional_best_arm"] == "A"
    assert torch.load(output / result["provisional_checkpoint"], weights_only=True)["arm"] == "A"
    assert (output / "results.md").read_text().endswith("all paired cells.\n")


def test_fresh_grid_keeps_archive_but_does_not_preseed_cells(tmp_path):
    scratch, output = tmp_path / "scratch", tmp_path / "reports"
    kaggle.seed_prior(scratch, output, reuse_control=False)
    assert len(list(scratch.glob("*-A.json"))) == 0
    assert json.loads((scratch / "pilot.json").read_text())["cap"] == 569
    assert (output / "move1-consensus-cloud-control.json").read_bytes() == kaggle.SOURCE.read_bytes()


def test_backup_round_trip_skips_partial_and_rejects_conflicts(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "manifest.json").write_text('{"source_revision":"test"}')
    (scratch / "sub-101-B.pt").write_bytes(b"checkpoint")
    (scratch / "sub-101-B.pt.tmp").write_bytes(b"unfinished")
    (scratch / "pilot.json").write_text('{"cap":569}')
    archive = tmp_path / "state.tar.gz"
    kaggle.backup_tar(scratch, archive)
    restored = tmp_path / "restored"
    kaggle.restore_tar(archive, restored)
    assert sorted(p.name for p in restored.iterdir()) == ["manifest.json", "pilot.json", "sub-101-B.pt"]
    assert (restored / "sub-101-B.pt").read_bytes() == b"checkpoint"
    kaggle.restore_tar(archive, restored)
    (restored / "sub-101-B.pt").write_bytes(b"different")
    with pytest.raises(ValueError, match="overwrite different"):
        kaggle.restore_tar(archive, restored)


def test_restore_rejects_non_artifact_member(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text("{}")
    archive = tmp_path / "state.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(path, arcname="manifest.json")
        tar.add(path, arcname="../unexpected")
    with pytest.raises(ValueError, match="unsafe checkpoint archive"):
        kaggle.restore_tar(archive, tmp_path / "scratch")


def test_notebook_uses_branch_runner_and_gpu():
    import ast
    path = Path(kaggle.__file__).with_name("move1_consensus_kaggle.ipynb")
    notebook = json.loads(path.read_text())
    code = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    ast.parse(code)
    assert 'BRANCH = "codex/move1-consensus"' in code
    assert 'training.experiments.move1_kaggle' in code
    assert 'git", "clone"' in code
    assert notebook["metadata"]["kaggle"]["accelerator"] == "gpu"
    assert screen.STANDARD["steps"] == 2000 and len(screen.ARMS)*len(screen.TASKS)*len(screen.SEEDS) == 60


def test_full_report_selects_passing_arm_and_first_seed_weights(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    for task in screen.TASKS:
        for seed in screen.SEEDS:
            for arm in screen.ARMS:
                # B passes all bars; D wins subtraction but wrecks addition.
                em = .2
                if task == "sub" and arm in ("B", "D"):
                    em += .05 if arm == "B" else .12
                if task == "add" and arm == "D":
                    em -= .05
                screen.atomic_json(scratch / f"{task}-{seed}-{arm}.json",
                                   dict(task=task, seed=seed, arm=arm, exact_match=em,
                                        flips=1, audit_n=1, audit_harm=0))
    torch.save({"model": {"weight": torch.tensor([1.])}, "config": {"dim": 64}},
               scratch / "sub-101-B.pt")
    pilot = {"cap": 569, "median": 569.5}
    result = screen.publish(scratch, pilot, tmp_path / "result.json")
    assert result["completed_cells"] == 60
    assert result["passing_arms"] == ["B"]
    assert result["best_arm"] == "B"
    weight = torch.load(tmp_path / result["best_checkpoint"], weights_only=True)
    assert weight["seed"] == 101 and weight["arm"] == "B"
