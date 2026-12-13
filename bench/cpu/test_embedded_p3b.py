"""Authenticate the private image and exercise it without the build tree."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from embed_p3b import generate
from p3b_gate import HASHES, prepare
from portable import executable_path


@pytest.fixture(scope="module")
def export():
    if "P3B" not in os.environ:
        pytest.skip("private P3b build required")
    return Path(os.environ["P3B"])


def test_reject_changed_runner_before_generation(export, tmp_path):
    # Even data that will never be linked or executed must authenticate.
    for name in ("p3b_hashes.txt", "p3b_summary.json", *HASHES):
        shutil.copyfile(export / name, tmp_path / name)
    (tmp_path / "p3b_run.py").write_text("raise AssertionError('never import')\n")
    out = tmp_path / "image.cpp"
    with pytest.raises(ValueError, match="p3b_run.py SHA-256"):
        generate(tmp_path, out)
    assert not out.exists()


def test_relocated_native_image_and_external_parity(export, tmp_path):
    binary = Path(shutil.copy2(executable_path("binary_engine"), tmp_path))
    empty = tmp_path / "empty"
    empty.mkdir()

    def call(*args, ok=True):
        proc = subprocess.run([binary, "--threads", "1", *args], cwd=empty,
                              capture_output=True, text=True, env={"OMP_NUM_THREADS": "1"})
        assert proc.returncode == (0 if ok else 1), proc.stderr
        return proc.stdout if ok else proc.stderr

    assert HASHES["p3b_packed_weights.bin"] in call("--plan")
    assert not list(empty.iterdir())
    assert "required" in call("--plan", "--packed", "missing", ok=False)
    assert "SHA-256 mismatch" in call("--plan", "--expected-sha256", "0"*64, ok=False)
    assert "RAM cap" in call("--plan", "--ram-cap-bytes", "1", ok=False)
    shared = tmp_path / "shared.bin"
    prepare(export, shared)
    paths = ("--packed", export / "p3b_packed_weights.bin",
             "--scales", export / "p3b_scales.json", "--shared", shared)
    rows = []
    for i, source in enumerate(((), paths)):
        dest = tmp_path / f"run-{i}.json"
        call(*source, "--held", export / "p3b_eval_slice.bin", "--eval-bpb",
             "--bpb-blocks", "1", "--json-out", dest)
        rows.append(json.loads(dest.read_text()))
    for key in ("packed_sha256", "held_out_logits_sha256", "held_out_total_nll"):
        assert rows[0][key] == rows[1][key]
    assert len(rows[0]["held_out_logits_sha256"]) == 64
