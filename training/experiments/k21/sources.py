"""Materialize the verified Wave 3 trainer and K13 corpus verifier in a private directory."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

HERE = Path(__file__).resolve().parent
SPEC = HERE.parents[2] / "docs/k21-binary-training-dynamics.md"
PINS = {
    "d2504bd18a9e3daea19390fd52615a4c3f104c80": ("codex/chassis-steps-mode", "train.py"),
    "a892d0747f0e7b2d2aba0c06590d3c2b1a408e5b": (
        "core/k13-switch-retention",
        "k13/__init__.py k13/data.py k13/config.py k13/verdict.py core_k11_corpus_manifest.json"),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def inputs():
    git = ["git", "-C", str(HERE)]
    for commit, (branch, names) in PINS.items():
        if subprocess.run(git + ["cat-file", "-e", commit + "^{commit}"],
                          stderr=subprocess.DEVNULL).returncode:
            subprocess.run(git + ["fetch", "--no-tags", "origin", branch], check=True)
        for name in names.split():
            yield name, subprocess.check_output(git + ["show", commit + ":training/experiments/" + name])


def treatment(raw):
    # Insert one call in a separate import. No monkey patch or edit to the control.
    anchor = b"                gt = (-gv / rms).clamp(-3, 3)\n"
    if raw.count(anchor) != 1 or sha(raw) != "7a82aa16e3a8aed1ef8e97e6f13e59964b951975c3108f457108390b037e4521":
        raise ValueError("unexpected BiVote source")
    call = b"                redistribute(gt, self.alpha[i], self.alpha_0[i])\n"
    return b"from dynamics import redistribute\n" + raw.replace(anchor, anchor + call)


def prepare(root):
    files = dict(inputs())
    files["adapted.py"] = treatment(files["train.py"])
    for name, data in files.items():
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    os.environ["PYTHONPATH"] = str(root)
    sys.path.insert(0, str(root))
    from k13 import config
    os.environ.pop("K13_MANIFEST", None)
    if not os.getenv("K13_ARCHIVE"):
        archive = root / "gutenberg.zip"
        urllib.request.urlretrieve(config.ARCHIVE_URL, archive)
        os.environ["K13_ARCHIVE"] = str(archive)
    if sha(Path(os.environ["K13_ARCHIVE"]).read_bytes()) != config.ARCHIVE_SHA:
        raise ValueError("incorrect Gutenberg ZIP")
    files.update({p.name: p.read_bytes() for p in HERE.glob("*.py")})
    files[SPEC.name] = SPEC.read_bytes()
    return {name: sha(data) for name, data in files.items()}
