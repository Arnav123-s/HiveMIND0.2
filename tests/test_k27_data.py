import os
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from training.experiments.k27 import data


@pytest.fixture
def fixture_archive(tmp_path, monkeypatch):
    def make(*, short=None, copy=False, duplicate=False):
        archive = tmp_path / "fixture.zip"
        index = []
        with ZipFile(archive, "w", ZIP_DEFLATED) as corpus:
            for i, domain in enumerate(data.DOMAINS):
                for j in range(12):
                    name = f"{i}/{j}"
                    index.append(f"{'0/0' if duplicate and j == 8 else name} {domain}")
                    token = "0/0" if copy and i == 0 and j == 8 else name
                    count = 1 if short == ("train" if j < 8 else "probe") else 2500
                    corpus.writestr("brown/" + name, (token + "/nn ").encode() * count)
            corpus.writestr("brown/cats.txt", "\n".join(index))
        monkeypatch.setattr(data, "ARCHIVE_SHA", sha256(archive.read_bytes()).hexdigest())
        return archive
    return make


def test_contiguous_fresh_tape_and_probe_geometry(fixture_archive):
    sessions, panels = data.load(fixture_archive())
    assert len(sessions) == 400 and len(panels) == 5
    assert len(sessions[0]) == 1025 and all(len(s) == 769 for s in sessions[1:])
    for i, panel in enumerate(panels):
        part = sessions[i * 80:(i + 1) * 80]
        assert all(x[-1] == y[0] for x, y in zip(part, part[1:]))
        tape = part[0][:1] + b"".join(s[1:] for s in part)
        docs = [(f"{i}/{j} ".encode() * 2500).strip() for j in range(12)]
        assert tape == b"\n".join(docs[:8])[:len(tape)]
        assert panel == b"\n".join(docs[8:])[:256 * 129]


def test_archive_digest_and_registered_split(tmp_path):
    path = tmp_path / "bad.zip"
    path.write_bytes(b"bad archive")
    with pytest.raises(ValueError, match="hash"):
        data.load(path)
    if "K27_ARCHIVE" in os.environ:
        sessions, panels = data.load(Path(os.environ["K27_ARCHIVE"]))
        assert sha256(b"".join(s[1:] for s in sessions)).hexdigest() == (
            "bc821b94749eea2731c6d1f2f568c0aef1c439f71f3ae5dfb28cc6910eb8b5a8")
        assert sha256(b"".join(panels)).hexdigest() == (
            "12619aec7b1d24683fcfa74a78f054b6206d932ff41c7551a1c4afe1ee365a3b")


@pytest.mark.parametrize("options, reason", [
    (dict(short="train"), "training stream"),
    (dict(short="probe"), "short Brown probe"),
    (dict(duplicate=True), "duplicate"),
    (dict(copy=True), "128-byte run"),
])
def test_reject_incomplete_or_overlapping_data(fixture_archive, options, reason):
    with pytest.raises(ValueError, match=reason):
        data.load(fixture_archive(**options))
