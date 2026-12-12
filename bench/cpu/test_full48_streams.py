"""Offline tests for S-W12b sample independence and order."""
import hashlib
from pathlib import Path

import pytest

import full48_streams as streams


def sample(key):
    return hashlib.shake_256(key.encode()).hexdigest(1050).encode()


def test_any_offset_including_split():
    data = sample("test")[:2049]
    assert streams.independent(data, sample("other"))
    assert not streams.independent(data[1:], b"")
    for i in range(len(data) - 127):
        assert not streams.independent(data, b"x" + data[i:i+128] + b"y")


def test_no_repeated_probe_or_train_window():
    data = sample("test")[:2049]
    for i in (131, 1001, 1465, 1921):
        assert not streams.independent(data[:i] + data[3:131] + data[i+128:], b"")


def test_mixed_order_and_filtering(monkeypatch):
    files = {group.replace("*", str(i)): sample(group + str(i))
             for group in streams.GROUPS for i in range(5)}
    files["Lib/README.py"] = sample("README")
    files["Doc/howto/auto.rst"] = sample("generated")[:1024] + b"DO NOT EDIT" + sample("g")
    files["Objects/short.c"] = b"a"
    files["Modules/old.c"] = sample("old")
    paths = list(files)

    def git(root, cmd, *args):
        if cmd == "ls-tree":
            return "\n".join(paths).encode()
        return files[args[0].split(":")[1]]

    monkeypatch.setattr(streams, "git", git)
    result = streams.select(".", sample("old"))
    paths.reverse()
    assert result == streams.select(".", sample("old"))
    assert len(result) == 25
    for i in range(0, 25, 5):
        block = result[i:i+5]
        assert {Path(row[0]).stem for row in block} <= set("01234")
        assert {Path(row[0]).parent for row in block} == {Path(g).parent for g in streams.GROUPS}
        for path, offset, data in block:
            assert data == files[path][offset:offset+2049]
    paths.remove("Modules/1.c")
    with pytest.raises(ValueError, match="insufficient"):
        streams.select(".", sample("old"))


def test_wrong_slice_rejected(tmp_path):
    held = tmp_path / "held"
    held.write_bytes(sample("wrong"))
    with pytest.raises(ValueError, match="evaluation"):
        streams.prepare(tmp_path, held, tmp_path / "output")
