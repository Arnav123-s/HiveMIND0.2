"""Exercise both standalone publication paths without loading the model."""
import ctypes
import errno
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from training.experiments import store_io


def test_win32_lock_is_stable_across_head_replacements(tmp_path, monkeypatch):
    monkeypatch.setattr(store_io, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setitem(sys.modules, "fcntl", None)
    locking = Mock(side_effect=[OSError(errno.EDEADLK, "busy"), None, None])
    crt = SimpleNamespace(locking=locking, LK_LOCK=1, LK_UNLCK=0)
    monkeypatch.setitem(sys.modules, "msvcrt", crt)
    pending = tmp_path / ".pending-sw9-aborted"
    pending.touch()
    with pytest.raises(KeyboardInterrupt):
        with store_io.locked(tmp_path):
            assert not pending.exists()
            fd = locking.call_args.args[0]
            assert os.path.samestat(os.fstat(fd), (tmp_path / ".lock").stat())
            (tmp_path / "HEAD").write_bytes(b"complete")
            raise KeyboardInterrupt
    assert locking.call_args_list == [call(fd, 1, 1), call(fd, 1, 1), call(fd, 0, 1)]
    assert (tmp_path / ".lock").exists()
    locking.side_effect = PermissionError(errno.EACCES, "denied")
    with pytest.raises(PermissionError):
        with store_io.locked(tmp_path):
            pytest.fail("entered a store without its lock")


def test_win32_publication_closes_before_readback_and_move(tmp_path, monkeypatch):
    folder = tmp_path / "local checkpoint Δ"
    folder.mkdir()
    target = folder / "HEAD"
    target.write_bytes(b"old")
    handles = []

    def write(file):
        handles.append(file)
        file.write(b"new")

    def verify(path):
        assert handles[-1].closed and path.read_bytes() == b"new"
        return "verified"

    def move(source, destination, flags):
        assert handles[-1].closed and Path(destination) == target
        if flags == 0x8:  # write-through only, destination already exists
            return False
        assert flags == 0x9
        os.replace(source, destination)
        return True

    kernel = SimpleNamespace(MoveFileExW=Mock(side_effect=move))
    monkeypatch.setattr(store_io, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel), raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 183, raising=False)
    monkeypatch.setattr(ctypes, "WinError", lambda code: FileExistsError(code), raising=False)
    with pytest.raises(FileExistsError):
        store_io.write_atomic(target, write, verify, replace=False)
    assert target.read_bytes() == b"old"
    assert store_io.write_atomic(target, write, verify) == "verified"
    assert target.read_bytes() == b"new"
    assert list(folder.iterdir()) == [target]


def test_no_clobber_or_partial_publication(tmp_path):
    target = tmp_path / "checkpoint.npz"
    with store_io.locked(tmp_path):
        store_io.write_atomic(target, lambda f: f.write(b"old"), Path.read_bytes, replace=False)
        with pytest.raises(FileExistsError):
            store_io.write_atomic(target, lambda f: f.write(b"new"), Path.read_bytes, replace=False)
        with pytest.raises(ValueError, match="invalid"):
            store_io.write_atomic(target, lambda f: f.write(b"invalid"), lambda p: int(p.read_bytes()))
        assert target.read_bytes() == b"old"
        assert not list(tmp_path.glob(".pending-*"))
