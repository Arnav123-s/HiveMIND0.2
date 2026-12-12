"""Local filesystem transactions shared by the two standalone stores."""
from contextlib import contextmanager
import errno
import os
from pathlib import Path
import sys
import tempfile


@contextmanager
def _exclusive(folder):
    # Lock an object whose identity survives every replacement of HEAD.
    if sys.platform == "win32":
        import msvcrt
        # Windows allows locking a range past EOF. Never delete the lock file.
        with (folder / ".lock").open("a+b") as lock:
            lock.seek(0)
            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError as exc:
                    # LK_LOCK times out after ten seconds of contention.
                    if exc.errno != errno.EDEADLK:
                        raise
            try:
                yield
            finally:
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)


@contextmanager
def locked(folder):
    with _exclusive(folder):
        for path in folder.glob(".pending-sw9-*"):
            path.unlink()
        yield


def publish(source, target, *, replace=True):
    """Publish a closed, synced file on the same volume."""
    if sys.platform == "win32":
        # There is no directory fsync on Windows. Request write-through
        # from the rename itself, without allowing cross-volume copies.
        import ctypes
        from ctypes import wintypes
        move = ctypes.WinDLL("kernel32", use_last_error=True).MoveFileExW
        move.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD]
        move.restype = wintypes.BOOL
        flags = 0x8 | (0x1 if replace else 0)  # WRITE_THROUGH | REPLACE_EXISTING
        if not move(str(source), str(target), flags):
            raise ctypes.WinError(ctypes.get_last_error())
        return
    if replace:
        os.replace(source, target)
    else:
        os.link(source, target)  # fail atomically if the target exists
    fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_atomic(target, write, verify, *, replace=True):
    """Verify exact on-disk bytes before publication, even on Windows."""
    tmp = tempfile.NamedTemporaryFile(dir=target.parent, prefix=".pending-sw9-", delete=False)
    path = Path(tmp.name)
    try:
        with tmp:
            write(tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        result = verify(path)
        publish(path, target, replace=replace)
        return result
    finally:
        path.unlink(missing_ok=True)
