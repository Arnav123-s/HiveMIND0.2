"""Frozen 16-wire predicate, and a payload-only isolated stdio executable.

Run with CPython 3.12.16, -I -S -B, cwd = the sealed checker directory.
Only the verified 128-byte mask is loaded before sandboxing. The handshake is
on stderr; stdout is exclusively one decision byte per complete input frame.
"""
import ctypes as C
import errno
import hashlib
import os
from pathlib import Path
import platform
import sys

MASK_SHA256 = "038c0aa2c11153c010704ebee25e02d6ee6ec69eb345bd6883ba8b72f8f99f06"
WIDTH = 128
THRESHOLD = 12
REJECT = b"\x00"
ADMIT = b"\x01"


def load_mask(path):
    model = Path(path).read_bytes()
    if (len(model) != WIDTH or int.from_bytes(model, "little").bit_count() != 16
            or hashlib.sha256(model).hexdigest() != MASK_SHA256):
        raise ValueError("missing or invalid frozen mask")
    return model


def decide(observation, mask):
    """Stateless exact contract. Exceptions never become a decision."""
    if type(observation) is not bytes or len(observation) != WIDTH:
        raise ValueError("observation must be exactly 128 bytes")
    if (type(mask) is not bytes or len(mask) != WIDTH
            or hashlib.sha256(mask).hexdigest() != MASK_SHA256):
        raise ValueError("missing or invalid frozen mask")
    count = (int.from_bytes(observation, "little") &
             int.from_bytes(mask, "little")).bit_count()
    return REJECT if count >= THRESHOLD else ADMIT


class _Version(C.Structure):
    _fields_ = [("major", C.c_uint), ("minor", C.c_uint), ("micro", C.c_uint)]


def isolate():
    """Fail-closed Linux seccomp allowlist; no filesystem, network, fork or exec.

    All code/stdlib and the model are loaded before this call. close_fds at
    launch supplies only the observation/decision/diagnostic pipes. After this
    call even absolute paths and /proc are inaccessible. No lazy imports.
    """
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise RuntimeError("unsupported isolation platform")
    lib = C.CDLL("libseccomp.so.2", use_errno=True)
    lib.seccomp_version.restype = C.POINTER(_Version)
    v = lib.seccomp_version().contents
    if (v.major, v.minor, v.micro) != (2, 6, 0):
        raise RuntimeError("libseccomp pin mismatch")
    lib.seccomp_init.argtypes = [C.c_uint32]
    lib.seccomp_init.restype = C.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [C.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = C.c_int
    lib.seccomp_rule_add.argtypes = [C.c_void_p, C.c_uint32, C.c_int, C.c_uint]
    lib.seccomp_rule_add.restype = C.c_int
    lib.seccomp_load.argtypes = [C.c_void_p]
    lib.seccomp_load.restype = C.c_int
    lib.seccomp_release.argtypes = [C.c_void_p]
    ctx = lib.seccomp_init(0x00050000 | errno.EPERM)  # default deny
    if not ctx:
        raise RuntimeError("seccomp initialization failed")
    try:
        # No open, stat, getdents, sockets, clone, exec, fd duplication,
        # descriptor passing, or escape to a different process/session.
        for name in ("read", "write", "exit", "exit_group", "rt_sigreturn",
                     "brk", "mmap", "mremap", "munmap", "mprotect", "futex",
                     "clock_gettime"):
            nr = lib.seccomp_syscall_resolve_name(name.encode("ascii"))
            if nr < 0 or lib.seccomp_rule_add(ctx, 0x7FFF0000, nr, 0):
                raise RuntimeError(f"could not establish allowlist: {name}")
        if lib.seccomp_load(ctx):
            raise RuntimeError("could not enforce checker isolation")
    finally:
        lib.seccomp_release(ctx)


def _probe(paths):
    # Only used on disposable development-shadow fixtures, never real truth.
    # Exactly the worker's production filter above is installed first.
    for path in paths:
        for op in (lambda: os.open(path, os.O_RDONLY), lambda: os.listdir(path)):
            try:
                result = op()
            except OSError as exc:
                if exc.errno != errno.EPERM:
                    os._exit(4)
            else:
                if isinstance(result, int):
                    os.close(result)
                os._exit(3)
    os.write(1, b"ACCESS DENIED\n")
    os._exit(0)


def main():
    if (platform.python_implementation() != "CPython" or
            sys.version_info[:3] != (3, 12, 16)):
        raise RuntimeError("CPython 3.12.16 required")
    # The normal launch passes NO candidate IDs, source, truth or file paths.
    if sys.argv[1:] and sys.argv[1] != "--development-isolation-probe":
        raise ValueError("unexpected checker arguments")
    model = load_mask(Path(__file__).resolve().with_name("mask.bin"))
    isolate()
    if sys.argv[1:]:
        _probe(sys.argv[2:])
    os.write(2, b"READY\n")
    while True:
        frame = os.read(0, WIDTH)
        if not frame:
            os._exit(0)
        while len(frame) < WIDTH:
            more = os.read(0, WIDTH - len(frame))
            if not more:
                os.write(2, b"TRUNCATED FRAME\n")
                os._exit(2)
            frame += more
        try:
            result = decide(frame, model)
            if os.write(1, result) != 1:
                os._exit(2)
        except BaseException:
            os._exit(2)


if __name__ == "__main__":
    main()
