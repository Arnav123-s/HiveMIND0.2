"""Shared byte formats and pinned producer loading; no checker imports."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parent
DESIGN_SHA = "84f412eb31e9656c2f681dbb5ab616b3d8bbf6b7f4a68e3fbb3e3bd6e0c442ec"
SPEC_SHA = "e6a1d5b595d0ad0089623b1224c773de94fce1d13c8b8c16ff613a5cc16dffa7"
PIN = "75b254a1e91d1fdd285bbc75ac3ade81cca788e3"
MASK_SHA = "038c0aa2c11153c010704ebee25e02d6ee6ec69eb345bd6883ba8b72f8f99f06"
DEVELOPMENT = tuple(range(30900, 30904))
QUALIFICATION = tuple(range(30800, 30810))
REGISTERED = tuple(range(31010, 31020))
TARGET = {"class": 0, "subtype": 0, "polarity": "affirmative"}
INCREMENTS = ((0, 40), (40, 200))
RECORD_BYTES = 144
DECISION_BYTES = 17
EXPECTED_COUNTS = (800, 3200)
UNRESOLVED = "ORACLE-DEPENDENT / unresolved"
DEV_KEY = hashlib.sha256(b"R5 development qualification only; never registered").digest()
SCHEMA = "r5v1"


class Invalid(RuntimeError):
    """An integrity, context, protocol, or completeness error (not a decision)."""


def require(condition, message):
    if not condition:
        raise Invalid(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    return sha(Path(path).read_bytes())


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def json_bytes(obj):
    return canonical(obj) + b"\n"


def read_json(path):
    return json.loads(Path(path).read_bytes())


def write_new(path, data, mode=0o600):
    """Exclusive, durable write: no silent replacement of a seal or commitment."""
    path = Path(path)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, "wb") as outfile:
        outfile.write(data)
        outfile.flush()
        os.fsync(outfile.fileno())
    dfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def write_json_new(path, obj, mode=0o600):
    write_new(path, json_bytes(obj), mode)


def private_dir(path):
    path = Path(path)
    path.mkdir(mode=0o700, parents=False, exist_ok=False)
    os.chmod(path, 0o700)
    return path


def verify_runtime(*, producer=False):
    require(platform.python_implementation() == "CPython" and
            sys.version_info[:3] == (3, 12, 16), "CPython 3.12.16 required")
    require(sys.platform == "linux" and platform.machine() == "x86_64",
            "Frozen release requires Linux x86_64")
    if producer:
        import numpy
        require(numpy.__version__ == "2.3.5", "NumPy dependency pin mismatch")


def verify_reference():
    pins = read_json(ROOT / "reference/pins.json")
    require(pins["readout_commit"] == PIN, "producer commit mismatch")
    for path, expected in pins["source_hashes"].items():
        require(digest(ROOT / "reference" / path) == expected,
                f"pinned notebook module hash mismatch: {path}")
    return pins


def producer():
    """Load only from the independently verified pinned reference snapshot."""
    verify_runtime(producer=True)
    verify_reference()
    reference = ROOT / "reference"
    if str(reference) not in sys.path:
        sys.path.insert(0, str(reference))
    from training.experiments.readout_trial import stream
    require(Path(stream.__file__).resolve() ==
            reference / "training/experiments/readout_trial/stream.py",
            "wrong producer import (use a fresh process)")
    return stream


def cpu_seconds():
    import resource
    return sum(r.ru_utime + r.ru_stime for r in
               (resource.getrusage(resource.RUSAGE_SELF),
                resource.getrusage(resource.RUSAGE_CHILDREN)))


def single_cpu_environment():
    env = dict(os.environ)
    for k in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE"):
        env.pop(k, None)
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0",
               CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", BLIS_NUM_THREADS="1")
    return env
