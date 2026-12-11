"""Production adapter and the shared resident checker client.

The runner never forwards IDs or metadata. Launch verifies the sealed release
and stages just the checker executable and mask, then waits for the OS
isolation handshake before sending a single observation.
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

# Imports work when loaded from r5_next's import root.
from common import ROOT, MASK_SHA, digest, require, single_cpu_environment
from projector import pack_observation, require_target
from release import verify_release


class CheckerClient:
    def __init__(self, manifest_sha):
        manifest = verify_release(manifest_sha, full=False)
        self._temporary = tempfile.TemporaryDirectory(prefix="r5-frozen-checker-")
        stage = Path(self._temporary.name)
        try:
            for rel, expected in (("checker/verifier.py", manifest["files"]["checker/verifier.py"]),
                                  ("checker/mask.bin", MASK_SHA)):
                target = stage / Path(rel).name
                target.write_bytes((ROOT / rel).read_bytes())
                require(digest(target) == expected, "staged checker changed")
                target.chmod(0o400)
            # No user environment secrets, PYTHONPATH, filenames, truth paths,
            # bank state or descriptors are forwarded.
            env = {"PATH": os.defpath, "LANG": "C.UTF-8", "CUDA_VISIBLE_DEVICES": "",
                   "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                   "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
            self.proc = subprocess.Popen(
                [sys.executable, "-I", "-S", "-B", str(stage / "verifier.py")],
                cwd=stage, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, close_fds=True, bufsize=0)
            ready = self.proc.stderr.readline()
            require(ready == b"READY\n", f"isolated checker startup failed: {ready!r}")
        except BaseException:
            self.abort()
            raise
        self.calls = 0

    def decide(self, observation):
        if type(observation) is not bytes or len(observation) != 128:
            raise ValueError("observation must be exactly 128 bytes")
        require(self.proc.poll() is None, "checker not resident")
        require(self.proc.stdin.write(observation) == 128, "short request")
        decision = self.proc.stdout.read(1)
        require(decision in (b"\x00", b"\x01"), "missing/malformed checker response")
        self.calls += 1
        return decision

    def close(self):
        try:
            self.proc.stdin.close()
            require(self.proc.wait(timeout=5) == 0, "checker ended in error")
            require(self.proc.stdout.read() == b"", "extra checker output")
        finally:
            self.abort()

    def abort(self):
        if hasattr(self, "proc"):
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait()
            for f in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                if f is not None and not f.closed:
                    f.close()
        self._temporary.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, typ, *_):
        if typ is None:
            self.close()
        else:
            self.abort()


def offer_unrelated(target_word, observation, checker):
    """Call at the offer, BEFORE insertion or any bank scoring, at same target.

    Unsupported targets raise. This adapter never reads a bank, candidate
    source fields or target scores and never mutates the word/bank. The host
    inserts only after byte 1; all exceptions are non-decisions.
    """
    require_target(target_word)
    return checker.decide(pack_observation(observation))
