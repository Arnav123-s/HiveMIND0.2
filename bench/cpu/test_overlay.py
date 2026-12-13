"""Check full-model publication on the same private input as test_standalone."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from engine_b import StandaloneEngine
from p3_engine import load_p3b
from portable import ensure_standalone


def test_deep_mode_requires_explicit_flag(tmp_path):
    store = tmp_path / "store"
    run = subprocess.run([sys.executable, Path(__file__).with_name("standalone.py"),
                          tmp_path, store, "--deep", "--rollback", "P3b"], capture_output=True)
    assert run.returncode == 2 and b"spell out --deep-adapt" in run.stderr
    assert not store.exists()


def test_full_overlay_and_rejection():
    if not os.environ.get("P3B"):
        pytest.skip("set P3B to the authenticated export")
    ensure_standalone(Path(__file__).resolve().parents[2])
    export = Path(os.environ["P3B"])
    layers, _, _ = load_p3b(export)
    packed, alpha, beta = zip(*layers)
    bits = [np.unpackbits(p, axis=1, bitorder="big") for p in packed]
    prompt = b"first block"
    reference = None
    for backend in ("scalar", "auto", "avx2"):
        try:
            engine = StandaloneEngine(export, threads=1, backend=backend)
        except RuntimeError as exc:
            if backend == "avx2" and "Requested CPU backend unavailable" in str(exc):
                continue
            raise
        with engine:
            base = engine.forward(prompt)
            # Change just the very first projection, leaving all scales alone.
            bits[0][1536, 0] ^= 1
            engine.swap_full(bits, alpha, beta)
            with pytest.raises(ValueError, match="missing KV"):
                engine.forward_step(0, len(prompt))
            changed = engine.forward(prompt)
            assert not np.array_equal(changed, base)
            if reference is not None:
                assert np.array_equal(changed, reference)
            reference = changed
            assert np.array_equal(engine.forward_step(prompt[-1], len(prompt)-1), changed[-1])

            # Rejection in the last matrix must preserve the first and the KV prefix.
            bits[0][1536, 0] ^= 1
            bad = list(beta)
            bad[-1] = bad[-1].clone()
            bad[-1][-1] = float("nan")
            with pytest.raises(RuntimeError, match="Invalid full-model scales"):
                engine.swap_full(bits, alpha, bad)
            assert np.array_equal(engine.forward_step(prompt[-1], len(prompt)-1), changed[-1])
            assert np.array_equal(engine.forward(prompt), changed)
            engine.swap_full(bits, alpha, beta)
            assert np.array_equal(engine.forward(prompt), base)
