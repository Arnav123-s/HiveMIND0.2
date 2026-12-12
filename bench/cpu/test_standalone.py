"""Private-checkpoint integration tests plus a process-cap test without any weights."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from engine_b import EngineB
from standalone import Standalone
from portable import ensure_standalone

HERE = Path(__file__).resolve().parent


def test_worker_limit():
    code = """import gc, json, sys
from standalone import limit_process
gc.set_threshold(700, 12, 13)
cap = limit_process(11_000_000_000)
assert gc.isenabled() and gc.get_threshold() == (4096, 12, 13)
gc.set_threshold(5000, 12, 13)
limit_process()
assert gc.get_threshold() == (5000, 12, 13)
if sys.platform.startswith("linux"):
    import resource
    assert resource.getrlimit(resource.RLIMIT_AS) == (cap, cap)
print(json.dumps(cap))
try:
    limit_process(1)
except MemoryError:
    pass
else:
    raise AssertionError('cap below process size accepted')
"""
    cap = json.loads(subprocess.check_output([sys.executable, "-c", code], cwd=HERE))
    assert 0 < cap <= 9_500_000_000


@pytest.fixture(scope="module")
def export():
    if not os.environ.get("P3B"):
        pytest.skip("set P3B to the authenticated export")
    ensure_standalone(HERE.parents[1])
    return Path(os.environ["P3B"])


def test_native_budget_and_cache(export, tmp_path):
    with pytest.raises(RuntimeError, match="RAM cap"):
        EngineB(export, threads=1, cap_bytes=1)
    prompt = b"test\0prefix"
    with Standalone(export, tmp_path, threads=1) as machine:
        base = machine.infer(prompt)
        engine = machine.engine
        assert np.array_equal(engine.forward_step(prompt[-1], len(prompt)-1), base[-1])
        from ondevice import overlay
        state = {k: v.detach().numpy().copy() for k, v in overlay(machine.store.update).items()}
        state["beta_47"][0] = np.nan
        with pytest.raises(RuntimeError, match="Nonfinite"):
            engine.swap_last_block(state)
        assert np.array_equal(machine.infer(prompt), base)
        machine.rollback()
        with pytest.raises(ValueError, match="missing KV"):
            engine.forward_step(0, len(prompt))
        assert np.array_equal(machine.infer(prompt), base)
    with pytest.raises(RuntimeError, match="closed"):
        engine.forward(prompt)


def test_cli_refuses_before_open(tmp_path):
    result = subprocess.run([sys.executable, HERE / "standalone.py", tmp_path, tmp_path / "store",
                             "--ram-cap-bytes", "1", "--rollback", "P3b"], capture_output=True)
    assert result.returncode and b"RAM cap exceeded" in result.stderr
    assert not (tmp_path / "store").exists()
