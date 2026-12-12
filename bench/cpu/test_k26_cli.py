"""No model, store object, RNG stream or KV cache survives between invocations."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from test_k26 import HERE, synthetic


# Inject the fixture's expected hashes from the parent, never from the export.
# The real CLI and both production verifiers then run without modification.
DRIVER = """
import json, sys
import checkpoint_inputs, p3b_gate
pin, hashes = json.loads(sys.argv.pop(1))
checkpoint_inputs.P3B_HASHES = pin
p3b_gate.HASHES = {name: hashes[name] for name in p3b_gate.HASHES}
import standalone
standalone.main()
"""


@pytest.mark.parametrize("mask", range(4), ids=["off", "k20c", "k24", "stack"])
def test_cli_restart_across_processes(tmp_path, mask):
    subprocess.run(["make", "-C", HERE, "-j2", "standalone"], check=True)
    export, folder = tmp_path / "p3b", tmp_path / "store"
    export.mkdir()
    pins = json.dumps(synthetic(export))
    data, prompt = tmp_path / "train", tmp_path / "probe"
    data.write_bytes(np.random.default_rng(915).bytes(1025))
    prompt.write_bytes(bytes(range(64)))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_CBWR="AVX2")
    flags = [name for bit, name in ((1, "--k20c"), (2, "--k24")) if mask & bit]

    def call(*args):
        cmd = [sys.executable, "-c", DRIVER, pins, export, folder, "--threads", "1", *flags, *args]
        return json.loads(subprocess.check_output(cmd, cwd=HERE, env=env))

    def request(r):
        return ("--expected-parent", r["head"], "--request-id", f'{r["uuid"]}:{r["sequence"]+1}')

    new = call("--init")
    base = call("--infer", prompt)
    first = call("--learn", data, *request(new))
    learned = call("--infer", prompt)
    second = call("--learn", data, *request(new))
    assert (new["sequence"], first["sequence"], first["step"]) == (0, 1, 8)
    assert first["head"] == second["head"] == learned["head"]
    assert first["losses"] == second["losses"]
    assert learned["logits_sha256"] != base["logits_sha256"]
    assert learned["plan"]["training_backend"] == "unresolved"
    rolled = call("--rollback", "P3b", *request(first))
    restored = call("--infer", prompt)
    assert rolled["sequence"] == 2 and restored["step"] == 0
    assert rolled["head"] == restored["head"] and rolled["head"] != new["head"]
    assert restored["logits_sha256"] == base["logits_sha256"]
