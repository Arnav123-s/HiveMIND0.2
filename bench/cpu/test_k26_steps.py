"""Compare every live candidate window with its dense CPU counterpart."""
import gc
import json
import os
from pathlib import Path
import resource
import subprocess
import sys

import numpy as np
import pytest

from test_k26 import HERE, digest, synthetic


def run(folder):
    import torch
    import checkpoint_inputs
    import p3b_gate
    from standalone import Standalone
    torch.set_num_threads(1)
    pin, hashes = synthetic(folder)
    checkpoint_inputs.P3B_HASHES = pin
    p3b_gate.HASHES = {k: hashes[k] for k in p3b_gate.HASHES}
    raw = np.random.default_rng(915).bytes(1025)
    records = {}

    def trajectory(mask, simd):
        steps = []
        path = folder / f"mode-{mask}-{simd}"
        with Standalone(folder, path, threads=1, simd=simd, initialize=True,
                        backend="scalar" if simd is None else "auto",
                        k20c=bool(mask & 1), k24=bool(mask & 2)) as machine:
            store = machine.attach()
            request = dict(expected_parent=store.head, request_id=(store.uuid, 1))

            def capture(s):
                state = s.state()
                steps.append((digest(state),
                              digest({k: v for k, v in state.items() if k.startswith("k20c")}),
                              digest({k: v for k, v in state.items() if k.startswith("k24")})))
            losses, key = machine.learn(raw, **request, observe=capture)
            assert len(losses) == len(steps) == 8 and key == store.head
            return steps, losses, machine.infer(raw[:64]).tobytes()

    for mask in range(4):
        ref = trajectory(mask, None)
        gc.collect()
        auto = trajectory(mask, "auto")
        gc.collect()
        assert auto == ref, f"dense/native drift in mode {mask}"
        records[mask] = auto
    assert records[0][1:] == records[2][1:]
    assert records[1][1:] == records[3][1:]
    assert records[0][1:] != records[1][1:]
    assert [x[1] for x in records[1][0]] == [x[1] for x in records[3][0]]
    assert [x[2] for x in records[2][0]] != [x[2] for x in records[3][0]]
    return dict(identical_updates=32, peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def test_dense_vs_auto_all_flags(tmp_path):
    subprocess.run(["make", "-C", HERE, "-j2", "standalone"], check=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_CBWR="AVX2")
    output = subprocess.check_output([sys.executable, __file__, tmp_path], env=env, text=True)
    print(output, end="")
    assert json.loads(output)["peak_bytes"] < 2_000_000_000


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]))))
