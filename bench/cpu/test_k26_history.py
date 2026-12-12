"""Numbered retention beyond 128 objects with a mixture of replay and fresh input."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


def history(path, mask):
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
    from test_update_store import _tiny_store
    from test_k26_adapters import apply, exact, receipt

    def measure(s):
        installed = hashlib.sha256()
        for weight in s.model.state_dict().values():
            installed.update(weight.contiguous().numpy())
        if s.adapters.head:
            installed.update(s.adapters.head.weight.detach().numpy())
        return installed.digest(), exact(s)

    torch.set_num_threads(1)
    factory = _tiny_store(path, pytest.MonkeyPatch())
    flags = dict(k20c=bool(mask & 1), k24=bool(mask & 2))
    raw = np.random.default_rng(716).bytes(130 * 1024 + 1)
    s = factory(initialize=True, **flags)
    retained, best_loss, cursor = {}, float("inf"), 0
    for i in range(131):
        if i:
            replay = i % 3 != 0
            apply(s, raw[cursor:cursor+1025], replay=replay)
            cursor += 768 if replay and i > 1 else 1024
        assert (s.step, s.cursor, s.sequence) == (8*i, cursor, i)
        saved = measure(s)
        reopened = factory(initialize=False, **flags)
        assert reopened.head == s.head and measure(reopened) == saved
        s = reopened
        if i in (0, 1, 12, 50):
            retained[i] = s.head, saved
            if i:
                s.pin(s.head)
        loss = np.frombuffer(saved[1][512][1], dtype=np.float64).item()
        if 0 < i < 100 and loss < best_loss:
            best_loss = loss
            retained["peak"] = s.head, saved
        if i == 100:
            s.pin(retained["peak"][0])
    assert len(list(s.folder.glob("*.npz"))) == 128
    for at in (50, "peak", 12, 1, 0):
        key, saved = retained[at]
        seq = s.sequence
        published = s.rollback(key, **receipt(s))
        assert published != key and measure(s) == saved
        s = factory(initialize=False, **flags)
        assert s.head == published and s.sequence == seq + 1 and measure(s) == saved
        assert len(list(s.folder.glob("*.npz"))) == 128


@pytest.mark.parametrize("mask", range(4), ids=["off", "k20c", "k24", "stack"])
def test_numbered_retention(tmp_path, mask):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="")
    subprocess.run([sys.executable, __file__, tmp_path, str(mask)], check=True, env=env)


if __name__ == "__main__":
    history(Path(sys.argv[1]), int(sys.argv[2]))
