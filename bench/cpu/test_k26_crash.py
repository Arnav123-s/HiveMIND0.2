"""Run the original W13 publication cuts against each numbered adapter store."""
from functools import partial
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


def crash_matrix(path, mask):
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
    from test_update_store import DATA, OTHER, _tiny_store, _interrupt
    from test_k26_adapters import receipt, apply, exact

    torch.set_num_threads(1)
    factory = _tiny_store(path, pytest.MonkeyPatch())
    ctx = multiprocessing.get_context("fork")
    flags = dict(k20c=bool(mask & 1), k24=bool(mask & 2))
    s = factory(initialize=True, **flags)
    _, first = apply(s, DATA)
    before = exact(s)
    reader = factory(initialize=False, **flags)
    assert len(os.listdir("/proc/self/task")) == 1
    for i in range(100):
        stage = i % 10 + 1
        s.reload()
        old = s.head
        request = receipt(s)
        s.advance(OTHER, replay=True, **request)
        after = exact(s)
        save = SimpleNamespace(save=partial(s.save, **request))
        child = ctx.Process(target=_interrupt, args=(save, stage))
        child.start()
        child.join()
        assert child.exitcode == 73
        reader.reload()
        assert (reader.head == old) == (stage < 8)
        assert exact(reader) == (before if stage < 8 else after)
        assert reader.sequence == s.sequence + int(stage >= 8)
        if stage >= 8:
            assert reader.save(**request) == reader.head
            published = reader.rollback(first, **receipt(reader))
            assert published != first and exact(reader) == before
        assert not (s.folder / "INTENT").exists()
        assert not list(s.folder.glob(".pending-*"))
        assert len(list(s.folder.glob("*.npz"))) == reader.sequence


@pytest.mark.skipif(sys.platform != "linux", reason="Linux fork, flock and /proc")
@pytest.mark.parametrize("mask", range(4), ids=["off", "k20c", "k24", "stack"])
def test_numbered_crash_recovery(tmp_path, mask):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="")
    subprocess.run([sys.executable, __file__, tmp_path, str(mask)], check=True, env=env)


if __name__ == "__main__":
    crash_matrix(Path(sys.argv[1]), int(sys.argv[2]))
