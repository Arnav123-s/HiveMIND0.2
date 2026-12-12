"""Fast failure-path tests. The full integration check is packed.verify(path)."""
import json

import numpy as np
import pytest

from training.experiments.k20b import packed


def test_head_checksum_before_compile(tmp_path):
    for f in packed.FILES:
        (tmp_path / f).write_bytes(b"fixture")
    (tmp_path / "hashes.json").write_text(json.dumps(packed.hashes(tmp_path)))
    (tmp_path / "head.bin").write_bytes(b"fixturf")
    with pytest.raises(ValueError, match="hash"):
        packed.verify(tmp_path)


def test_serving_guards(tmp_path):
    np.zeros(513, np.uint8).tofile(tmp_path / "row.bin")
    z = np.zeros((512, 256), np.float32)
    z.tofile(tmp_path / "dense.bin")
    z.tofile(tmp_path / "native.bin")
    assert packed._compare(tmp_path)["scalar_bpb"] == pytest.approx(8)
    for change in (np.nan, .06, .001):
        z[:, 0] = change
        z.tofile(tmp_path / "native.bin")
        with pytest.raises((ValueError, FloatingPointError)):
            packed._compare(tmp_path)
