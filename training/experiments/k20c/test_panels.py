"""Check the selected text against the pinned archive without model execution."""
import os
import zipfile

import pytest
import torch

from training.experiments.k20b import data
from training.experiments.k20b.measure import digest
from training.experiments.k20c import panels


def test_registered_panels():
    assert panels.SEEDS == tuple(range(23001, 23321, 10))
    assert panels.PILOT_SEED == 977
    assert set(panels.PANEL_HASHES) == {977, *panels.SEEDS}
    assert len(set(panels.PANEL_HASHES.values())) == 33
    for seed in (22001, 23002, 23321, 977.0, True):
        with pytest.raises(ValueError, match="unregistered"):
            panels.load_data(None, seed)


def test_archive_pin(tmp_path):
    archive = tmp_path / "gutenberg.zip"
    archive.write_bytes(bytes(data.ARCHIVE_BYTES))
    with pytest.raises(ValueError, match="SHA-256"):
        panels.load_data(archive, panels.SEEDS[0])


@pytest.mark.skipif(not os.getenv("K13_ARCHIVE"), reason="supply pinned K13_ARCHIVE")
def test_distinct_eval_slices_across_seeds():
    archive = os.environ["K13_ARCHIVE"]
    original_train, original_pilot = data.load_data(archive, pilot=True)
    assert data.TRAIN_BYTES == 393217
    pools = {}
    with zipfile.ZipFile(archive) as corpus:
        for role, (name, offset) in data.BOOKS.items():
            start = offset - 32 * 448
            if role in "AB":
                assert start >= data.TRAIN_BYTES
            pools[role] = corpus.read(name)[start:offset + 96 * 513]

    # Locate each three-row block in its source stratum independently of
    # the assignment formula. A permutation of a single panel would fail.
    expected = set(range(7, 448, 14))
    offsets = {k: [set() for _ in range(32)] for k in pools}
    rows = set()
    for seed in (977, *panels.SEEDS):
        train, selected = panels.load_data(archive, seed)
        assert tuple(train) == ("A", "B") and tuple(selected) == ("A", "B", "C")
        assert all(torch.equal(train[k], original_train[k]) for k in train)
        assert digest(*selected.values()) == panels.PANEL_HASHES[seed]
        for k, x in selected.items():
            if seed == 977:
                assert torch.equal(x, original_pilot[k])
                continue
            assert x.shape == (96, 513)
            raw = x.numpy().astype("uint8")
            rows.update(row.tobytes() for row in raw)
            per_seed = set()
            for j, block in enumerate(raw.reshape(32, 3, 513)):
                stratum = pools[k][j * 1987:(j + 1) * 1987]
                shift = stratum.find(block.tobytes())
                per_seed.add(shift)
                offsets[k][j].add(shift)
            assert per_seed == expected
    assert all(s == expected for book in offsets.values() for s in book)
    assert len(rows) == 32 * 3 * 96
