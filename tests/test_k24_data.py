"""Offline K24 split, source and target accounting tests."""

from hashlib import sha256
import os
from pathlib import Path

import pytest
import torch

from training.experiments.k24 import data, worker


@pytest.fixture(scope="module")
def archive():
    if "K13_ARCHIVE" not in os.environ:
        pytest.skip("set K13_ARCHIVE to the pinned Gutenberg ZIP for full preflight")
    return Path(os.environ["K13_ARCHIVE"])


def test_verified_k14_books_and_panel_digests(archive):
    books = data.load_books(archive)
    assert list(map(len, books)) == [466292, 466292]
    assert books[0].startswith(b"[Emma by Jane Austen")
    assert books[1].startswith(b"[The King James Bible")
    expected = {
        True: [
            "7f77eebabb0ef4acc440d2edb128c79ddefa33868a9ee615f1a7f79d44d88ee3",
            "974587a2915b87385096872598fd321786c05cb53bb11a2429262a3e521b54b1",
        ],
        False: [
            "9e0c83cd5d4a92d0f178c309161f47a37130a30797146c1066ed0468ed9e7016",
            "ecd011e36fc3c2e076caffbbd82dee4c815b898914e9d79cf5f172c1da6ab9f7",
        ],
    }
    for pilot, digests in expected.items():
        panels = data.panels(books, pilot=pilot)
        assert [sha256(p.numpy().astype("u1").tobytes()).hexdigest() for p in panels] == digests


def test_book_one_treatment_and_reset_bit_exact_through_seam(archive):
    books = data.load_books(archive)
    a, _ = data.panels(books, pilot=True)
    traces, snapshots, first_b = {}, {}, {}
    with torch.random.fork_rng(devices=[]):
        for arm in "TR":
            torch.manual_seed(3101)
            vote = worker.make_vote(worker.train.Tiny(3, 64, heads=4), 3101, arm)
            traces[arm] = []
            for rows in data.batches(books[0], 0, 256):
                assert not vote.reset
                loss = worker.update(vote, rows)
                traces[arm].append((loss, worker.state(vote)))
            assert vote.step_n == 256 and vote.flips > 0
            snapshots[arm] = worker.digest(vote.state_dict())
            recorded = worker.seam(vote, arm, 3101, a)
            assert recorded["seam"] == traces[arm][-1][1] == worker.state(vote)
            assert vote.reset == (arm == "R")
            worker.update(vote, next(data.batches(books[1], 0, 1)))
            first_b[arm] = worker.state(vote)
    assert snapshots["T"] == snapshots["R"]
    assert traces["T"] == traces["R"]
    assert first_b["T"] != first_b["R"]


def test_reject_changed_archive_byte(archive, tmp_path):
    damaged = bytearray(archive.read_bytes())
    damaged[-1] ^= 1
    bad = tmp_path / "damaged.zip"
    bad.write_bytes(damaged)
    with pytest.raises(ValueError, match="archive mismatch"):
        data.load_books(bad)


def test_reject_changed_manifest(tmp_path, monkeypatch):
    bad = tmp_path / "manifest.json"
    bad.write_bytes(data.MANIFEST.read_bytes() + b" ")
    monkeypatch.setattr(data, "MANIFEST", bad)
    with pytest.raises(ValueError, match="manifest mismatch"):
        data.load_books(tmp_path / "absent.zip")


@pytest.mark.parametrize("pilot,offset", [(True, 320000), (False, 408005)])
def test_disjoint_panel_rows_and_exact_split(pilot, offset):
    stream = bytes(range(256)) * 1822
    stop = offset + 64 * 513
    books = stream[:stop], stream[::-1][:stop]
    for raw, panel in zip(books, data.panels(books, pilot=pilot)):
        assert panel.shape == (64, 513) and panel.dtype == torch.long
        assert panel.flatten().tolist() == list(raw[offset:stop])
    with pytest.raises(ValueError, match="boundary"):
        data.panels((books[0], books[1][:-1]), pilot=pilot)


@pytest.mark.parametrize("start,steps", [(0, 256), (0, 160), (262144, 32)])
def test_all_phase_targets_once_in_order(start, steps):
    stream = bytes(range(251)) * 1300
    for step, rows in enumerate(data.batches(stream, start, steps)):
        assert rows.shape == (2, 513) and rows.dtype == torch.long
        pos = start + step * 1024
        assert rows[0, -1] == rows[1, 0]
        assert rows[0, 0] == stream[pos]
        assert rows[:, 1:].flatten().tolist() == list(stream[pos + 1:pos + 1025])
    assert step + 1 == steps


def test_no_wrap_or_single_target_overlap():
    stream = bytes(466292)
    assert len(list(data.batches(stream, 320000 - 1025, 1))) == 1
    for start, steps in ((320000 - 1024, 1), (0, 313), (-1, 1), (0, 0), (0, True)):
        with pytest.raises(ValueError):
            list(data.batches(stream, start, steps))
    with pytest.raises(ValueError):
        list(data.batches(stream[:2048], 0, 2))
