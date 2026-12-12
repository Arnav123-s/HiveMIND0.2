"""Pass K13_ARCHIVE=/path/to/gutenberg.zip to verify the public text itself."""
import hashlib
import os

import pytest
import torch

from training.experiments.k20b import data


def test_archive_rejected_before_zip_processing(tmp_path):
    archive = tmp_path / "gutenberg.zip"
    for length in (0, data.ARCHIVE_BYTES, data.ARCHIVE_BYTES + 1):
        archive.write_bytes(bytes(length))
        with pytest.raises(ValueError, match="SHA-256"):
            data.load_data(archive, pilot=True)
    with pytest.raises(TypeError):
        data.load_data(archive, pilot="false")


def test_last_possible_shared_run_is_checked():
    run = bytes(range(128))
    data._check_disjoint([run[1:]], [run])
    with pytest.raises(ValueError, match="training shares"):
        data._check_disjoint([b"other" + run], [b"prefix" + run])
    with pytest.raises(ValueError, match="duplicate"):
        data._check_disjoint([], [run, b"tail" + run])
    with pytest.raises(ValueError, match="duplicate"):
        data._check_disjoint([], [run * 2])


def test_one_byte_training_stride_overlap_only():
    raw = bytes(range(256)) * 4 + b"x"
    train = data._rows(raw, data.CTX)
    assert train.shape == (2, 513)
    assert train.dtype == torch.int64 and train.device.type == "cpu"
    assert train[0, -1] == train[1, 0]
    assert bytes(train[:, 1:].flatten().tolist()) == raw[1:]
    held = data._rows(raw + b"y", data.CTX + 1)
    assert bytes(held.flatten().tolist()) == raw + b"y"


@pytest.mark.skipif(not os.getenv("K13_ARCHIVE"), reason="supply pinned K13_ARCHIVE")
def test_text_protocol():
    # Exact 1bbb9b0 K20 training order. Hash decoded held-out bytes separately.
    train_hash = {
        "A": "d63588b3e19e8ada4438e3418a762c7ed6302105ec2257f7e303f89ae3009219",
        "B": "0cef5606d44b16cf463a91177deec36c509a541a9d4a75cadcd581082fbc4c5c",
    }
    screen = {
        "A": "fd59d29b6c6474a62e920ce98b04c1d6f7f516a7a270d0006b2cf65e0c8d81ca",
        "B": "41fece8b5b24e4dd4f8def986f9823055ee665d870bb06482177be8ea68060bb",
        "C": "f55278ae63d96d85244328486ce2ffa1daf7ab6e20e564214dcae4c2573ac653",
    }
    pilot = {
        "A": "22d79411deeed51b485d114cfa2992dabf316050dd6cfdca1641938ef9dda299",
        "B": "2040b0636905df8a36666072c5bb4326bb4e84015d61541130ae88718bcade9e",
        "C": "7b51686c1453dd0efb547e25a5af82dd8bd28a529c533aa4dffd620f0e77e6ac",
    }
    for flag, rows, hashes in [(True, 16, pilot), (False, 96, screen)]:
        train, panels = data.load_data(os.environ["K13_ARCHIVE"], pilot=flag)
        assert train.keys() == train_hash.keys()
        assert panels.keys() == hashes.keys()
        for role, x in train.items():
            assert x.shape == (384, 2, 513)
            assert hashlib.sha256(x.numpy().astype("<i8").tobytes()).hexdigest() == train_hash[role]
        for role, x in panels.items():
            assert x.shape == (rows, 513)
            assert hashlib.sha256(x.numpy().astype("uint8").tobytes()).hexdigest() == hashes[role]
