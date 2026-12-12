import random
import string

import pytest

from k20c_panel import normalize, scan, windows


def prose(seed):
    return "".join(random.Random(seed).choices(string.ascii_letters + " ", k=769)).encode()


def test_clean_and_unaligned_copies():
    train, test = prose(1), prose(2)
    assert scan([train], [test])["raw_128"]["hits"] == 0
    for offset in (0, 127, 488, 737):
        with pytest.raises(ValueError, match="overlap"):
            scan([train], [test+train[offset:offset+32]])
    with pytest.raises(ValueError, match="normalized"):
        scan([train], [train.upper()])


def test_near_copy_control():
    train = prose(3)
    edited = bytearray(train)
    edited[::25] = b"!" * len(edited[::25])
    with pytest.raises(ValueError, match="near-duplicate"):
        scan([train], [bytes(edited)])


def test_script_aware_tails_and_normalization():
    text = "漢字🙂" * 99 + "終"
    chunks = list(windows(text.encode()))
    assert chunks[0].startswith("漢字") and chunks[-1].endswith("終")
    assert all(len(c.encode()) <= 512 for c in chunks)
    assert normalize("ＣAFÉ \n  Tea".encode()) == "café tea".encode()
