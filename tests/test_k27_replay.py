"""Replay policy tests use synthetic rows and no model."""
from random import Random

import pytest

from training.experiments.k27 import ARMS, HORIZON, SEED, replay
from training.experiments.k27.replay import Replay, eviction


def source(i):
    return b"!" + b"".join(f"session {i} row {j}".encode().ljust(128) for j in range(6 if i else 8))


def test_full_dose_draws_and_algorithm_r():
    assert ARMS == ("reservoir", "simhash") and HORIZON == 400
    control, treatment = (Replay(arm, SEED) for arm in ARMS)
    draw, admit = Random(SEED + 2), Random(SEED + 3)
    reference = []
    seen = drawn = 0
    for i in range(400):
        raw = source(i)
        fresh = [raw[j:j + 129] for j in range(0, len(raw) - 1, 128)]
        expected = draw.sample(range(len(reference)), 2) if i else []
        for pool in (control, treatment):
            before = pool.rows.copy()
            actual = []

            def update(row):
                assert pool.rows == before and pool.seen == seen
                actual.append(row)

            slots, old = pool.session(raw, update)
            assert slots == expected and old == [before[j] for j in slots]
            assert actual == fresh + old and len(actual) == 8
            assert pool.seen == seen + len(fresh)
        for row in fresh:
            seen += 1
            if seen <= 128:
                reference.append(row)
            else:
                slot = admit.randrange(seen)
                if slot < 128:
                    reference[slot] = row
        assert control.rows == reference and not control.sketch
        assert len(treatment.rows) == len(treatment.sketch) == min(128, seen)
        drawn += len(expected)
    assert 5 * drawn >= seen
    assert (128 * seen, 128 * drawn) == (307456, 102144)
    assert list(treatment.sketch) == [replay.fingerprint(row[1:]) for row in treatment.rows]
    assert control.rows != treatment.rows


def test_only_fresh_target_bytes_hashed(monkeypatch):
    hashed = []
    monkeypatch.setattr(replay, "fingerprint", lambda raw, **_: hashed.append(raw) or 0)
    for arm in ARMS:
        pool = Replay(arm, SEED)
        for i in range(2):
            pool.session(source(i), lambda row: None)
        if arm == "reservoir":
            assert not hashed
    assert hashed == [source(i)[j:j + 128] for i in range(2) for j in range(1, len(source(i)), 128)]


@pytest.mark.parametrize("mode", ["resident", "arrival", "ties"])
def test_closest_pair_contest(mode):
    # Sample noncontiguous indices so a local offset cannot pass as a resident ID.
    sample = list(range(32, 128, 6))
    codes = [0] * 128
    for i, slot in enumerate(sample):
        codes[slot] = 1 << i
    if mode == "resident":
        codes[74] = codes[50]
    arrival = codes[74] if mode == "arrival" else 1 << 16
    pair = {"resident": (50, 74), "arrival": (74, 128), "ties": (32, 128)}[mode]

    class Contest:
        def sample(self, population, size):
            assert population == range(128) and size == 16
            return sample

        def choice(self, options):
            if isinstance(options[0], tuple):
                assert len(set(options)) == (136 if mode == "ties" else 1)
                assert pair in options
                return pair
            assert options == pair
            return options[side]

    for side in (0, 1):
        assert eviction(codes, arrival, Contest()) == pair[side]


@pytest.mark.parametrize("arm", ARMS)
def test_full_snapshot_restores_both_rng_streams(arm):
    original = Replay(arm, SEED)
    for i in range(25):
        original.session(source(i), lambda row: None)
    state = original.state()
    assert len(state["rows"]) == 128 and len(state["sketch"]) == (1024 if arm == "simhash" else 0)
    other = Replay(arm, 999)
    for change in (dict(arm="bad"), dict(seen=2), dict(rows=[]), dict(sketch=b"?")):
        with pytest.raises(ValueError):
            other.restore(state | change, 152)
    other.restore(state, 152)
    for i in range(25, 30):
        assert original.session(source(i), bytes) == other.session(source(i), bytes)
    assert original.state() == other.state() and state["seen"] == 152


def test_reject_unknown_arm_and_invalid_data_before_mutation():
    with pytest.raises(ValueError):
        Replay("random", SEED)
    pool = Replay("simhash", SEED)
    for i in range(2):
        old = pool.state()
        for raw in (source(i)[:-1], source(i) + b"x", bytearray(source(i))):
            with pytest.raises(ValueError):
                pool.session(raw, pytest.fail)
            assert pool.state() == old
        pool.session(source(i), bytes)


def test_transliterated_admission_uses_declared_encoding_and_retains_original_bytes():
    pool = Replay("simhash", SEED, encoding="cp1251")
    word = "Привет мир "
    raw = b"!" + (word * 100).encode("cp1251")[:1024]
    pool.session(raw, bytes)
    assert pool.sketch[0] == replay.fingerprint((word * 100)[:128])
    assert pool.rows[0] == raw[:129]
    with pytest.raises(ValueError):
        Replay("simhash", SEED).restore(pool.state(), 8)
