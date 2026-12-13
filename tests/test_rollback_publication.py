"""Publication history is independent of the restored training cursor."""
from io import BytesIO

import numpy as np
import pytest

from test_update_store import DATA, OTHER, _clock_snapshot, check, factory, us


def receipt(store, key):
    data = (store.folder / (key + ".npz")).read_bytes()
    assert len(data) <= us.MAX_BYTES and us._sha(data) == key
    with np.load(BytesIO(data), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


@pytest.mark.parametrize("base", [False, True])
def test_unnumbered_rollback_preserves_target_and_extends_history(factory, base):
    s = factory()
    initial = s.state()
    s.advance(DATA)
    first = s.save()
    data = (s.folder / (first + ".npz")).read_bytes()
    target, expected = (us.BASE, initial) if base else (first, s.state())
    s.advance(OTHER)
    second = s.save()
    stale = factory()
    for sequence in (3, 4):
        parent = s.head
        key = s.rollback(target)
        assert key not in (target, first, second, parent, us.BASE)
        assert (s.folder / (first + ".npz")).read_bytes() == data
        stored = receipt(s, key)
        assert stored["operation"].item() == "rollback"
        assert stored["parent"].item() == parent
        assert stored["request_source"].item() == target
        assert stored["sequence"].item() == sequence
        assert stored["loss_count"].item() == 0 and not stored["losses"].any()
        for owner in (s, factory()):
            assert owner.head == key and owner.sequence == sequence and owner.parent == parent
            assert owner.state_key == owner.restored_from == target
            check(owner, expected)
        s = factory()
    with pytest.raises(ValueError, match="stale parent"):
        stale.rollback(target)
    assert factory().head == key
    s.advance(DATA, file_boundary=True)
    assert s.save() == s.state_key and s.restored_from is None and s.sequence == 5


@pytest.mark.parametrize("legacy", [False, True])
def test_historical_partial_rollback_requires_digest_bound_input(factory, legacy):
    s = factory()
    target = _clock_snapshot(s, 12, legacy=legacy)
    key = s.rollback(target)
    s = factory()
    assert s.head == key != target and s.parent == us.BASE
    assert s.restored_from == target and s.sequence == 1 and s.step == 12
    with pytest.raises(ValueError, match="original input"):
        s.advance()
    with pytest.raises(ValueError, match="wrong stream"):
        s.advance(OTHER)
    assert factory().head == key
    assert len(s.advance(DATA)) == 4
    s.save()
    assert factory().pending_session().tail == DATA[1024:]


def test_unnumbered_and_numbered_receipts_are_distinct(factory):
    s = factory()
    s.advance(DATA)
    learned = s.save()
    rollback = s.rollback()
    with pytest.raises(ValueError, match="request conflict"):
        s.rollback(expected_parent=learned, request_id=(s.uuid, 2))
    req = dict(expected_parent=rollback, request_id=(s.uuid, 3))
    key = s.rollback(learned, **req)
    assert receipt(s, key)["uuid"].item() == s.uuid
    assert factory().rollback(learned, **req) == key
    assert factory().sequence == 3


def test_update_after_failed_rollback_uses_unchanged_parent(factory, monkeypatch):
    s = factory()
    s.advance(DATA)
    first = s.save()
    s.advance(OTHER)
    current, saved = s.save(), s.state()
    with monkeypatch.context() as patch:
        def fail(_):
            raise OSError("interrupted HEAD")
        patch.setattr(s, "_publish", fail)
        with pytest.raises(OSError, match="interrupted HEAD"):
            s.rollback(first)
    for owner in (s, factory()):
        assert owner.head == current and owner.sequence == 2
        check(owner, saved)
    assert s.rollback(first) == factory().head
    assert s.sequence == 3 and s.parent == current
