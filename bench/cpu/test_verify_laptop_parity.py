"""Faults that must fail the standalone laptop parity check."""
import copy

import numpy as np
import pytest

from checkpoint_inputs import P3B_HASHES
from verify_laptop_parity import compare


@pytest.fixture
def trial(tmp_path):
    initial = dict(head=P3B_HASHES, step=0, cursor=0, logits="a" * 64)
    saved = dict(head="1" * 64, step=8, cursor=1024, logits="b" * 64)
    rows = dict(learn=dict(initial=initial, saved=saved, losses=[1.] * 8),
                reload=dict(reloaded=saved.copy(), rollback=initial.copy()),
                reopen=dict(reopened=initial.copy()))
    pinned = [f"{i:064x}" for i in range(32)]
    arms = {}
    for arm in ("base", "candidate"):
        folder = tmp_path / arm
        folder.mkdir()
        arms[arm] = {}
        for mode in ("default", "deep-adapt"):
            arms[arm][mode] = copy.deepcopy(rows)
            for label in ("initial", "saved", "reloaded", "rollback", "reopened"):
                np.save(folder / f"{mode}-{label}.npy", np.array([float(label in ("saved", "reloaded"))]))
        arms[arm]["default"]["learn"]["shards"] = pinned.copy()
    return arms, tmp_path, pinned


def test_parity_needs_all_shards_and_pinned_baseline(trial):
    arms, _, _ = trial
    assert compare(*trial)["passed"]
    for key in ("candidate", "base"):
        arms[key]["default"]["learn"]["shards"][-1] = "f" * 64
        assert not compare(*trial)["passed"]


@pytest.mark.parametrize("mode", ["default", "deep-adapt"])
def test_parity_rejects_incorrect_restore_or_update(trial, mode):
    arms, folder, _ = trial
    rows = arms["candidate"][mode]
    rows["learn"]["losses"][1] += 1
    assert not compare(*trial)["passed"]
    rows["learn"]["losses"][1] -= 1
    rows["reopen"]["reopened"]["head"] = "1" * 64
    assert not compare(*trial)["passed"]
    rows["reopen"]["reopened"]["head"] = P3B_HASHES
    np.save(folder / "candidate" / f"{mode}-reloaded.npy", np.array([1.01]))
    assert not compare(*trial)["passed"]
