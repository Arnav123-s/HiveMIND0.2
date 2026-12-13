"""Faults that must fail the standalone laptop parity check."""
import copy
import hashlib

import numpy as np
import pytest

from checkpoint_inputs import P3B_HASHES
from verify_laptop_parity import compare


@pytest.fixture
def trial(tmp_path):
    initial = dict(head=P3B_HASHES, step=0, cursor=0, weights_sha256="a" * 64,
                   logits=hashlib.sha256(np.array([0.])).hexdigest())
    saved = dict(head="1" * 64, step=8, cursor=1024, weights_sha256="b" * 64,
                 logits=hashlib.sha256(np.array([1.])).hexdigest())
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
    candidate = arms["candidate"]["default"]
    meta = dict(uuid="9bab1091-a7b4-4af3-b325-2107216ae860", parent=P3B_HASHES, restored_from=None)
    candidate["learn"]["initial"].update(**meta, sequence=0, state_key=P3B_HASHES, projected_w13_sha256=P3B_HASHES)
    for row in (candidate["learn"]["saved"], candidate["reload"]["reloaded"]):
        row.update(**meta, sequence=1, state_key="2" * 64,
                   projected_w13_sha256=row["head"], head="2" * 64)
    for row in (candidate["reload"]["rollback"], candidate["reopen"]["reopened"]):
        row.update(uuid=meta["uuid"], head="3" * 64, sequence=2, state_key=P3B_HASHES,
                   projected_w13_sha256=P3B_HASHES, parent="2" * 64, restored_from=P3B_HASHES)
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
    old = rows["reopen"]["reopened"]["head"]
    rows["reopen"]["reopened"]["head"] = "1" * 64
    assert not compare(*trial)["passed"]
    rows["reopen"]["reopened"]["head"] = old
    assert compare(*trial)["passed"]
    np.save(folder / "candidate" / f"{mode}-reloaded.npy", np.array([1.01]))
    assert not compare(*trial)["passed"]


@pytest.mark.parametrize("field", ["weights_sha256", "projected_w13_sha256"])
def test_parity_rejects_same_logits_different_training_state(trial, field):
    candidate = trial[0]["candidate"]["default"]
    for row in (candidate["learn"]["saved"], candidate["reload"]["reloaded"]):
        row[field] = "c" * 64
    assert not compare(*trial)["passed"]


@pytest.mark.parametrize("field", ["head", "parent", "sequence", "restored_from"])
def test_parity_rejects_durable_but_wrong_rollback(trial, field):
    candidate = trial[0]["candidate"]["default"]
    for row in (candidate["reload"]["rollback"], candidate["reopen"]["reopened"]):
        row[field] = 1 if field == "sequence" else ("2" * 64 if field == "restored_from" else P3B_HASHES)
    assert not compare(*trial)["passed"]


def test_parity_requires_the_actual_deep_publication(trial):
    candidate = trial[0]["candidate"]["deep-adapt"]
    for row in (candidate["learn"]["saved"], candidate["reload"]["reloaded"]):
        row.update(projected_w13_sha256=row["head"], head="c" * 64)
    assert not compare(*trial)["passed"]
