"""Exercise the stock optimizer, probe and real file restart on short synthetic inputs."""
from hashlib import sha256
import math

import pytest
import torch

from training.experiments.k27 import ARMS, SEED, pilot
from training.experiments.k27.replay import Replay


@pytest.fixture
def vote():
    torch.set_num_threads(1)
    return pilot.trainer()


def test_fp64_score_and_complete_probe():
    def uniform(x):
        return torch.zeros((*x.shape, 256))
    assert pilot.score(uniform, bytes(256 * 129)) == pytest.approx(8.)
    with pytest.raises(ValueError):
        pilot.score(uniform, bytes(128))


def test_replay_state_never_enters_prediction(vote):
    x = torch.arange(128)[None]
    with torch.no_grad():
        before = vote.model(x)
        for e in vote.evid:
            e.zero_()
        pool = Replay("simhash", SEED)
        pool.session(b"abc" * 341 + b"!!", lambda _: None)
        assert torch.equal(before, vote.model(x))
        assert math.isfinite(pilot.score(vote.model, bytes(256 * 129)))
        assert torch.equal(before, vote.model(x))


@pytest.mark.parametrize("arm", ARMS)
def test_durable_cycle_matches_uninterrupted_training(vote, tmp_path, arm):
    assert len(vote.bits) == 48
    path = tmp_path / arm
    pool = Replay(arm, SEED)
    digest, _ = pilot.save(path, vote, pool)
    assert sha256(path.read_bytes()).hexdigest() == digest
    first = bytes(range(256)) * 4 + b"!"
    second = b"!" + bytes(range(256)) * 3
    one = pilot.cycle(vote, arm, path, digest, 0, first)
    with pytest.raises(ValueError, match="digest"):
        pilot.restore(path, digest, vote, pool, 1)
    with pytest.raises(ValueError, match="clock"):
        pilot.restore(path, one["snapshot_sha"], vote, pool, 2)
    after = pilot.trainer()
    two = pilot.cycle(after, arm, path, one["snapshot_sha"], 1, second)
    assert two["seen"] == 14 and two["step"] == 16 and two["replay_targets"] == 256
    assert two["cycle_ns"] > two["train_ns"] > 0
    # No-restart reference. Use the base trainer directly with the same raw rows.
    reference = pilot.trainer()

    def stock(row):
        x = torch.tensor(list(row))[None]
        loss, _, reference.margin_scale = pilot.train.chunked_margin_gated_loss(
            reference.model, x[:, :-1], x[:, 1:])
        reference.step(loss, reference.step_n / 3200)

    pool.session(first, stock)
    pool.session(second, stock)
    assert reference.flips == after.flips > 0
    assert reference.eta_mult == after.eta_mult
    assert torch.equal(reference.rng.get_state(), after.rng.get_state())
    for a, b in zip(reference.evid + reference.bits + list(reference.model.parameters()),
                    after.evid + after.bits + list(after.model.parameters()), strict=True):
        assert torch.equal(a, b)
    pilot.restore(path, two["snapshot_sha"], vote, pool, 2)
    assert len(pool.rows) == 14 and vote.step_n == 16


def test_no_partial_or_short_pilot():
    with pytest.raises(ValueError, match="incomplete"):
        pilot.run_pair([b""] * 100, [b""] * 5)


def test_screen_is_not_a_mode(monkeypatch):
    from training.experiments.k27.__main__ import main
    monkeypatch.setattr("sys.argv", ["k27", "SCREEN", "--archive", "unused", "--out", "unused"])
    with pytest.raises(SystemExit) as rejected:
        main()
    assert rejected.value.code == 2


@pytest.mark.parametrize("tamper", ["skip", "missing", "error"])
def test_preflight_requires_every_case_to_pass(tmp_path, tamper):
    from training.experiments.k27.__main__ import EXPECTED, inventory
    from xml.etree import ElementTree as ET
    root = ET.Element("testsuite")
    for name, n in EXPECTED.items():
        for i in range(n):
            ET.SubElement(root, "testcase", classname=f"tests.test_k27_{name}", name=str(i))
    path = tmp_path / "report.xml"
    ET.ElementTree(root).write(path)
    assert inventory(path) == EXPECTED
    if tamper == "missing":
        root.remove(root[0])
    else:
        ET.SubElement(root[0], "skipped" if tamper == "skip" else "error")
    ET.ElementTree(root).write(path)
    with pytest.raises(ValueError):
        inventory(path)
