"""Frozen checkpoint diagnostic tests; no trainer changes required."""
import random

import pytest
import torch

from training.experiments import frozen_checkpoint as diag
from training.experiments import micro_lab as lab


@pytest.fixture(autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_telemetry_is_inert():
    proof = diag.check_inert()
    assert proof["identical_step_digests"]
    assert proof["flips"] > 0


def test_capture_replay_and_two_paths(tmp_path):
    config = dict(steps=12, bs=8, dim=16, held_n=16, eval_every=12)
    window, checkpoint = (5, 8), 5
    paths = [tmp_path / name for name in ("a.pt", "b.pt")]
    rows = [diag.capture("sub", 202, path, config=config, window=window,
                         checkpoint=checkpoint, audit=True) for path in paths]
    first, second = rows
    assert first["events"] == second["events"]
    assert first["digests"] == second["digests"]
    assert first["run"] == second["run"]
    assert first["events"]
    assert {e["step"] for e in first["events"]} <= set(range(5, 9))
    assert len(first["events"]) == first["run"]["flip_telemetry"]["total_window_flips"]
    rng = random.Random(202)
    for step in range(1, 13):
        batch = lab.make_batch("sub", rng, 8)
        if step in first["batches"]:
            assert all(torch.equal(a, b) for a, b in zip(batch, first["batches"][step]))
    frozen = diag.Frozen(paths[0])
    for event in first["events"][:3]:
        coord, batch = diag.coordinate(event), first["batches"][event["step"]]
        before = frozen.baseline(batch)
        delta = frozen.change(coord, batch, before)
        assert frozen.baseline(batch) == before
        assert frozen.change(coord, batch, before) == delta
    # Exercise the full report pipeline on a deliberately bounded fixture.
    bounded = {**first, "events": first["events"][:3]}
    journal = tmp_path / "journal.jsonl"
    a = diag.measure("sub", bounded, paths[0], held_n=16, journal=journal)
    b = diag.measure("sub", bounded, paths[1], held_n=16)
    assert a == diag.measure("sub", bounded, paths[0], held_n=16, journal=journal)
    batch = diag.pack_examples(lab.held_set("sub", 16, seed=777000))
    prefix = diag.HeldPrefix(frozen.model, batch)
    baseline = frozen.baseline(batch)
    for layer in range(len(frozen.layers)):
        coord = (layer, 0, 0)
        assert frozen.change(coord, batch, baseline, prefix, verify_full=True) == \
            frozen.change(coord, batch, baseline)
    assert a == b
    assert a["exact_agreement"]
    assert a["summaries"]["all"]["n"] == 3


def test_pack_examples(monkeypatch):
    rows = [("1+3", "4"), ("100+20", "120")]
    actual = diag.pack_examples(rows)
    stream = iter(rows)
    monkeypatch.setattr(lab, "gen_example", lambda task, rng: next(stream))
    expected = lab.make_batch("add", None, len(rows))
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))


def test_aggregates():
    events = [dict(nominated_delta=n, fresh_delta=f) for n, f in
              [(-4., 2.), (-2., -1.), (0., 0.), (2., -3.)]]
    summary = diag.summarize(events)
    all_ = summary["all"]
    assert all_["nominated"] == dict(mean=-1., median=-1., q1=-2.5, q3=.5)
    assert all_["fresh"] == dict(mean=-.5, median=-.5, q1=-1.5, q3=.5)
    assert all_["fresh_harm_fraction"] == .25
    assert all_["nominated_total_benefit"] == 4
    assert all_["fresh_total_benefit"] == 2
    assert summary["largest_magnitude"]["fresh_harm_fraction"] == 1.
    assert diag.summarize([])["all"]["n"] == 0
    assert diag.summarize([])["all"]["fresh_harm_fraction"] is None


def test_stride_and_prior_reuse(tmp_path):
    counts = [22347, 22583, 19486, 17916]
    assert [diag.sample_stride(n) for n in counts] == [11, 11, 10, 9]
    assert [len(diag.sample_indices(n, diag.sample_stride(n))) for n in counts] == [
        2032, 2053, 1949, 1991]
    p = tmp_path / "checkpoint.pt"
    data = diag.capture("add", 101, p, config=dict(steps=10, bs=8, dim=16,
                        held_n=8, eval_every=10), window=(5, 6), checkpoint=5)
    assert len(data["events"]) >= 4
    data = {**data, "events": data["events"][:4]}
    all_ = diag.measure("add", data, p, held_n=8)
    old = tmp_path / "old.jsonl"
    import json
    order = diag.census_order(4)
    with old.open("w") as f:
        f.write(json.dumps(diag.journal_header("add", data, p, 8)) + "\n")
        for idx in order:
            e = dict(all_["events"][idx])
            e.pop("capture_index")
            f.write(json.dumps(e) + "\n")
    sample = diag.measure("add", data, p, held_n=8, stride=2, previous_journal=old)
    assert sample["events"] == all_["events"][::2]
    assert sample["supplementary"]["events"] == all_["events"][1::2]
    assert sample["reused_from_census"] == 2
    assert sample["recorded_events"] == 4
    assert sample["sample_target"] == sample["measured_events"] == 2
    assert sample["summaries"]["all"]["n"] == 2
