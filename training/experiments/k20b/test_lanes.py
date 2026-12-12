"""Synthetic coordination tests. No text, network or model access."""
import os
import time

import pytest

from training.experiments.k20b import lanes


def toy(seed, treated, barrier, args):
    if treated and args.get("action") == "crash":
        os._exit(10)
    if args.get("action") == "delay":
        time.sleep(10)
    if treated and args.get("action") == "unmatched":
        barrier.wait()
    events = []
    for i in range(3):
        if treated == bool(i % 2):
            time.sleep(.01)
        ready = time.monotonic_ns()
        barrier.wait()
        events.append((ready, time.monotonic_ns()))
    return dict(seed=seed, treated=treated, events=events, cpu=sorted(os.sched_getaffinity(0)))


def test_interleaving_and_barrier():
    allowed = os.sched_getaffinity(0)
    cpus = lanes.choose_cpus()
    for index in (0, 1):
        pair = lanes.run_pair(toy, 2100 + index, index, cpus, {})
        r = pair["resources"]
        assert r["cpu_s"] > 0 and r["wall_s"] > 0 and r["polls"] > 0
        assert 0 < r["peak_bytes"] < lanes.RAM and r["swap_bytes"] == 0
        assert r["peak_bytes"] == r["parent_peak_bytes"] + sum(r[a]["peak_bytes"] for a in lanes.ARMS)
        assert r["control"]["physical_core"] != r["treatment"]["physical_core"]
        for i, arm in enumerate(lanes.ARMS):
            lane = (index + i) % 2
            assert r[arm]["lane"] == lane and r[arm]["waits"] == 3
            assert r[arm]["cpu"] == cpus[lane] and pair[arm]["cpu"] == [cpus[lane]]
            assert pair[arm]["seed"] == 2100 + index and pair[arm]["treated"] == bool(i)
        for left, right in zip(pair["control"]["events"], pair["treatment"]["events"], strict=True):
            assert max(left[0], right[0]) <= min(left[1], right[1])
        assert os.sched_getaffinity(0) == allowed


def test_topology_and_invalid_arguments(monkeypatch):
    cores = {i: dict(physical_core=[0, i // 2], l2=str(i // 4)) for i in range(5)}
    monkeypatch.setattr(lanes, "_cores", lambda: cores)
    assert lanes.choose_cpus() == (0, 4)
    for cpus in [(0,), (0, 0), (0, 1), (0, 8)]:
        with pytest.raises(ValueError, match="physical"):
            lanes.run_pair(toy, 1, 0, cpus, {})
    for seed in [-1, 2**64, True]:
        with pytest.raises(ValueError, match="budget"):
            lanes.run_pair(toy, seed, 0, (0, 4), {})


@pytest.mark.parametrize("action,limits", [
    ("crash", {}), ("unmatched", {}), ("delay", {"timeout": .12}),
    ("delay", {"ram_limit": 1}), ("delay", {"cpu_budget": .00001})])
def test_worker_failure_or_limit(action, limits):
    allowed = os.sched_getaffinity(0)
    with pytest.raises(RuntimeError, match="failed|budget"):
        lanes.run_pair(toy, 1, 0, lanes.choose_cpus(), {"action": action}, **limits)
    assert os.sched_getaffinity(0) == allowed
