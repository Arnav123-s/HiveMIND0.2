"""Fail closed on wrong streams, divergent live training, controls or meters.

Runs in the supervisor and deliberately imports neither Torch nor NumPy.
"""

import hashlib
import math
import random
from pathlib import Path

from .. import k14_contract as c
from ..k13 import data
from ..k13.data import require, sha
from ..k14 import audit as base
from ..k14.audit import TASKS
from ..k14.stats import OLD_CELLS as OLD
from ..k16.audit import events
from . import stats


def order(seed):
    i = c.SEEDS.index(seed) % 3
    return [*"NFT"[i:], *"NFT"[:i], "controls"]


def payloads(archive, seed, arm, pilot):
    if pilot and arm in ("T", "controls"):
        rng = random.Random(seed + 90000)
        return {b: rng.randbytes(c.PANEL * 9) for b in TASKS}
    return {b: c.panel(c.source(archive, i)) for i, b in enumerate(TASKS)}


def check_workers(workers, seed, pilot):
    require(list(workers) == order(seed), "worker order")
    pids, builds = set(), set()
    for arm, meter in workers.items():
        meta = base.read(Path(meter["log"]))
        pid = meter["root_pid"]
        require(
            meta["pid"] == pid and pid not in pids
            and meta["seed"] == seed and meta["arm"] == arm
            and meta["mode"] == ("PILOT" if pilot else "SCREEN")
            and meta["device"] == "cpu" and meta["threads"] == 1
            and meter["measurement_verified"] is True and meter["returncode"] == 0
            and not meter["stop_reason"] and meter["swap_peak_bytes"] == 0
            and meter["samples"] > 0 and 0 < meter["peak_bytes"] < 10**9,
            "worker receipt",
        )
        pids.add(pid)
        builds.add((meta["torch"], meta["numpy"]))
    require(len(builds) == 1, "mixed workers")


def _bank(replay):
    if replay is None:
        return None
    return dict(
        completed=replay.completed,
        history=[sha(b) for b in replay.reservoirs],
        **{k: sha(repr(getattr(replay, k).getstate()).encode())
           for k in ("insert", "draw", "mix")},
    )


def check_training(directory, seed, arm, archive, pilot):
    """Regenerate every sampler draw and consume the exact event sequence."""
    rows = events(directory, arm)
    replay = c.Replay(seed, arm) if arm == "F" else None
    panels = payloads(archive, seed, arm, pilot)
    tick = flips = read = dose = 0
    costs, probes = [], {}

    def event(kind):
        row = next(rows, None)
        require(row and row["kind"] == kind and row["tick"] == tick, f"{arm} {kind} {tick}")
        ns = row["read_ns" if kind == "probe" else "ns"]
        require(type(ns) is int and ns > 0, "missing time")
        return row

    def probe(key):
        nonlocal read
        row = event("probe")
        state = row["state"]
        require(
            row["key"] == key and row["panel"] == sha(panels[key[-1]])
            and len(bytes.fromhex(row["live_sha256"])) == 32
            and len(bytes.fromhex(state["engine"])) == 32
            and (state["moments"] is None) == (arm != "T"),
            "probe identity",
        )
        base.bits(row["score"])
        probes[key] = row
        if key in ("DA", "DB", "DC", "DD"):
            read += row["read_ns"]

    init = event("start")
    require(init["memory_bytes"] == (835344 if arm == "T" else 0), "memory payload")
    for i, book in enumerate(TASKS):
        rng = random.Random(seed + c.OFFSETS[i])
        stream = c.source(archive, i)[: c.k.TRAIN_END]
        probe("entry_" + book)
        charge = event("stage")["ns"] + (0 if i else init["ns"])
        stage = replay.stage() if replay else None
        for step in range(1, c.STEPS[i] + 1):
            starts = data.draw_starts(rng)
            raw = c.windows(stream, starts)
            batch = replay.batch(raw) if replay else raw
            if stage is not None:
                stage.add(raw)
            tick += 1
            row = event("update")
            require(row["ns"] == row["wall_ns"], "update charge")
            flips = base.validate_update(
                row, tick, "N" if not i else arm, starts, raw, batch, flips
            )
            dose += row["replay_rows"]
            charge += row["ns"]
            if step == c.STEPS[i] - 16:
                probe("early_" + book)
        for seen in TASKS[: i + 1]:
            probe(book + seen)
        if replay:
            replay.close(stage, c.STEPS[i] * c.k.BATCH)
        close = event("close")
        require(close["bank"] == _bank(replay), "replay history or RNG drift")
        costs.append(charge + close["ns"])
    require(
        next(rows, None) is None and tick == c.TOTAL
        and dose == (1344 if arm == "F" else 0), "log tail, clock or dose"
    )
    return probes, dict(per_book=costs, ns=sum(costs[1:]), total=sum(costs), read=read)


def omitted_mass(cell, rho):
    """Closed form, independent of the worker's omission loop."""
    end, left = (TASKS.index(b) for b in cell)
    n, removed = base.ENDS[end], c.STEPS[left]
    age = n - base.ENDS[left]
    return ((1 - rho**n) - rho**age * (1 - rho**removed)) / (1 - rho)


def verify_controls(directory, probes, pilot):
    n, f, t = (probes[a] for a in "NFT")
    ctrl = base.read(directory / "controls.json")
    require(
        ctrl["states"] == {k: v["state"]["moments"] for k, v in t.items()}
        and set(ctrl["cells"]) == set(OLD), "moment reconstruction"
    )
    for key in n:
        for arm in ([t, f] if key in ("entry_A", "early_A", "AA", "entry_B") else [t]):
            for field in ("engine", "rates"):
                require(arm[key]["state"][field] == n[key]["state"][field], "learner drift")
            if arm is f or not pilot:
                require(arm[key]["live_sha256"] == n[key]["live_sha256"], "live logits")
    result = {a: {k: r["score"] for k, r in panels.items()} for a, panels in probes.items()}
    result.update(L={}, H={})
    for key, row in ctrl["cells"].items():
        scores, hashes = row["scores"], row["hashes"]
        with (directory / f"{key}.views").open("rb") as view:
            digest = hashlib.file_digest(view, "sha256").hexdigest()
        require(
            row["target"] == key[-1] and row["panel"] == t[key]["panel"]
            and row["full"] == ctrl["states"][key] != row["omission"]
            and all(len(bytes.fromhex(v)) == 32 for v in
                    (row["full"], row["omission"], hashes["delta"], hashes["sham"]))
            and hashes["live"] == digest == t[key]["live_sha256"]
            and hashes["delta"] != hashes["sham"]
            and set(scores) == set("NTLH")
            and scores["T"] == result["T"][key]
            and (pilot or scores["N"] == result["N"][key])
            and all(math.isclose(v, omitted_mass(key, rho), rel_tol=1e-12)
                    for v, rho in zip(row["mass"], (4095/4096, 31/32), strict=True)),
            "omission, matched exposure or spool mismatch",
        )
        base.bits(scores["N"])
        for arm in "LH":
            result[arm][key] = scores[arm]
    return result


def check_seed(directory, seed, workers, archive, *, pilot):
    check_workers(workers, seed, pilot)
    probes, costs = {}, {}
    for arm in "NFT":
        probes[arm], costs[arm] = check_training(directory, seed, arm, archive, pilot)
    scores = verify_controls(directory, probes, pilot)
    row = dict(seed=seed, costs=costs, **stats.pair(scores, pilot=pilot))
    for arm in "NT":
        name = arm.lower() + "_"
        row[name + "peak"] = workers[arm]["peak_bytes"]
        for key in ("ns", "total", "read"):
            row[name + key] = costs[arm][key]
    return row
