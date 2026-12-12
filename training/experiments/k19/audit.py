"""Rebuild all draws, origin assignments and teacher interventions outside workers."""

import json
import math
import random
from pathlib import Path

from .. import k14_contract as stream
from ..k13 import data
from ..k13.data import require, sha
from ..k14 import audit as base
from . import stats, timing

TASKS = "ABCD"


def order(seed):
    shift = stream.SEEDS.index(seed)
    return ["A", *stats.ARMS[shift:], *stats.ARMS[:shift]]


def verify_workers(workers, seed, pilot):
    require(list(workers) == order(seed), "worker order")
    pids = set()
    platforms = set()
    for role, row in workers.items():
        meta = base.read(Path(row["log"]))
        pid = row["root_pid"]
        require(
            meta["seed"] == seed
            and meta["role"] == role
            and meta["mode"] == ("PILOT" if pilot else "SCREEN")
            and meta["pid"] == pid
            and pid not in pids
            and row["observed_pids"] == [pid]
            and meta["device"] == "cpu"
            and meta["threads"] == 1
            and len(meta["affinity"]) == 1
            and row["returncode"] == 0
            and row["reaped_exit_codes"] == {str(pid): 0}
            and row["measurement_verified"] is True
            and not row["stop_reason"]
            and row["samples"] > 0
            and row["swap_peak_bytes"] == 0
            and row["job_ceiling_bytes"] == timing.JOB_BYTES
            and row["peak_bytes"]
            == max(row["sampled_peak_bytes"], row["kernel_high_water_bytes"])
            and 0 < row["peak_bytes"] < timing.JOB_BYTES
            and all(0 < row[k] < math.inf for k in ("cpu_seconds", "wall_seconds")),
            "missing or contaminated worker",
        )
        pids.add(pid)
        platforms.add((meta["torch"], meta["numpy"], *meta["affinity"]))
    require(len(platforms) == 1, "worker platform drift")


def _panels(rows, hashes):
    panels = {}
    read = 0
    for row in rows:
        if row["kind"] == "probe":
            key = row["key"]
            require(
                row["panel"] == hashes[key[-1]]
                and type(row["read_ns"]) is int
                and 0 < row["read_ns"] <= row["wall_ns"],
                "served panel or read clock",
            )
            panels[key] = {
                k: row[k] for k in ("n", "top1", "bpb", "prediction_sha256", "correct_bits")
            }
            if key in (*stats.FINAL, "DD"):
                read += row["read_ns"]
    return panels, read


def tapes(seed, shared, streams):
    """Reference F row history and provenance generated without the learner."""
    rng = random.Random(seed + 60000)
    draw = data.tape(seed, "draw")
    insert = data.tape(seed, "insert")
    insert.setstate(shared["insert"])
    slots = [("A", j) for j in range(stream.k.CAPACITY)]
    sources = {"A": sha(shared["bank"])}

    def targets(rows):
        return [bytes(rows[i + 1 : i + 9]) for i in range(0, len(rows), 9)]

    hard = {"A": targets(shared["bank"])}
    plan = {}
    for index, task in enumerate("BCD", 1):
        stage = data.Reservoir(0)
        stage.insert_rng = insert
        fresh = random.Random(seed + stream.OFFSETS[index])
        for _ in range(stream.STEPS[index]):
            stage.add(stream.windows(streams[index], data.draw_starts(fresh)))
        sources[task] = sha(stage.raw)
        hard[task] = targets(stage.raw)
        draws = [
            slots[draw.randrange(len(slots))]
            for _ in range(stream.STEPS[index] * stream.k.REPLAY_DRAW)
        ]
        slots = [
            (task, j) if rng.randrange(index + 1) == 0 else old for j, old in enumerate(slots)
        ]
        plan[task] = (draws, slots)
    return sources, plan, hard


def _teacher(folder, task, event, expected, engine):
    raw = (folder / f"{task}.trace").read_bytes()
    require(
        len(raw) == stream.k.CAPACITY * 8
        and event["source"] == expected
        and event["trace"] == sha(raw)
        and event["engine"] == engine
        and type(event["wall_ns"]) is int
        and event["wall_ns"] > 0
        and type(event["cpu_ns"]) is int
        and event["cpu_ns"] > 0,
        "teacher receipt",
    )
    return [raw[i : i + 8] for i in range(0, len(raw), 8)]


def _intervene(role, draws, original, truth):
    """Independent occurrence-level control oracle. Preserve every sham label vector."""
    labels = original.copy()
    if role == "W":
        return truth
    if role == "T":
        return labels
    ids = sorted(
        (i for i, (task, _) in enumerate(draws) if task == role[1]), key=lambda i: draws[i][1]
    )
    if ids:
        for j, i in enumerate(ids):
            if role[0] == "L":
                labels[i] = truth[i]
            else:
                donor = ids[(j + len(ids) // 2) % len(ids)]
                require(draws[donor] != draws[i], "same-slot sham")
                labels[i] = original[donor]
        require(any(labels[i] != original[i] for i in ids), "inert intervention")
    return labels


def trace_audit(folder, role, rows, reference):
    sources, plan, hard = reference
    engines = {r["task"]: r["state"]["engine"] for r in rows if r["kind"] == "close"}
    tables, extra = {}, 0
    stages = [r for r in rows if r["kind"] == "stage"]
    if role != "W":
        captures = {"A": (stages[0]["capture"], rows[0]["state"]["engine"])}
        for r in rows:
            if r["kind"] == "close":
                captures[r["task"]] = (r["capture"], engines[r["task"]])
        for task, (event, digest) in captures.items():
            tables[task] = _teacher(folder, task, event, sources[task], digest)
            extra += event["wall_ns"]
    for task, (draws, merged) in plan.items():
        actual = b"".join(
            bytes.fromhex(r["trace"])
            for r in rows
            if r["kind"] == "update" and r["task"] == task
        )
        truth = [hard[t][j] for t, j in draws]
        if role == "W":
            expected = truth
        else:
            original = [tables[t][j] for t, j in draws]
            if len(role) == 2 and task > role[1]:
                require(any(t == role[1] for t, _ in draws), "missing target exposure")
            expected = _intervene(role, draws, original, truth)
            table = b"".join(tables[t][j] for t, j in merged)
            close = next(r for r in rows if r["kind"] == "close" and r["task"] == task)
            require(sha(table) == close["table"], "label merge drift")
        require(actual == b"".join(expected), "wrong teacher exposure")
    return extra


def check_seed(directory, seed, workers, archive, pilot):
    verify_workers(workers, seed, pilot)
    streams = [stream.source(archive, i) for i in range(4)]
    real = {t: sha(stream.panel(s)) for t, s in zip(TASKS, streams, strict=True)}
    rng = random.Random(seed + 90000)
    synthetic = {t: sha(rng.randbytes(stream.PANEL * 9)) for t in TASKS}
    shared = base.check_phase(directory / "A", seed, "A", streams, None, False)
    reference = tapes(seed, shared, streams)
    panels, costs, endpoints = {}, {}, {}
    common, _ = _panels(shared["probes"].values(), real)
    for role in stats.ARMS:
        folder = directory / role
        arm = role if role in ("N", "R") else "F"
        only = None if role in ("N", "T") else stats.required_panels(role) - set(stats.SHARED)
        result = base.check_phase(folder, seed, arm, streams, shared, False, probe_keys=only)
        rows = [json.loads(line) for line in (folder / f"{arm}.jsonl").read_text().splitlines()]
        hashes = synthetic if pilot and role != "N" else real
        served, read = _panels(rows, hashes)
        panels[role] = {**common, **served}
        endpoints[role] = {
            r["task"]: r["state"]["engine"] for r in rows if r["kind"] == "close"
        }
        extra = 0
        if role not in ("N", "R", "F"):
            extra = trace_audit(folder, role, rows, reference)
        probe_ns = sum(r["read_ns"] for r in rows if r["kind"] == "probe")
        require(
            result["bcd_ns"] + extra + probe_ns <= workers[role]["wall_seconds"] * 1e9,
            "charge exceeds worker lifetime",
        )
        costs[role] = {
            "train_ns": result["bcd_ns"] + extra,
            "total_ns": result["total_ns"] + extra,
            "peak_bytes": workers[role]["peak_bytes"],
            "read_ns": read,
        }
    for role in ("LA", "LB", "LC", "HA", "HB", "HC"):
        for t in TASKS[: TASKS.index(role[1]) + 1]:
            name = f"{t}.trace"
            require(
                (directory / role / name).read_bytes() == (directory / "T" / name).read_bytes(),
                "control teacher mismatch",
            )
        for t in TASKS[1 : TASKS.index(role[1]) + 1]:
            require(endpoints[role][t] == endpoints["T"][t], "pre-intervention drift")
    require(endpoints["W"]["B"] == endpoints["LA"]["B"], "A omission != hard replay")
    require(endpoints["R"]["B"] == endpoints["F"]["B"], "R/F state mismatch")
    return stats.summarize(seed, panels, costs)
