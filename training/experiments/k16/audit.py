"""Verify K14 training tapes and the K16 reads before any cost or score test."""

import json
from pathlib import Path

from .. import k14_contract as c
from .. import k16_contract as k
from ..k13.data import require, sha
from ..k14 import audit as base


def order(seed):
    i = c.SEEDS.index(seed) % len(k.TRAJECTORIES)
    return ["A", *k.TRAJECTORIES[i:], *k.TRAJECTORIES[:i], "controls"]


def verify_workers(workers, seed, pilot):
    require(list(workers) == order(seed), "worker sequence")
    pids = set()
    for arm, row in workers.items():
        meta = base.read(Path(row["log"]))
        require(
            meta["pid"] == row["root_pid"]
            and meta["pid"] not in pids
            and meta["seed"] == seed
            and meta["arm"] == arm
            and meta["mode"] == ("PILOT" if pilot else "SCREEN")
            and meta["device"] == "cpu"
            and meta["threads"] == 1
            and row["measurement_verified"]
            and row["returncode"] == 0
            and not row["stop_reason"]
            and not row["swap_peak_bytes"]
            and row["samples"] > 0
            and row["peak_bytes"] > 0,
            "unverified arm",
        )
        pids.add(meta["pid"])


def score(row):
    return {
        k: row[k] for k in ("correct_bits", "top1", "bpb", "n", "prediction_sha256")
    }


def events(directory, arm):
    with (directory / f"{arm}.jsonl").open() as f:
        for line in f:
            yield json.loads(line)


def readouts(directory, arm, probes, pilot, controls):
    """Follow the capture clock separately from the task entry clock."""
    history, captures, read_ns = [], [], 0
    endpoint = probes["N"]["AA"]["switches"] if arm != "A" else None
    for row in events(directory, arm):
        if row["kind"] == "stage" and arm == "F":
            event = row["capture"]
            history.insert(0, endpoint)
            require(
                event["frames"] == history
                and type(event["wall_ns"]) is int
                and event["wall_ns"] > 0
                and type(event["cpu_ns"]) is int
                and event["cpu_ns"] >= 0,
                "capture order or timing",
            )
            captures.append(event["wall_ns"])
        if row["kind"] != "probe":
            continue
        key = row["key"]
        require(
            type(row["read_ns"]) is int and 0 < row["read_ns"] <= row["wall_ns"],
            "invalid read time",
        )
        if key in (*k.FINAL, "DD"):
            read_ns += row["read_ns"]
        if arm == "A":
            for name in "NRFS":
                probes[name][key] = row
        else:
            probes[arm][key] = row
        require(len(bytes.fromhex(row["switches"])) == 32, "switch hash")
        if arm != "F":
            require(not row["frames"] and score(row) == row["served"], "plain read")
            continue
        if key in ("BB", "CC"):
            endpoint = row["switches"]
        if key in ("entry_C", "entry_D"):
            require(row["switches"] == endpoint, "entry switch drift")
        depth = len(history)
        require(
            len(row["frames"]) == depth and (pilot or row["frames"] == history),
            "served frames",
        )
        trace = (directory / f"{key}.f64").read_bytes()
        require(
            len(trace) == base.LABELS * (depth + 1) * 8
            and sha(trace) == row["posterior_sha256"],
            "posterior log",
        )
        probes["S"][key] = row["served"]
        if key in k.OLD:
            saved = controls["cells"][key]
            age = ord(key[0]) - ord(key[1])
            require(
                saved["age"] == age
                and saved["live"] == score(row)
                and saved["served"] == row["served"]
                and saved["posterior_sha256"] == row["posterior_sha256"]
                and set(saved["scores"]) == set("ULH" if key == "DA" else "UL"),
                "control source or omission",
            )
            for name, panel in saved["scores"].items():
                probes[name][key] = panel
            if key == "DA":
                h = saved["sham"]
                require(
                    controls["engine"] == row["state"]["engine"]
                    and h["real_sha256"] == row["frames"][age - 1]
                    and len(bytes.fromhex(h["sham_sha256"])) == 32
                    and h["sham_sha256"] != h["real_sha256"]
                    and len(h["directions"]) == 12,
                    "sham fork",
                )
    if arm == "F":
        require(len(captures) == 3, "three captures required")
    return read_ns, captures


def check_seed(directory, seed, workers, archive, *, pilot):
    verify_workers(workers, seed, pilot)
    streams = [c.source(archive, i) for i in range(4)]
    controls = base.read(directory / "controls.json")
    require(set(controls["cells"]) == set(k.OLD), "control panels")
    probes = {name: {} for name in k.ARMS}
    shared = base.check_phase(directory, seed, "A", streams, None, False)
    readouts(directory, "A", probes, pilot, controls)
    costs = {}
    for arm in k.TRAJECTORIES:
        result = base.check_phase(directory, seed, arm, streams, shared, False)
        read, captures = readouts(directory, arm, probes, pilot, controls)
        closes = [
            r["wall_ns"]
            for r in events(directory, arm)
            if r["kind"] == "close" and r["task"] != "A"
        ]
        # The same three closes already enter K14's B-D charge. Only F's
        # three post-entry captures are extra. A preparation enters totals once.
        costs[arm] = {
            "bcd_ns": result["bcd_ns"] + sum(captures),
            "total_ns": result["total_ns"] + sum(captures),
            "close_ns": closes,
            "capture_ns": captures,
            "read_ns": read,
        }
    row = {
        "seed": seed,
        **k.pair(probes),
        "costs": costs,
        "a_replay_preparation_ns": shared["prep_ns"],
        "s_ns": costs["F"]["bcd_ns"],
        "n_ns": costs["N"]["bcd_ns"],
        "s_read": costs["F"]["read_ns"],
        "n_read": costs["N"]["read_ns"],
        "s_peak": workers["F"]["peak_bytes"],
        "n_peak": workers["N"]["peak_bytes"],
        "a_peak": workers["A"]["peak_bytes"],
    }
    return row
