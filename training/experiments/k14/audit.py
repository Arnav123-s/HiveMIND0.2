"""Rebuild seed statistics from raw logs, independently replaying the input tapes."""

import json
import math
import random
import statistics

from .. import k14_contract as c
from ..k13 import data
from ..k13.data import require, sha
from . import stats
from .meter import peaks

TASKS = "ABCD"
ENDS = (400, 512, 624, 736)
LABELS = c.PANEL * c.k.CONTEXT


def read(path):
    return json.loads(path.read_text())


def bits(score):
    raw = bytes.fromhex(score["correct_bits"])
    value = int.from_bytes(raw, "little")
    require(
        len(raw) * 8 == score["n"] == LABELS
        and score["top1"] == value.bit_count() / LABELS
        and 0 <= score["bpb"] < math.inf
        and len(bytes.fromhex(score["prediction_sha256"])) == 32,
        "panel score, finite bpb or bitset",
    )
    return value


def metrics(probes):
    """A prediction ID is 8 * occurrence + causal position, stable across probes."""
    correct = {k: bits(v) for k, v in probes.items()}
    p = {key: probes[key]["top1"] for key in stats.CELLS}
    bpb = {i: probes[i + i]["bpb"] for i in TASKS}
    cohorts = {}
    for i in "ABC":
        ids = ~correct["entry_" + i] & correct["early_" + i] & correct[i + i]
        n, retained = ids.bit_count(), (ids & correct["D" + i]).bit_count()
        cohorts[i] = {
            "acquired": n,
            "lost": n - retained,
            "Q": retained / n if n else None,
        }
    return {
        "p": p,
        "bpb": bpb,
        "cohorts": cohorts,
        "all_mean": statistics.mean(p["D" + i] for i in TASKS),
        "old_mean": statistics.mean(p["D" + i] for i in "ABC"),
        "forgetting": {i: p[i + i] - p["D" + i] for i in "ABC"},
        "gains": [probes["entry_" + i]["bpb"] - bpb[i] for i in "BCD"],
    }


def realized_shares(seed):
    # Reconstruct provenance offline. No per-slot task IDs in F.
    rng = random.Random(seed + 60000)
    ids = ["A"] * c.k.CAPACITY
    shares = {"A": {"A": len(ids)}}
    for t, task in enumerate("BCD", 2):
        ids = [task if rng.randrange(t) == 0 else old for old in ids]
        shares[task] = {i: ids.count(i) for i in TASKS[:t]}
    return shares


def validate_update(row, tick, arm, starts, raw, batch, flips):
    n = 4 if arm in "RF" else 0
    require(
        row["step"] == row["tick"] == tick
        and row["eta"] == c.eta_at(tick)
        and tuple(row["lrs"]) == c.ADAM_LRS,
        "optimizer clock or rates",
    )
    require(
        row["starts"] == data.hash_starts(starts)
        and row["fresh"] == sha(raw)
        and len(batch) == (64 + n) * 9
        and row["replay_rows"] == n
        and row["replay"] == sha(batch[len(raw) :]),
        "fresh or replay tape/dose",
    )
    require(
        0 <= row["loss"] < math.inf
        and 0 <= row["insert_ns"] <= row["wall_ns"]
        and all(
            type(row[k]) is int and row[k] >= 0
            for k in ("committed", "vetoed", "proposed", "flips_total")
        )
        and (arm == "L" or row["vetoed"] == 0)
        and row["committed"]
        == row["proposed"] - row["vetoed"]
        == row["flips_total"] - flips,
        "loss or flip accounting",
    )
    return row["flips_total"]


def check_seed(directory, seed, worker, archive, *, pilot):
    meta = read(directory / "seed.json")
    shift = c.SEEDS.index(seed) % 4
    require(
        meta["order"] == c.ARMS[shift:] + c.ARMS[:shift]
        and meta["pilot"] is pilot
        and meta["seed"] == seed
        and meta["pid"] == worker["root_pid"]
        and meta["device"] == "cpu"
        and meta["threads"] == 1,
        "seed metadata",
    )
    rss = peaks(worker)
    streams = []
    for j, task in enumerate(TASKS):
        s = c.source(archive, j)
        require(
            meta["sources"][task]
            == {"stream": sha(s), "member": c.TASKS[j], "panel": sha(c.panel(s))},
            "source hashes",
        )
        streams.append(s)
    shared = check_phase(directory, seed, "A", streams, None, pilot)
    arms = {
        arm: check_phase(directory, seed, arm, streams, shared, pilot)
        for arm in meta["order"]
    }
    cohort = arms["N"]["cohorts"]["A"]
    if pilot:
        return {"seed": seed, **cohort, "d_bpb_drop": arms["N"]["gains"][-1]}
    effects = stats.effects(
        {a: (v["p"], v["bpb"], v["cohorts"]["A"]["Q"]) for a, v in arms.items()}
    )
    return {
        "seed": seed,
        "arms": arms,
        "effects": effects,
        "acquired": cohort["acquired"],
        "lost": cohort["lost"],
        "gains": arms["N"]["gains"],
        "f_ns": arms["F"]["bcd_ns"],
        "n_ns": arms["N"]["bcd_ns"],
        "f_peak": rss["F"],
        "n_peak": rss["N"],
        "a_peak": rss["A"],
        "a_replay_preparation_ns": shared["prep_ns"],
        "f_history_counts": realized_shares(seed),
    }


def check_phase(directory, seed, arm, streams, shared, pilot, *,
                events=None, probe_keys=None, books=4):
    """Consume the exact event sequence, including the short timing-only B prefix."""
    short = pilot and arm in "RLF"
    tick, flips = (0, 0) if arm == "A" else (400, shared["flips"])
    replay = c.Replay(seed, "F" if arm == "A" else arm)
    # Other protocols can supply a validated fork prefix, stop after B and
    # request a subset of probes. The K14 path always checks its entire log.
    require(books in (2, 4) and (books == 4 or probe_keys is not None), "audit horizon")
    rows = iter(events) if events is not None else iter(
        json.loads(line)
        for line in (directory / f"{arm}.jsonl").read_text().splitlines()
    )
    probes = {} if arm == "A" else shared["probes"].copy()
    charge = prep = locked = 0
    tapes = [random.Random(seed + off) for off in c.OFFSETS]

    def event(kind):
        row = next(rows, None)
        require(
            row and row["kind"] == kind and row["tick"] == tick,
            f"{arm} {kind} at {tick}",
        )
        if kind in ("stage", "update", "close", "probe"):
            require(
                all(type(row[k]) is int and row[k] >= 0 for k in ("wall_ns", "cpu_ns"))
                and row["wall_ns"] > 0,
                "invalid timing",
            )
        return row

    def check_state(state, stage=None):
        def digest(rng):
            return sha(repr(rng.getstate()).encode())

        require(
            len(bytes.fromhex(state["engine"])) == 32
            and state["external"] == [digest(t) for t in tapes[2:]]
            and state["stage"] == ([stage.seen, sha(stage.raw)] if stage else None)
            and state["bank"]
            == {
                "completed": replay.completed,
                "history": [sha(raw) for raw in replay.reservoirs],
                **{k: digest(getattr(replay, k)) for k in ("insert", "draw", "mix")},
            },
            "invalid engine, replay state or external tape",
        )
        require(
            (state["mask"] is not None) == (arm == "L" and replay.completed > 0),
            "unexpected mask",
        )

    def probe(key, stage=None):
        if probe_keys is not None and key not in probe_keys:
            return
        row = event("probe")
        require(row["key"] == key and key not in probes, "panel order")
        check_state(row["state"], stage)
        bits(row)
        probes[key] = row

    def close(j, stage):
        nonlocal locked
        row = event("close")
        count = c.STEPS[j] * 64 if stage else 0
        require(row["task"] == TASKS[j] and row["staged"] == count, "close count")
        replay.close(stage, count)
        check_state(row["state"])
        groups = row["groups"]
        if arm == "L":
            require(
                len(groups) == 24
                and sum(g["eligible"] for g in groups) == c.k.SWITCHES
                and sum(g["incumbents"] for g in groups) == locked
                and all(
                    g["added"] == min(g["free"], g["eligible"] // 8)
                    and g["locked"] == g["incumbents"] + g["added"]
                    for g in groups
                ),
                "lock counts",
            )
            locked = sum(g["locked"] for g in groups)
        else:
            require(not groups, "unexpected locks")
        return row["wall_ns"]

    if arm != "A":
        if arm in "RF":
            replay.reservoirs.append(shared["bank"].copy())
            replay.insert.setstate(shared["insert"])
            replay.completed = 1
        state = event("fork")["state"]
        check_state(state)
        require(
            all(v == shared["state"][k] for k, v in state.items() if k != "bank"),
            "A checkpoint mismatch",
        )
        if arm in "NL":
            prep = close(0, None)

    for j in [0] if arm == "A" else [1] if short else range(1, books):
        task = TASKS[j]
        if j != 1:
            probe("entry_" + task)
        row = event("stage")
        stage = replay.stage()
        require(
            row["task"] == task
            and row["history_bytes"] == len(replay.reservoirs) * c.BYTES
            and row["staging_bytes"] == (c.BYTES if stage else 0),
            "buffer bytes",
        )
        if arm == "A":
            prep += row["wall_ns"]
        else:
            charge += row["wall_ns"]
        for step in range(1, c.STEPS[j] + 1):
            starts = data.draw_starts(tapes[j])
            raw = c.windows(streams[j], starts)
            if stage:
                stage.add(raw)
            if short and step > 8:
                continue
            tick += 1
            row = event("update")
            require(row["task"] == task, "task sequence")
            flips = validate_update(
                row, tick, arm, starts, raw, replay.batch(raw), flips
            )
            charge += row["wall_ns"] - (row["insert_ns"] if arm == "A" else 0)
            if arm == "A":
                prep += row["insert_ns"]
            if tick == ENDS[j] - 16:
                probe("early_" + task, stage)
        if not short:
            for i in TASKS[: j + 1]:
                probe(task + i, stage)
            if j == 0:
                probe("entry_B", stage)
        cost = close(j, stage)
        if arm == "A":
            prep += cost
        else:
            charge += cost
    end = event("checkpoint" if arm == "A" else "end")
    check_state(end["state"])
    require(
        next(rows, None) is None and end["allocations"]["switch_count"] == c.k.SWITCHES,
        "unexpected log tail or engine",
    )
    if arm == "A":
        return {
            "state": end["state"],
            "flips": flips,
            "probes": probes,
            "bank": replay.reservoirs[0],
            "insert": replay.insert.getstate(),
            "learn_ns": charge,
            "prep_ns": prep,
        }
    if not short:
        if probe_keys is not None:
            require(probes.keys() == shared["probes"].keys() | set(probe_keys), "probe coverage")
        result = metrics(probes) if probe_keys is None else {}
        # B-D excludes A preparation entirely. The end-to-end charge
        # includes it once for each replay arm, and A's mask for L.
        total = (
            shared["learn_ns"] + charge + (shared["prep_ns"] if arm in "RF" else prep)
        )
        return dict(
            result,
            bcd_ns=charge,
            total_ns=total,
            locked=locked,
            replay_rows=sum(c.STEPS[1:books]) * c.k.REPLAY_DRAW if arm in "RF" else 0,
            flips=flips,
        )
