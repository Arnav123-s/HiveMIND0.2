"""Reconstruct all exposures independently of the teacher plan and optimizer."""

import json
import math
import random
from pathlib import Path

from .. import k14_contract as c
from ..k13 import data
from ..k13.data import require, sha
from ..k14 import audit as base
from . import distill, stats, timing
from .replay import DIAGNOSTIC_ARMS, DIAGNOSTIC_SEED, TASKS, TRACED


def order(seed, mode):
    if mode == "DIAGNOSTIC":
        require(seed == DIAGNOSTIC_SEED, "diagnostic seed")
        return ["A", *DIAGNOSTIC_ARMS]
    require(mode == "SCREEN" or (mode == "PILOT" and seed == stats.SEEDS[0]), "mode")
    arms = [a for a in stats.ARMS if a not in ("L", "H")]
    shift = stats.SEEDS.index(seed) % len(arms)
    return ["A", *arms[shift:], *arms[:shift], "L", "H"]


def verify_workers(workers, seed, mode):
    require(list(workers) == order(seed, mode), "worker order")
    pids = set()
    platforms = set()
    for role, row in workers.items():
        meta = base.read(Path(row["log"]))
        pid = row["root_pid"]
        require(
            meta["seed"] == seed
            and meta["role"] == role
            and meta["mode"] == mode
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


def oracle(seed, shared, streams):
    """Replay Algorithm R independently, labelling slots by their source."""
    insert, draw, mix = (random.Random(seed + off) for off in (30000, 40000, 60000))
    insert.setstate(shared["insert"])
    banks, draws = {"A": shared["bank"]}, {}
    owners = ["A"] * c.k.CAPACITY
    for j in range(1, len(streams)):
        task = TASKS[j]
        draws[task] = []
        for _ in range(c.STEPS[j] * c.k.REPLAY_DRAW):
            slot = draw.randrange(c.k.CAPACITY)
            draws[task].append((owners[slot], slot))
        if j == len(streams) - 1:
            break
        stage = data.Reservoir(seed)
        stage.insert_rng = insert
        rng = random.Random(seed + c.OFFSETS[j])
        for _ in range(c.STEPS[j]):
            stage.add(c.windows(streams[j], data.draw_starts(rng)))
        banks[task] = stage.raw
        owners = [task if mix.randrange(j+1) == 0 else old for old in owners]
    return banks, draws


def check_captures(folder, rows, banks, draws):
    captures = [row for row in rows if row["kind"] == "capture"]
    require([r["task"] for r in captures] == list(banks), "missing or unused capture")
    require({p.stem for p in folder.glob("*.trace")} == set(banks), "trace files")
    table = bytearray(c.k.CAPACITY * distill.ROW_BYTES)
    teachers, receipts = {}, {}
    for i, row in enumerate(captures):
        task = row["task"]
        slots = sorted({j for phase in draws.values() for t, j in phase if t == task})
        raw = b"".join(banks[task][9*j:9*j+9] for j in slots)
        trace = (folder / f"{task}.trace").read_bytes()
        distill.validate(trace, len(slots))
        idx = rows.index(row)
        endpoint = rows[0] if i == 0 else rows[idx+1]
        require(
            ((i == 0 and idx == 1 and endpoint["kind"] == "fork") or
             (i > 0 and endpoint["kind"] == "close" and endpoint["task"] == task))
            and row["tick"] == endpoint["tick"] == base.ENDS[i]
            and row["engine"] == endpoint["state"]["engine"],
            f"{task} capture endpoint",
        )
        require(row["source"] == sha(raw) and row["trace"] == sha(trace)
                and row["rows"] == len(slots), f"{task} teacher receipt")
        require(all(type(row[k]) is int and row[k] > 0 for k in ("wall_ns", "cpu_ns")),
                f"{task} capture duration {row['wall_ns']} / {row['cpu_ns']}")
        width = distill.ROW_BYTES
        for offset, slot in enumerate(slots):
            target = trace[offset*width:(offset+1)*width]
            teachers[task, slot] = target
            table[slot*width:(slot+1)*width] = target
        require(sha(table) == row["table"], "table merge")
        receipts[task] = {k: row[k] for k in ("wall_ns", "rows", "trace", "table")}
    return teachers, receipts


def check_targets(rows, role, draws, teachers):
    """Check every digest against the actual sampled vectors, including repeats."""
    for task, positions in draws.items():
        if role in ("L", "H") and task != "D":
            continue
        updates = [r for r in rows if r["kind"] == "update" and r["task"] == task]
        require(4 * len(updates) == len(positions), "dose")
        expected = [teachers[key] for key in positions] if role in TRACED else []
        if role in ("L", "H"):
            ids = sorted((i for i, p in enumerate(positions) if p[0] == "A"),
                         key=positions.__getitem__)
            require(ids, "no A exposures")
            if role == "H":
                original = expected.copy()
                for j, i in enumerate(ids):
                    donor = ids[(j + len(ids)//2) % len(ids)]
                    require(positions[i] != positions[donor], "self sham")
                    expected[i] = original[donor]
                require(original != expected, "inert sham")
        for i, row in enumerate(updates):
            span = slice(i*4, i*4+4)
            mask = [t == "A" for t, _ in positions[span]] if role == "L" else None
            trace = sha(b"".join(expected[span])) if expected else None
            require(row["role"] == role and row["trace"] == trace and row["mask"] == mask,
                    "replay intervention")


def diagnostic(panels):
    """Strict directional pre-gate on BA top-1. No selection on secondary scores."""
    require(set(panels) == set(DIAGNOSTIC_ARMS), "diagnostic arms")
    results = {}
    for arm, probes in panels.items():
        require(set(probes) == {*stats.SHARED, "BA", "BB"}, "diagnostic panels")
        for key in stats.SHARED:
            require(probes[key] == panels["T"][key], "shared prefix")
        for panel in probes.values():
            base.bits(panel)
        results[arm] = {cell: {"correct": base.bits(probes[cell]).bit_count(),
                              "n": probes[cell]["n"], "top1": probes[cell]["top1"],
                              "bpb": probes[cell]["bpb"]} for cell in ("BA", "BB")}
    delta = results["T"]["BA"]["correct"] - results["W2"]["BA"]["correct"]
    return {"seed": DIAGNOSTIC_SEED, "scores": results, "delta_correct": delta,
            "delta_top1": delta / base.LABELS, "verdict": "PASS" if delta > 0 else "DROP"}


def charges(result, receipts):
    # A capture happens after restoring A but belongs to A preparation alone.
    extra = sum(v["wall_ns"] for v in receipts.values())
    return {"train_ns": result["bcd_ns"] + extra - receipts.get("A", {}).get("wall_ns", 0),
            "total_ns": result["total_ns"] + extra}


def check_seed(directory, seed, workers, archive, mode):
    verify_workers(workers, seed, mode)
    books = 2 if mode == "DIAGNOSTIC" else 4
    streams = [c.source(archive, i) for i in range(books)]
    real = {TASKS[i]: sha(c.panel(s)) for i, s in enumerate(streams)}
    rng = random.Random(seed + 90000)
    synthetic = {t: sha(rng.randbytes(c.PANEL * 9)) for t in TASKS}
    shared = base.check_phase(directory / "A", seed, "A", streams, None, False)
    common, _ = _panels(shared["probes"].values(), real)
    banks, draws = oracle(seed, shared, streams)
    panels, costs, endpoints, receipts = {}, {}, {}, {}
    prefix = []
    teachers = {}
    for role in order(seed, mode)[1:]:
        folder = directory / role
        arm = role if role in ("N", "R") else "F"
        rows = [json.loads(line) for line in (folder / f"{arm}.jsonl").read_text().splitlines()]
        if role == "T":
            teachers, receipts = check_captures(folder, rows, banks, draws)
        else:
            require(all(r["kind"] != "capture" for r in rows)
                    and not list(folder.glob("*.trace")), "unexpected capture")
        if role not in ("N", "R", "F"):
            check_targets(rows, role, draws, teachers)
        events = [r for r in rows if r["kind"] != "capture"]
        if role == "T" and books == 4:
            final = next(i for i, row in enumerate(events)
                         if row["kind"] == "close" and row["task"] == "C")
            prefix = [r for r in events[:final+1] if r["kind"] != "probe"]
        if role in ("L", "H"):
            require(events[0]["kind"] == "fork" and events[0]["tick"] == base.ENDS[2]
                    and events[0]["state"] == prefix[-1]["state"]
                    and events[0]["table"] == receipts["C"]["table"], "C fork mismatch")
            events = prefix + events[1:]
        keys = {"BA", "BB"} if books == 2 else stats.required_panels(role) - set(stats.SHARED)
        result = base.check_phase(folder, seed, arm, streams, shared, False, events=events,
                                  probe_keys=keys, books=books)
        hashes = synthetic if mode == "PILOT" and role not in ("N", "R", "F") else real
        served, read = _panels(rows, hashes)
        panels[role] = {**common, **served}
        endpoints[role] = {r["task"]: r["state"]["engine"] for r in rows if r["kind"] == "close"}
        require(sum(r.get("wall_ns", 0) for r in rows) <= workers[role]["wall_seconds"] * 1e9,
                "charge exceeds worker lifetime")
        costs[role] = {**charges(result, receipts if role in TRACED else {}),
                       "peak_bytes": workers[role]["peak_bytes"], "read_ns": read}
    if books == 2:
        return {**diagnostic(panels), "captures": receipts}
    require(endpoints["R"]["B"] == endpoints["F"]["B"], "R/F prefix mismatch")
    return {**stats.summarize(seed, panels, costs), "captures": receipts}
