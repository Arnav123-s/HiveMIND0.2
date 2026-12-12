"""Exercise real tape, fork, transport and audit paths without any model learning."""

import json
import os
import random
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from training.experiments import k14_contract as c
from training.experiments.k13 import data
from training.experiments.k19b import audit, distill, stats, worker


class Clock:
    """Only the state that the worker transports. No parameters or optimizer."""

    def __init__(self, seed):
        self.seed = seed
        self.a_rng, self.b_rng = data.tape(seed, "A"), data.tape(seed, "B")
        self.bi = SimpleNamespace(step_n=0, eta0=12., eta_min=1.5)
        self.digest_value = data.sha(str(seed).encode())

    def allocation_receipt(self):
        return {"switch_count": c.k.SWITCHES}

    def snapshot(self):
        return self.bi.step_n, self.digest_value, self.a_rng.getstate(), self.b_rng.getstate()

    def restore(self, snapshot):
        self.bi.step_n, self.digest_value, a, b = snapshot
        self.a_rng.setstate(a)
        self.b_rng.setstate(b)

    def digest(self):
        return self.digest_value


def tick(model, batch, role=None, trace=None, mask=None):
    model.bi.step_n += 1
    n = model.bi.step_n
    if n > 400:
        model.bi.eta0 = model.bi.eta_min = c.POST_A_ETA
    model.digest_value = data.sha(model.digest().encode() + batch + (trace or b"") + bytes(mask or []))
    return dict(step=n, loss=1., flips_total=0, proposed=0, vetoed=0, committed=0,
                eta=c.eta_at(n), lrs=c.ADAM_LRS)


def evaluate(model, panel):
    n, step = len(panel) // 9 * 8, model.bi.step_n
    count = 0 if not step else 256 if step <= 400 else 192
    return dict(n=n, top1=count / n, bpb=8 - step / 1000, prediction_sha256=data.sha(panel),
                correct_bits=((1 << count) - 1).to_bytes(n // 8, "little").hex())


def capture(model, raw):
    return b"".join(bytes([x, x ^ 1, x ^ 2, x ^ 3, 95, 80, 50, 30])
                    for i, x in enumerate(raw) if i % 9 != 8)


@contextmanager
def fixture(seed, mode):
    streams = [random.Random(i).randbytes(c.k.STREAM_END)
               for i in range(2 if mode == "DIAGNOSTIC" else 4)]
    worker_elapsed = worker.elapsed
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.dict(os.environ, K13_ARCHIVE="fixture"),
        patch.object(c, "source", lambda archive, i: streams[i]),
        # Simulated capture can finish before the next process CPU clock tick.
        # Supply a deterministic CPU sample for this no-learning fixture only.
        patch.object(worker, "elapsed", lambda start: dict(worker_elapsed(start), cpu_ns=1)),
        patch.object(c, "new_engine", Clock),
        patch.object(c, "update", tick), patch.object(c, "evaluate", evaluate),
        patch.object(distill, "update", tick), patch.object(distill, "capture", capture),
    ):
        folder, workers = Path(tmp), {}
        for pid, role in enumerate(audit.order(seed, mode), 1):
            worker.run(folder, seed, role, mode)
            log = folder / f"{role}.log"
            log.write_text(json.dumps(dict(pid=pid, role=role, seed=seed, mode=mode, device="cpu",
                                           threads=1, torch="test", numpy="test", affinity=[0])))
            workers[role] = dict(
                log=str(log), root_pid=pid, observed_pids=[pid], reaped_exit_codes={str(pid): 0},
                returncode=0, samples=1, stop_reason=None, measurement_verified=True,
                swap_peak_bytes=0, peak_bytes=2, sampled_peak_bytes=2, kernel_high_water_bytes=1,
                wall_seconds=10., cpu_seconds=10., job_ceiling_bytes=10**9,
            )
        yield folder, seed, workers, "fixture", mode


def events(folder, role):
    return [json.loads(line) for line in next((folder / role).glob("*.jsonl")).read_text().splitlines()]


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args = cls.enterClassContext(fixture(101, "PILOT"))
        cls.folder = cls.args[0]
        cls.result = audit.check_seed(*cls.args)

    @contextmanager
    def altered(self, role):
        path = self.folder / role / "F.jsonl"
        original = path.read_bytes()
        rows = events(self.folder, role)
        yield rows
        try:
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaises(ValueError):
                audit.check_seed(*self.args)
        finally:
            path.write_bytes(original)

    def test_complete_pilot_and_capture_charges(self):
        self.assertTrue(stats.pilot_signal(self.result))
        self.assertEqual(set(self.result["costs"]), set(stats.ARMS))
        self.assertEqual(self.result["f_lost"], 64)
        self.assertEqual(sorted(p.name for p in self.folder.glob("*/*.trace")),
                         ["A.trace", "B.trace", "C.trace"])
        rows = events(self.folder, "T")
        self.assertEqual([r["tick"] for r in rows if r["kind"] == "capture"], [400, 512, 624])
        charged = ("stage", "update", "close", "capture")
        bcd = sum(r["wall_ns"] for r in rows if r["kind"] in charged and r["task"] != "A")
        total = sum(r["wall_ns"] for r in rows + events(self.folder, "A") if r["kind"] in charged)
        self.assertEqual(self.result["costs"]["T"]["train_ns"], bcd)
        self.assertEqual(self.result["costs"]["T"]["total_ns"], total)

    def test_teacher_bound_to_staged_source(self):
        with self.altered("T") as rows:
            next(r for r in rows if r["kind"] == "capture")["source"] = "00" * 32

    def test_leave_one_out_mask_replay(self):
        with self.altered("L") as rows:
            row = next(r for r in rows if r["kind"] == "update" and any(r["mask"]))
            row["mask"] = [False] * 4

    def test_sham_cannot_use_unrotated_trace(self):
        truth = {r["tick"]: r["trace"] for r in events(self.folder, "T") if r["kind"] == "update"}
        with self.altered("H") as rows:
            row = next(r for r in rows if r["kind"] == "update" and r["trace"] != truth[r["tick"]])
            row["trace"] = truth[row["tick"]]

    def test_branch_at_c_must_share_teacher_table(self):
        with self.altered("H") as rows:
            self.assertEqual(rows[0]["tick"], 624)
            rows[0]["table"] = "00" * 32

    def test_diagnostic_stops_at_b_with_only_a_teacher(self):
        with fixture(1901, "DIAGNOSTIC") as args:
            folder = args[0]
            self.assertEqual(set(args[2]), {"A", "W", "W2", "T"})
            self.assertEqual(list(folder.glob("*/*.trace")), [folder / "T/A.trace"])
            self.assertEqual(events(folder, "T")[-1]["tick"], 512)
            audit.check_seed(*args)
