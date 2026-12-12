"""Fixed-space rehearsal and end-to-end launch invariants."""

import json
import random
import tempfile
import unittest
from argparse import Namespace
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from training.experiments import k14_contract as stream
from training.experiments.k19 import audit, replay, runner, stats


def history(control=None):
    h = replay.TraceReplay(101, control)
    h.completed = 1
    h.reservoirs = [bytearray(random.Random(3).randbytes(stream.BYTES))]
    h.table = bytearray(random.Random(4).randbytes(replay.TRACE_BYTES))
    return h


def chunks(raw):
    return [raw[j : j + 8] for j in range(0, len(raw), 8)]


class Replay(unittest.TestCase):
    def test_paired_merges_and_fixed_space_long_after_d(self):
        h, f = history(), stream.Replay(101, "F")
        f.completed, f.reservoirs = 1, [h.reservoirs[0].copy()]
        self.assertIsNone(h.origins)
        rng = random.Random(6)
        for t in range(2, 18):
            h.prepare(1)
            fresh = rng.randbytes(576)
            self.assertEqual(h.sample(fresh)[0], f.batch(fresh))
            a, b = h.stage(), f.stage()
            raw = rng.randbytes(stream.BYTES)
            a.add(raw)
            b.add(raw)
            old = h.table.copy()
            h.close_with_trace(a, 4096, bytes([t]) * 32768)
            f.close(b, 4096)
            self.assertEqual(h.reservoirs, f.reservoirs)
            self.assertEqual(len(h.table) + len(h.reservoirs[0]), 69632)
            for j, label in enumerate(chunks(h.table)):
                stored = h.reservoirs[0][9 * j : 9 * j + 9]
                expected = (
                    bytes([t]) * 8
                    if stored == raw[9 * j : 9 * j + 9]
                    else old[8 * j : 8 * j + 8]
                )
                self.assertEqual(label, expected)

    def test_mixed_omission_replaces_only_target_predictions(self):
        for target in "ABC":
            h = history("L" + target)
            h.origins[:] = bytes(i % 3 for i in range(4096))
            h.prepare(40)
            for i in range(40):
                batch, trace = h.sample(bytes(576))
                hard = chunks(replay.hard(batch[576:]))
                for k, j in enumerate(h.slots[4 * i : 4 * i + 4]):
                    expected = (
                        hard[k] if h.origins[j] == h.target else replay.decisions(h.table, j)
                    )
                    self.assertEqual(chunks(trace)[k], expected)

    def test_sham_preserves_target_distribution_and_all_other_exposures(self):
        h = history("HB")
        h.origins[:] = bytes(i % 3 for i in range(4096))
        h.prepare(112)
        actual = chunks(b"".join(h.sample(bytes(576))[1] for _ in range(112)))
        truth = [bytes(replay.decisions(h.table, j)) for j in h.slots]
        ids = [i for i, slot in enumerate(h.slots) if h.origins[slot] == 1]
        self.assertGreater(len(ids), 100)
        self.assertEqual(Counter(actual[i] for i in ids), Counter(truth[i] for i in ids))
        for i, label in enumerate(actual):
            self.assertEqual(label != truth[i], i in ids)
        draws = [("ABC"[h.origins[j]], j) for j in h.slots]
        self.assertEqual(actual, audit._intervene("HB", draws, truth, []))

    def test_unmatchable_sham_stops(self):
        self.assertEqual(replay.shuffled([3], []), {})
        with self.assertRaisesRegex(ValueError, "unmatched"):
            replay.shuffled([4, 4, 1], [0, 1, 2])
        with self.assertRaisesRegex(ValueError, "inert"):
            audit._intervene("HA", [("A", 0), ("A", 1)], [b"a", b"a"], [])

    def test_draws_unchanged_by_control_planning(self):
        ref = history()
        for arm in ("LA", "LB", "LC", "HA", "HB", "HC"):
            h = history(arm)
            h.prepare(112)
            self.assertEqual(h.draw.getstate(), ref.draw.getstate())
            self.assertEqual(h.mix.getstate(), ref.mix.getstate())
            self.assertEqual(h.insert.getstate(), ref.insert.getstate())

    def test_trace_receipt_binds_source_teacher_and_payload(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "A.trace"
            p.write_bytes(bytes(32768))
            meta = {
                "source": "a",
                "engine": "b",
                "trace": audit.sha(p.read_bytes()),
                "cpu_ns": 1,
                "wall_ns": 1,
            }

            def read():
                return audit._teacher(p.parent, "A", meta, "a", "b")

            self.assertEqual(len(read()), 4096)
            for k in meta:
                with patch.dict(meta, {k: 0}), self.assertRaises(ValueError):
                    read()
            p.write_bytes(bytes([1]) * 32768)
            with self.assertRaises(ValueError):
                read()


class Supervision(unittest.TestCase):
    def test_child_identity_and_rotation(self):
        with tempfile.TemporaryDirectory() as d:
            workers = {}
            for pid, role in enumerate(audit.order(202), 1):
                path = Path(d) / role
                path.write_text(
                    json.dumps(
                        {
                            "pid": pid,
                            "role": role,
                            "seed": 202,
                            "mode": "SCREEN",
                            "device": "cpu",
                            "threads": 1,
                            "torch": "a",
                            "numpy": "b",
                            "affinity": [0],
                        }
                    )
                )
                workers[role] = {
                    "log": str(path),
                    "root_pid": pid,
                    "observed_pids": [pid],
                    "reaped_exit_codes": {str(pid): 0},
                    "returncode": 0,
                    "samples": 1,
                    "stop_reason": None,
                    "measurement_verified": True,
                    "swap_peak_bytes": 0,
                    "peak_bytes": 2,
                    "sampled_peak_bytes": 2,
                    "kernel_high_water_bytes": 1,
                    "wall_seconds": 1.0,
                    "cpu_seconds": 1.0,
                    "job_ceiling_bytes": 10**9,
                }
            audit.verify_workers(workers, 202, False)
            for field, change in (
                ("root_pid", 1),
                ("returncode", 1),
                ("samples", 0),
                ("swap_peak_bytes", 10),
                ("observed_pids", [2, 4]),
            ):
                with patch.dict(workers["T"], {field: change}), self.assertRaises(ValueError):
                    audit.verify_workers(workers, 202, False)
            self.assertEqual(len({tuple(audit.order(s)) for s in stream.SEEDS}), 8)

    def test_invalid_read_charge_or_panel_hash(self):
        row = {"kind": "probe", "key": "DA", "panel": "a", "read_ns": 31, "wall_ns": 30}
        with self.assertRaises(ValueError):
            audit._panels([row], {"A": "a"})
        row["read_ns"] = 29
        with self.assertRaises(ValueError):
            audit._panels([row], {"A": "b"})

    def test_required_panels_cover_frozen_effects(self):
        for arm in stats.ARMS:
            cells = stats.required_panels(arm)
            self.assertTrue(set(stats.SHARED) <= cells)
            if len(arm) > 1:
                self.assertEqual(cells - set(stats.SHARED), {"D" + arm[1]})
            else:
                self.assertTrue(set(stats.FINAL) <= cells)
        self.assertEqual(sum(len(stats.required_panels(a)) - 4 for a in stats.ARMS) + 4, 57)

    def test_screen_refuses_bad_pilot_or_incomplete_checks(self):
        class Job:
            receipt = True

            def child(self, label, command, log):
                count = sum(runner.preflight.EXPECTED.values()) - int(not self.receipt)
                log.write_text(f"PASS ALL {count}")
                return {
                    "label": label,
                    "log": str(log),
                    "returncode": 0,
                    "stop_reason": None,
                    "measurement_verified": True,
                    "swap_peak_bytes": 0,
                }

        job = Job()
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(runner, "manifest", return_value={}),
            patch.object(runner, "pilot_run", return_value=False),
            patch.object(runner, "seed_run") as seed_run,
        ):
            args, report = Namespace(out=Path(d), mode="SCREEN"), {"workers": []}
            self.assertEqual(runner.run(job, args, report), "ABORT_PROJECTION_OR_SIGNAL")
            job.receipt = False
            with self.assertRaisesRegex(ValueError, "receipt"):
                runner.run(job, args, report)
            seed_run.assert_not_called()
