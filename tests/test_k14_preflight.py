"""Run with K13_ARCHIVE pointing to the pinned Gutenberg ZIP. No scored run."""

import copy
import os
from pathlib import Path
import random
import tempfile
import unittest

from training.experiments import k14_contract as c
from training.experiments.k13 import data, engine as e

np = e.np


class Stream(unittest.TestCase):
    def test_sources_and_panels(self):
        path = Path(os.environ["K13_ARCHIVE"])
        hashes = (
            "26252ee2a88e64af5de920d1b2ee8d4da21cebfcf2760ff7132a82f102e0cf03",
            "1a39274b3ae37f23a9abc20d2bcbaa0f44f4bf82013dcf79c19e38f8c1c04ff7",
            "e275f0f94bbe6fc239b03a4f60dcecdb8ddf0e8f9f2a72e46460d9671baa5f32",
            "80889ba3a933bc888200ef78c56f73f4c34a25683b7cee54581c32ad1f8bebf5",
        )
        for t, digest in enumerate(hashes):
            raw = c.source(path, t)
            self.assertEqual(data.sha(c.panel(raw)), digest)
            self.assertEqual(c.windows(raw, [407996]), raw[407996:408005])
            for start, held in ((-1, False), (407997, False), (408004, True), (466284, True)):
                with self.assertRaises(ValueError):
                    c.windows(raw, [start], held=held)
        with tempfile.TemporaryDirectory() as root:
            bad = Path(root) / "bad.zip"
            bad.write_bytes(path.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "archive"):
                c.source(bad, 2)

    def test_tapes(self):
        for seed in c.SEEDS:
            starts = []
            for j, off in enumerate(c.OFFSETS):
                tape = random.Random(seed + off)
                ids = [i for _ in range(c.STEPS[j]) for i in data.draw_starts(tape)]
                self.assertTrue(all(0 <= i < 407997 for i in ids))
                if j < 2:
                    self.assertEqual(ids, data.train_starts(seed, "AB"[j], c.STEPS[j]))
                starts.append(data.hash_starts(ids))
            self.assertEqual(len(set(starts)), 4)

    def test_replay(self):
        arms = {a: c.Replay(101, a) for a in c.ARMS}
        mix = random.Random(60101)
        expected = [1] * 4096
        draws = random.Random(40101)
        oracle = data.Reservoir(101)
        # Synthetic windows carry unique task/occurrence IDs in their nine bytes.
        for t, n in enumerate(c.STEPS, 1):
            staging = {a: r.stage() for a, r in arms.items()}
            for step in range(n):
                ordinary = b"".join(
                    bytes([t]) + (step * 64 + i).to_bytes(8, "little") for i in range(64)
                )
                if t == 1:
                    oracle.add(ordinary)
                batches = {a: r.batch(ordinary) for a, r in arms.items()}
                self.assertEqual(
                    [len(batches[a]) // 9 for a in c.ARMS],
                    [64, 64 + 4 * (t - 1), 64] + [68 if t > 1 else 64] * 3,
                )
                self.assertEqual(batches["F"], batches["H"])
                self.assertEqual(batches["F"], batches["X"])
                if t > 1:
                    history = arms["F"].reservoirs[0]
                    slots = [draws.randrange(4096) for _ in range(4)]
                    self.assertEqual(
                        batches["F"][576:], b"".join(history[j * 9 : j * 9 + 9] for j in slots)
                    )
                if t <= 2:
                    self.assertEqual(batches["F"], batches["R"])
                for a, x in batches.items():
                    self.assertEqual(x[:576], ordinary)
                    self.assertTrue(all(0 < i < t for i in x[576::9]))
                    if staging[a] is not None:
                        staging[a].add(ordinary)
            if t > 1:
                expected = [t if mix.randrange(t) == 0 else old for old in expected]
            for a, r in arms.items():
                r.close(staging[a], n * 64)
                if a in "FXH":
                    self.assertEqual(len(r.reservoirs), 1)
                    self.assertEqual(len(r.reservoirs[0]), 36864)
                    self.assertEqual(r.reservoirs[0][::9], bytes(expected))
                    if t == 1:
                        self.assertEqual(r.reservoirs[0], oracle.raw)
                if a == "R":
                    self.assertEqual(len(r.reservoirs), t)

    def test_capacity(self):
        r = c.Replay(303, "X")
        bits = np.tile([0, 1], 64)
        support = np.arange(128) - 64
        old = {a: np.zeros(128, bool) for a in "LXH"}
        rng = random.Random(303)
        for t in range(1, 65):
            buf = r.stage()
            buf.add(bytes([t]) * c.BYTES)
            r.close(buf, 4096)
            self.assertEqual(len(r.reservoirs), 1)
            self.assertEqual(len(r.batch(bytes(576))), 68 * 9)
            for a in old:
                new = c.mask(bits, support, old[a], a, rng)
                self.assertEqual(int(new.sum()), min(t * 16, 128) if a == "L" else 16)
                if a != "L":
                    self.assertLessEqual(int((new & old[a]).sum()), 8)
                old[a] = new


class Switches(unittest.TestCase):
    def test_signed_ties(self):
        b = np.tile([0, 1], 32).astype("uint8")
        votes = np.zeros(64, dtype="int16")
        votes[:4] = [-127, 127, 127, -127]
        for seed in c.SEEDS:
            truth = e.lock_mask(b, votes, seed=seed + 55000)
            for arm in ("L", "X"):
                m = c.mask(b, votes, np.zeros_like(b), arm, data.tape(seed, "lock"))
                np.testing.assert_array_equal(m, truth)
                self.assertEqual(m[:4].tolist(), [True, True, False, False])
                np.testing.assert_array_equal(e.unpack(e.packed(m), m.shape), m)
        tiny = np.ones(7, dtype=int)
        self.assertFalse(c.mask(tiny, tiny, tiny, "X", random.Random(0)).any())

    def test_replacement_and_deferral(self):
        b = np.ones(32, dtype=int)
        old = np.arange(32) < 4
        support = np.arange(32)
        for arm in ("H", "X"):
            m = c.mask(b, support, old, arm, random.Random(33))
            self.assertEqual((m.sum(), (m & old).sum()), (4, 2))
        self.assertEqual(np.flatnonzero(m).tolist(), [2, 3, 30, 31])
        result = e.forced_crossing()
        self.assertEqual(result["after_bits"], [0, 1])
        self.assertEqual(result["after_evidence"], [80, 32])
        self.assertEqual(result["actual_flips"], 1)

    def test_fork_and_widths(self):
        model = c.new_engine(101)
        x = bytes(range(9)) * 64
        c.update(model, x)
        snap, digest = model.snapshot(), model.digest()
        model.evaluate(x)
        self.assertEqual(digest, model.digest())
        pairs = []
        for _ in range(2):
            model.restore(snap)
            self.assertEqual(digest, model.digest())
            rng = data.tape(101, "lock")
            packed = []
            for b, ev in zip(model.switch_arrays(), model.bi.evid):
                packed.append(e.packed(c.mask(b, ev.numpy(), np.zeros_like(b), "X", rng)))
            policy = e.PackedPolicy(packed)
            self.assertEqual(policy.bytes, 73728)
            self.assertEqual(policy.masks, e.build_policy(model, "L", 101)[0].masks)
            for size in (64, 68, 72, 76):
                c.update(model, bytes(range(9)) * size, policy if size == 68 else None)
            self.assertEqual((model.bi.total, model.bi.t, model.bi.step_n), (736, 5, 5))
            pairs.append(model.digest())
        self.assertEqual(*pairs)
        with self.assertRaises(ValueError):
            c.update(model, bytes(65 * 9))


class Decision(unittest.TestCase):
    def rows(self, arm="X"):
        values = c.LINES.copy()
        if arm == "F":
            del values["placement"]
        return [
            [s, values.copy(), 128, 32, [0.05] * 3, 120, 100, 350_000_000, 300_000_000] for s in c.SEEDS
        ]

    def test_effects(self):
        p = {j + i: 0.5 for n, j in enumerate("ABCD") for i in "ABCD"[: n + 1]}
        row = {a: (p.copy(), dict.fromkeys("ABCD", 3.0), 0.4) for a in c.ARMS}
        row["X"][0].update(DA=0.56, DC=0.53, CB=0.48, BB=0.47)
        row["X"][1]["C"] = 3.03
        row["H"][0]["DA"] = 0.53
        d = c.effects(row, "X")
        for key, expected in dict(
            old=0.03,
            vs_controls=0.03,
            worst=-0.02,
            anchor=0.0,
            current=-0.03,
            plasticity=-0.03,
            placement=0.02,
        ).items():
            self.assertAlmostEqual(d[key], expected)
        self.assertNotIn("placement", c.effects(row, "F"))
        row["R"][1]["D"] = float("nan")
        with self.assertRaises(ValueError):
            c.effects(row, "F")

    def test_lines(self):
        for arm in ("F", "X"):
            rows = self.rows(arm)
            self.assertEqual(c.decide(arm, rows, valid=True), "PASS")
            for name in rows[0][1]:
                bad = copy.deepcopy(rows)
                for row in bad:
                    row[1][name] -= 0.001
                self.assertEqual(c.decide(arm, bad, valid=True), "KILL")
                bad[0][1][name] += 0.008
                self.assertEqual(c.decide(arm, bad, valid=True), "INCONCLUSIVE")
        self.assertAlmostEqual(c.limits(list(range(8)))[1], 3.5 + 2.3646242516 * (6 / 8) ** 0.5)

    def test_fail_closed(self):
        for key, value in ((0, 202), (2, 127), (3, 31), (4, [0.049] * 3), (6, 0)):
            rows = self.rows()
            rows[0][key] = value
            self.assertEqual(c.decide("X", rows, valid=True), "INCONCLUSIVE")
        self.assertEqual(c.decide("X", self.rows()[:-1], valid=True), "INCONCLUSIVE")
        for bad in (None, float("nan")):
            rows = self.rows()
            rows[1][1]["current"] = bad
            self.assertEqual(c.decide("X", rows, valid=True), "INCONCLUSIVE")
        self.assertEqual(c.decide("X", self.rows(), valid=False), "INCONCLUSIVE")
        self.assertEqual(c.decide("X", [], valid=False, over_budget=True), "KILL")
        for key, value in ((5, 121), (7, 350_000_001), (7, 10**9)):
            rows = self.rows()
            rows[0][key] = value
            self.assertEqual(c.decide("X", rows, valid=True), "KILL")

    def test_budget(self):
        self.assertAlmostEqual(c.projected(80, 0.11, 0.65, 2.5, 0.125), 3102.448)
        with c.supervised_job() as job:
            self.assertEqual(job.memory_receipt()["job_ceiling_bytes"], 9_000_000_000)
            self.assertEqual(job.budget.hard_seconds, 3600)
            self.assertEqual(job.budget.reserve_seconds, 60)
        self.assertEqual(c.k.JOB_BYTES, 10_000_000_000)
        self.assertTrue(c.may_launch(3240, 3240, 8999999999, passed=True, swap=0))
        for cpu, wall, peak, ok, swap in (
            (3240.1, 1, 1, True, 0),
            (1, 3241, 1, True, 0),
            (1, 1, 9 * 10**9, True, 0),
            (1, 1, 1, False, 0),
            (1, 1, 1, True, 1),
            (float("nan"), 1, 1, True, 0),
        ):
            self.assertFalse(c.may_launch(cpu, wall, peak, passed=ok, swap=swap))
        with self.assertRaises(ValueError):
            c.projected(20, 0, 0.5, 1, 0.1)
