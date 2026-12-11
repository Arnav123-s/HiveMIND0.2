"""Run with K13_ARCHIVE pointing to the pinned Gutenberg ZIP. No scored run."""

import math
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from training.experiments import k14_contract as c
from training.experiments.k13 import data
from training.experiments.k13 import engine as e

np = e.np


class Stream(unittest.TestCase):
    def test_sources_and_panels(self):
        path = Path(os.environ["K13_ARCHIVE"])
        hashes = (
            "26252ee2a88e64af5de920d1b2ee8d4da21cebfcf2760ff7132a82f102e0cf03",
            "45b0b65fefaa934eecfb7697e665186ea56e1a5341a11e04b502698fb0766bb9",
            "e275f0f94bbe6fc239b03a4f60dcecdb8ddf0e8f9f2a72e46460d9671baa5f32",
            "80889ba3a933bc888200ef78c56f73f4c34a25683b7cee54581c32ad1f8bebf5",
        )
        for t, digest in enumerate(hashes):
            raw = c.source(path, t)
            self.assertEqual(data.sha(c.panel(raw)), digest)
            self.assertEqual(c.windows(raw, [407996]), raw[407996:408005])
            for start, held in (
                (-1, False),
                (407997, False),
                (408004, True),
                (466284, True),
            ):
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

    def test_distinct_authors(self):
        self.assertEqual(
            c.TASKS,
            ("austen-emma", "melville-moby_dick", "bible-kjv", "edgeworth-parents"),
        )
        archive = Path(os.environ["K13_ARCHIVE"])
        for i, title in enumerate(
            (
                b"Jane Austen",
                b"Herman Melville",
                b"King James Bible",
                b"Maria Edgeworth",
            )
        ):
            self.assertIn(title, c.source(archive, i).splitlines()[0])
        with (
            patch.object(
                c, "TASKS", ("austen-emma", "austen-persuasion", *c.TASKS[2:])
            ),
            self.assertRaisesRegex(ValueError, "distinct authors"),
        ):
            c.source(archive, 1)

    def test_dose_parity_and_provenance(self):
        self.assertEqual(c.ARMS, "NRLF")
        arms = {a: c.Replay(101, a) for a in c.ARMS}
        mix, insert = random.Random(60101), random.Random(30101)
        draws = {a: random.Random(40101) for a in "RF"}
        totals = dict.fromkeys(c.ARMS, 0)
        growing, shared = [], []
        # Unique occurrence IDs distinguish sampling with replacement from recycling replays.
        for t, n in enumerate(c.STEPS, 1):
            staging = {a: r.stage() for a, r in arms.items()}
            oracle = data.Reservoir(101)
            oracle.insert_rng = insert
            for step in range(n):
                ordinary = b"".join(
                    bytes([t]) + (step * 64 + i).to_bytes(8, "little")
                    for i in range(64)
                )
                oracle.add(ordinary)
                batches = {a: r.batch(ordinary) for a, r in arms.items()}
                if t <= 2:
                    self.assertEqual(batches["F"], batches["R"])
                for a, x in batches.items():
                    extra = 4 if t > 1 and a in "RF" else 0
                    self.assertEqual(len(x), (64 + extra) * 9)
                    totals[a] += extra
                    self.assertEqual(x[:576], ordinary)
                    self.assertTrue(all(0 < i < t for i in x[576::9]))
                    if extra:
                        pool = shared if a == "F" else growing
                        expected = b"".join(
                            pool[draws[a].randrange(len(pool))] for _ in range(4)
                        )
                        self.assertEqual(x[576:], expected)
                    if staging[a] is not None:
                        staging[a].add(ordinary)
            current = [oracle.raw[i : i + 9] for i in range(0, c.BYTES, 9)]
            growing.extend(current)
            shared = (
                current
                if t == 1
                else [
                    new if mix.randrange(t) == 0 else old
                    for new, old in zip(current, shared)
                ]
            )
            for a, r in arms.items():
                r.close(staging[a], n * 64)
            self.assertEqual(arms["F"].reservoirs, [b"".join(shared)])
            self.assertEqual(len(arms["R"].reservoirs), t)
            self.assertEqual(b"".join(arms["R"].reservoirs), b"".join(growing))
        self.assertEqual(totals, {"N": 0, "L": 0, "R": 1344, "F": 1344})

    def test_capacity(self):
        r = c.Replay(303, "F")
        for t in range(1, 65):
            buf = r.stage()
            self.assertLessEqual(len(buf.raw) + sum(map(len, r.reservoirs)), 73728)
            with self.assertRaisesRegex(ValueError, "duplicate staging"):
                r.stage()
            buf.add(bytes([t]) * c.BYTES)
            r.close(buf, 4096)
            self.assertEqual(len(r.reservoirs), 1)
            self.assertEqual(len(r.reservoirs[0]), 36864)
            self.assertEqual(len(r.batch(bytes(576))), 68 * 9)
        r.reservoirs.append(bytearray(c.BYTES))
        with self.assertRaisesRegex(ValueError, "capacity"):
            r.batch(bytes(576))


class Switches(unittest.TestCase):
    def test_signed_ties(self):
        b = np.tile([0, 1], 32).astype("uint8")
        votes = np.zeros(64, dtype="int16")
        votes[:4] = [-127, 127, 127, -127]
        for seed in c.SEEDS:
            truth, info = e.lock_mask(b, votes, seed=seed + 55000, receipt=True)
            groups = []
            m = c.mask(
                b, votes, np.zeros_like(b), "L", data.tape(seed, "lock"), groups=groups
            )
            np.testing.assert_array_equal(m, truth)
            self.assertEqual(m[:4].tolist(), [True, True, False, False])
            for actual, expected in zip(groups, info):
                self.assertEqual({key: actual[key] for key in expected}, expected)
            np.testing.assert_array_equal(e.unpack(e.packed(m), m.shape), m)

    def test_static_union_and_deferral(self):
        bits = np.tile([0, 1], 64)
        support = np.arange(128) - 64
        old = np.zeros(128, bool)
        rng = random.Random(303)
        for t in range(1, 12):
            groups = []
            new = c.mask(bits, support, old, "L", rng, groups=groups)
            self.assertEqual(int(new.sum()), min(t * 16, 128))
            self.assertTrue(new[old].all())
            self.assertEqual(
                sum(g["added"] for g in groups), int(new.sum() - old.sum())
            )
            old = new
        result = e.forced_crossing()
        self.assertEqual(result["after_bits"], [0, 1])
        self.assertEqual(result["after_evidence"], [80, 32])
        self.assertEqual(result["actual_flips"], 1)

    def test_fork_and_widths(self):
        model = c.new_engine(101)
        x = bytes(range(9)) * 64
        c.update(model, x)
        snap, digest = model.snapshot(), model.digest()
        c.evaluate(model, x)
        self.assertEqual(digest, model.digest())
        pairs = []
        for _ in range(2):
            model.restore(snap)
            self.assertEqual(digest, model.digest())
            rng = data.tape(101, "lock")
            packed = []
            for b, ev in zip(model.switch_arrays(), model.bi.evid):
                packed.append(
                    e.packed(c.mask(b, ev.numpy(), np.zeros_like(b), "L", rng))
                )
            policy = e.PackedPolicy(packed)
            self.assertEqual(policy.bytes, 73728)
            self.assertEqual(policy.masks, e.build_policy(model, "L", 101)[0].masks)
            for size in (64, 68):
                stats = c.update(
                    model, bytes(range(9)) * size, policy if size == 64 else None
                )
                self.assertEqual(
                    stats["proposed"], stats["committed"] + stats["vetoed"]
                )
            self.assertEqual((model.bi.total, model.bi.t, model.bi.step_n), (736, 3, 3))
            pairs.append(model.digest())
        self.assertEqual(*pairs)
        for size in (65, 72, 76):
            with self.assertRaises(ValueError):
                c.update(model, bytes(size * 9))

    def test_constant_bcd_vote_and_adam_rates(self):
        # Inspect the real scalar reaching _vote_evidence in all 12 matrices.
        model = c.new_engine(101)
        trainer = model.bi
        fixed = 12.0 - 10.5 * (400 / 736)
        self.assertEqual({c.eta_at(i) for i in range(401, 737)}, {fixed})
        for tick in (1, 400, 401, 512, 513, 624, 625, 736):
            trainer.t = trainer.step_n = tick - 1
            expected = 12.0 - 10.5 / 736 if tick == 1 else fixed
            with patch.object(
                trainer, "_vote_evidence", wraps=trainer._vote_evidence
            ) as votes:
                stats = c.update(model, bytes(range(9)) * 64)
            self.assertEqual(
                [call.args[2] for call in votes.call_args_list], [expected] * 12
            )
            self.assertEqual(stats["eta"], expected)
            self.assertEqual(stats["lrs"], [1e-3, 3e-4])
            self.assertEqual(stats["step"], tick)

    def test_eight_causal_predictions_per_window(self):
        model = c.new_engine(101)
        # Equal logits choose byte zero. A final-position-only scorer would get 0%.
        rows = (bytes([255] + [0] * 7 + [1])) * 65
        with patch.object(
            model.model, "forward", side_effect=lambda x: e.torch.zeros((*x.shape, 256))
        ):
            result = c.evaluate(model, rows)
        self.assertTrue(model.model.training)
        self.assertEqual(result["n"], 520)
        self.assertEqual(result["correct_bits"], "7f" * 65)
        self.assertEqual(result["prediction_sha256"], data.sha(bytes(520)))
        self.assertEqual(result["top1"], 7 / 8)
        self.assertAlmostEqual(result["bpb"], 8)
        # The bpb sum also includes position zero, with double log-softmax.
        logits = e.torch.zeros((1, 8, 256))
        logits[0, 0, 0] = 12
        model.model.eval()
        with patch.object(model.model, "forward", return_value=logits):
            scored = c.evaluate(model, rows[:9])
            first = math.log2(1 + 255 * math.exp(-12))
            self.assertAlmostEqual(scored["bpb"], (7 * 8 + first) / 8, places=12)
            logits[0, 0, 0] = float("nan")
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                c.evaluate(model, rows[:9])
        self.assertFalse(model.model.training)

    def test_supervised_budget(self):
        with c.supervised_job() as job:
            self.assertEqual(job.memory_receipt()["job_ceiling_bytes"], 9_000_000_000)
            self.assertEqual(job.budget.hard_seconds, 5460)
            self.assertEqual(job.budget.reserve_seconds, 60)
            with (
                patch.object(job.budget, "wall_seconds", return_value=4199),
                patch.object(job.budget, "cpu_seconds", return_value=4794.62) as cpu,
            ):
                self.assertEqual(job.budget.remaining(), 1)
                cpu.return_value = 5400
                self.assertEqual(job.budget.remaining(), 0)
        self.assertEqual(c.k.JOB_BYTES, 10_000_000_000)
