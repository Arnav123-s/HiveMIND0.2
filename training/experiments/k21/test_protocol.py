"""Adversarial receipt checks. Synthetic bpb values only."""
import copy
import unittest

import decision as d
import protocol as p


def fixture(pilot=True):
    out = []
    for j, (seed, order) in enumerate(p.PILOT if pilot else d.schedule()):
        t = 100*j+1.
        rows = []
        for i, name in enumerate(d.ARMS):
            r = dict(arm=name, seed=seed, steps=192 if pilot else 768, initial=f"{seed:064x}",
                     pilot=pilot, affinity=[0], panels=p.PANELS, peak_bytes=10**8, swap_bytes=0,
                     flips=dict(A=2, B=3), bits=dict(A="a"*64, B=str(i)*64),
                     batches=dict(p.PILOT_BATCHES if pilot else p.BATCHES))
            if not pilot:
                r.update(a_after_a=2., a_after_b=2.1, b_after_b=3.-i*.05)
            rows.append(r)
        blocks = [dict(event=ev, start=t+k*.1, end=t+k*.1+.08, charged=.05)
                  for k, ev in enumerate(p.timeline(order, pilot))]
        out.append(dict(start=t, end=t+12, cpu_s=11, rows=rows, blocks=blocks))
    return out


class ProtocolTests(unittest.TestCase):
    def test_projection_and_reserve(self):
        pair = fixture()
        result = p.projection(pair, 0)
        self.assertEqual(result["wall_s"], 60+24*21)
        self.assertEqual(result["gpu"], 0)
        pair[0]["end"] = 161.
        with self.assertRaises(ValueError):
            p.projection(pair, 0)
        for cpu, wall in ((p.CPU-1, 0), (0, p.WALL-1)):
            with self.assertRaises(ValueError):
                p.reserve(cpu, wall)

    def test_bad_receipt(self):
        for key, value in (("batches", {}), ("panels", ""), ("seed", 2101), ("affinity", [1]),
                           ("initial", "a"*64), ("pilot", False), ("steps", 191),
                           ("a_after_a", 3.), ("swap_bytes", 1), ("peak_bytes", 10**8+p.EXTRA+1)):
            pair = fixture()
            pair[0]["rows"][1][key] = value
            with self.assertRaises(ValueError):
                p.projection(pair, 0)

    def test_bad_order_and_clock(self):
        pairs = fixture()
        for key, val in (("event", ["k21", "train", "A", 0]), ("end", 1.5),
                         ("charged", float("nan")), ("charged", 0.)):
            other = copy.deepcopy(pairs)
            other[0]["blocks"][0][key] = val
            with self.assertRaises(ValueError):
                p.projection(other, 0)
        with self.assertRaises(ValueError):
            p.projection(pairs[::-1], 0)
        pairs[1]["blocks"].pop()
        with self.assertRaises(ValueError):
            p.projection(pairs, 0)

    def test_cost_lines(self):
        self.assertEqual(p.ratio(108, 100, "train"), 1.08)
        p.memory([dict(peak_bytes=1, swap_bytes=0), dict(peak_bytes=1+p.EXTRA, swap_bytes=0)])
        for kind in ("train", "forward"):
            pairs = fixture()
            for pair in pairs:
                for block in pair["blocks"]:
                    if block["event"][:2] == ["k21", kind]:
                        block["charged"] *= 1.09
            with self.assertRaisesRegex(ValueError, kind):
                p.projection(pairs, 0)

    def test_full_reduction_and_malformed_screen(self):
        pairs = fixture(False)
        self.assertEqual(p.screen(pairs, 0)["verdict"], "PASS")
        with self.assertRaises(ValueError):
            p.screen(pairs[:-1], 0)
        pairs[-1]["rows"][1]["b_after_b"] = float("inf")
        with self.assertRaises(ValueError):
            p.screen(pairs, 0)

    def test_receipt_drift_and_reuse(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import run
        with TemporaryDirectory() as folder:
            path = Path(folder) / "plan.json"
            report = dict(status="PASS", mode="PLAN", context={"core": 0}, result=p.plan())
            run.write(path, report)
            self.assertEqual(run.read(path, "PLAN", {"core": 0})[0], p.plan())
            with self.assertRaises(FileExistsError):
                run.write(path, report)
            with self.assertRaises(ValueError):
                run.read(path, "PLAN", {"core": 1})
            path.write_text(path.read_text().replace("2101", "2201"))
            with self.assertRaises(ValueError):
                run.read(path, "PLAN", {"core": 0})

    def test_missing_preflight_rejects_launch(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import run
        with TemporaryDirectory() as folder:
            root = Path(folder)
            run.write(root/"sizing.json", dict(status="PASS", mode="PLAN", context={}, result=p.plan()))
            with self.assertRaises(FileNotFoundError):
                run.validate_locks(root, {})
