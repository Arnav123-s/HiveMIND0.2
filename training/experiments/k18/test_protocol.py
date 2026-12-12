"""Synthetic receipts exercise the actual scheduler and adjudication, never score holdout."""
import copy
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import decision as d
import run
from sources import sha


def fixtures():
    rows = []
    for i, seed in enumerate(d.SEEDS):
        block, lane = divmod(i, 2)
        for side in (0, 1):
            order = (block+lane+side) % 2
            start = 80*block + 40*order
            rows.append(dict(seed=seed, init=seed, initial=sha(str(seed).encode()),
                             order=order, round=block, lane=lane, core=lane, affinity=[lane],
                             start_s=start, end_s=start+39, wall_s=39, treatment=bool(side),
                             steps=768, batches=d.BATCHES.copy(), panels=d.PANELS,
                             peak_bytes=10**8, swap_bytes=0, seconds=dict(text=30., forward=.25),
                             scores=dict(A_after_A=3., A_after_B=3., B_after_B=2.5-.04*side)))
    return rows


class Protocol(unittest.TestCase):
    def test_power(self):
        plan = d.plan()
        self.assertEqual(plan["seeds"], list(range(101, 3233, 101)))
        self.assertAlmostEqual(plan["planning_half_width"], .005694836, places=9)
        self.assertLess(plan["planning_half_width"], d.KILL_BPB)

        # Independent noncentral-t check. Given sample variance, the sample mean
        # is normal. Integrate its pass probability over chi²(31) by midpoint rule.
        def pass_probability(mu):
            k = (len(d.SEEDS)-1)/2
            shift = (mu - d.PASS_BPB)*math.sqrt(len(d.SEEDS))/plan["planning_sd"]
            def integrand(v):
                density = (v/2)**(k-1) * math.exp(-v/2)/(2*math.gamma(k))
                return density * .5*math.erfc((d.T95*math.sqrt(v/(2*k))-shift)/math.sqrt(2))
            return math.fsum(integrand((i+.5)/20) for i in range(4000))/20
        self.assertAlmostEqual(pass_probability(.030), .05)
        self.assertAlmostEqual(pass_probability(.040), .897327995)
        # At zero gain, the kill probability is the symmetric .015 displacement.
        self.assertAlmostEqual(pass_probability(d.PASS_BPB+d.KILL_BPB), .996744501)

    def test_frozen_lines(self):
        self.assertEqual(d.classify(.030, .040), "PASS")
        self.assertEqual(d.classify(-.020, .014999), "KILL")
        self.assertEqual(d.classify(.005, .015), "INCONCLUSIVE")
        self.assertEqual(d.classify(.02999, .035), "INCONCLUSIVE")
        self.assertEqual(d.classify(-.020, .030), "INCONCLUSIVE")
        bounds = d.limits([.01, .03]*16)
        self.assertAlmostEqual(bounds["lower"], .02 - 1.6955187825458649*.01/math.sqrt(31))
        for values in ([.05]*31, [.05]*33, [math.nan]*32):
            with self.assertRaises(ValueError):
                d.limits(values)

    def test_only_b_can_win(self):
        rows = fixtures()
        for row in rows[1::2]:
            row["scores"].update(A_after_B=2., B_after_B=2.48)
        self.assertEqual(d.screen(rows)["verdict"], "INCONCLUSIVE")
        for row in rows[1::2]:
            row["scores"].update(B_after_B=2.51)
        self.assertEqual(d.screen(rows)["verdict"], "KILL")

    def test_retention_veto(self):
        for before, after, verdict in ((.04, .04, "KILL"), (-.04, 0., "KILL"),
                                       (0., .01, "PASS"), (0., .5, "KILL")):
            rows = fixtures()
            for row in rows[1::2]:
                row["scores"].update(A_after_A=3.+before, A_after_B=3.+after)
            result = d.screen(rows)
            self.assertEqual(result["primary"], "PASS")
            self.assertEqual(result["verdict"], verdict)
            self.assertAlmostEqual(result["A_final"]["mean"], after)
            self.assertAlmostEqual(result["A_forgetting"]["mean"], after-before)
        # A mean below cap cannot clear a bound straddling the cap.
        rows = fixtures()
        for row in rows[1::4]:
            row["scores"]["A_after_B"] += .038
        self.assertEqual(d.screen(rows)["verdict"], "INCONCLUSIVE")

    def test_broken_pairs(self):
        for change in (dict(order=0), dict(seed=202), dict(init=999), dict(steps=769),
                       dict(treatment=False), dict(core=1), dict(batches={}), dict(panels="x"),
                       dict(lane=1), dict(affinity=[0, 1]), dict(start_s=38, end_s=77),
                       dict(wall_s=121), dict(swap_bytes=1), dict(initial="0"*64),
                       dict(scores=dict(A_after_A=3., A_after_B=3., B_after_B=math.nan))):
            rows = fixtures()
            rows[1].update(change)
            with self.assertRaises(ValueError):
                d.screen(rows)
        with self.assertRaises(ValueError):
            d.screen(fixtures()[:-1])
        rows = fixtures()
        for r in rows[4:6]:
            r.update(core=1, affinity=[1])
        with self.assertRaises(ValueError):
            d.screen(rows)

    def test_caps(self):
        rows = fixtures()
        rows[1]["peak_bytes"] += 16*1024**2
        for row in rows[1::2]:
            row["seconds"] = dict(text=32.4, forward=.27)
        self.assertEqual(d.screen(rows)["verdict"], "PASS")
        for field in ("text", "forward"):
            broken = copy.deepcopy(rows)
            broken[1]["seconds"][field] *= 1.01
            with self.assertRaises(ValueError):
                d.screen(broken)
        rows[1]["peak_bytes"] += 1
        with self.assertRaises(ValueError):
            d.screen(rows)

    def test_lane_order(self):
        calls = []
        rows = fixtures()

        def dispatch(cmd, timeout):
            seed, side = map(int, cmd[-2:])
            lane = int(cmd[2])
            calls.append((lane, seed, side))
            if lane == 0:
                time.sleep(.001)  # force unequal throughput
            row = rows[2*d.SEEDS.index(seed)+side]
            row["seconds"] = dict(text=1e-9, forward=1e-9)
            return run.encoded(row)

        with TemporaryDirectory() as tmp, patch("builtins.print"), \
                patch.object(run.subprocess, "check_output", dispatch):
            got = run.pairs(Path(tmp), [0, 1], time.perf_counter(), run.cpu_seconds())
            self.assertEqual(d.screen(got)["verdict"], "PASS")
            self.assertEqual(len(list(Path(tmp).glob("arm-*.json"))), 64)
        for block in range(16):
            for phase in range(2):
                k = block*4 + phase*2
                self.assertEqual(sorted(calls[k:k+2]),
                                 [(j, d.SEEDS[block*2+j], (block+j+phase)%2) for j in (0, 1)])
        for lane in (0, 1):
            self.assertEqual(sum(s for j, _, s in calls if j == lane), 16)
            self.assertEqual(sum(r["treatment"] for r in got
                                 if r["lane"] == lane and r["order"] == 0), 8)

    def test_budget_stop(self):
        with TemporaryDirectory() as tmp, patch.object(run.subprocess, "check_output") as mock:
            for cores, wall, cpu in (([0, 0], 0, 0), ([0, 1], 4200, 0), ([0, 1], 0, 5300)):
                with self.assertRaises(ValueError):
                    run.pairs(Path(tmp), cores, time.perf_counter()-wall, run.cpu_seconds()-cpu)
            mock.assert_not_called()

    def test_projection(self):
        rows = [dict(wall_s=10, loop_s=8, steps=128, peak_bytes=300*d.MIB, swap_bytes=0)]*2
        projected = d.projection(rows, 2)
        self.assertEqual(projected["cpu_s"], 30 + 64*75)
        self.assertEqual(projected["wall_s"], 30 + 32*75)
        self.assertEqual(projected["peak_bytes"], 856*d.MIB)
        for bad in (dict(wall_s=15, loop_s=10), dict(peak_bytes=6*10**9)):
            with self.assertRaises(ValueError):
                d.projection([dict(rows[0], **bad), rows[1]], 2)

    def test_receipts(self):
        with TemporaryDirectory() as tmp, patch("builtins.print"):
            folder = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                run.validate_locks(folder, {}, 2)
            file = folder / "sizing.json"
            receipt = dict(mode="PLAN", status="PASS", context={}, result=d.plan())
            run.write(file, receipt)
            with self.assertRaises(FileExistsError):
                run.write(file, receipt)
            self.assertEqual(run.read(file, "PLAN", {})[0], d.plan())
            with self.assertRaises(ValueError):
                run.read(file, "PLAN", {"cpu": "other"})
            file.write_text(file.read_text().replace("0.03", "0.02"))
            with self.assertRaises(ValueError):
                run.read(file, "PLAN", {})
