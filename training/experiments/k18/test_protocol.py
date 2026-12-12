"""Synthetic receipts exercise the actual scheduler and adjudication, never score holdout."""
import copy
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import decision as d
import lanes
import preflight
import run
from sources import sha


def fixtures(jobs=2):
    rows = []
    for i, seed in enumerate(d.SEEDS):
        block, lane = divmod(i, jobs)
        for side in (0, 1):
            order = (block+lane+side) % 2
            start = 80*block + 40*order
            rows.append(dict(seed=seed, init=seed, initial=sha(str(seed).encode()),
                             order=order, round=block, lane=lane, core=lane, affinity=[lane],
                             start_s=start, end_s=start+39, wall_s=39, treatment=bool(side),
                             ready_s=start+36, forward_start_s=start+37,
                             steps=768, batches=d.BATCHES.copy(), panels=d.PANELS,
                             peak_bytes=10**8, swap_bytes=0, seconds=dict(text=30., forward=.25),
                             scores=dict(A_after_A=3., A_after_B=3., B_after_B=2.5-.04*side,
                                         B_after_B_zeroed=4.-.01*side)))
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
        # Reflect the lower-tail event about the common decision threshold.
        for mu, power in ((0, 1.), (.015, .996744501), (.020, .897327995),
                          (.025, .425137088), (.030, .05)):
            self.assertAlmostEqual(pass_probability(d.PASS_BPB+d.KILL_BPB-mu), power)

    def test_frozen_lines(self):
        self.assertEqual(d.classify(.030, .040), "PASS")
        self.assertEqual(d.classify(.030, .030), "PASS")
        self.assertEqual(d.classify(.005, .015), "KILL")
        self.assertEqual(d.classify(.005, math.nextafter(.030, 0)), "KILL")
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
        self.assertEqual(d.screen(rows)["verdict"], "KILL")
        for row in rows[1::2]:
            row["scores"].update(B_after_B=2.51)
        self.assertEqual(d.screen(rows)["verdict"], "KILL")

    def test_retention_veto(self):
        # Review counterexample. F = +.030 despite a lead on both books.
        rows = fixtures()
        for c, t in zip(rows[::2], rows[1::2]):
            c["scores"].update(A_after_A=2.500, A_after_B=2.550)
            t["scores"].update(A_after_A=2.450, A_after_B=2.530, B_after_B=2.45)
        result = d.screen(rows)
        self.assertEqual(result["verdict"], "PASS")
        self.assertAlmostEqual(result["A_forgetting"]["mean"], .030)
        self.assertFalse(result["A_forgetting"]["enforced"])
        for before, after, verdict in ((.04, .04, "KILL"), (-.04, 0., "PASS"),
                                       (-.05, -.02, "PASS"), (-.04, .001, "KILL"),
                                       (0., .01, "PASS"), (0., .5, "KILL")):
            rows = fixtures()
            for row in rows[1::2]:
                row["scores"].update(A_after_A=3.+before, A_after_B=3.+after)
            result = d.screen(rows)
            self.assertEqual(result["primary"], "PASS")
            self.assertEqual(result["verdict"], verdict)
            self.assertAlmostEqual(result["A_final"]["mean"], after)
            self.assertAlmostEqual(result["A_forgetting"]["mean"], after-before)
            self.assertIs(result["A_forgetting"]["enforced"], after > 0)
        # A mean below cap cannot clear a bound straddling the cap.
        rows = fixtures()
        for row in rows[1::4]:
            row["scores"]["A_after_B"] += .038
        self.assertEqual(d.screen(rows)["verdict"], "INCONCLUSIVE")

    def test_forgetting_upper_only_when_behind(self):
        rows = fixtures()
        for row in rows[1::4]:
            row["scores"]["A_after_A"] -= .038
        for penalty, expected in ((-.001, "PASS"), (0., "PASS"), (.001, "INCONCLUSIVE")):
            for row in rows[1::2]:
                row["scores"]["A_after_B"] = 3. + penalty
            result = d.screen(rows)
            self.assertLess(result["A_forgetting"]["lower"], .020)
            self.assertGreater(result["A_forgetting"]["upper"], .020)
            self.assertEqual(result["verdict"], expected)

    def test_zeroed_diagnostic(self):
        rows = fixtures()
        result = d.screen(rows)
        self.assertAlmostEqual(result["B_zeroed_gain"]["mean"], .01)
        self.assertAlmostEqual(result["B_gain_minus_zeroed"]["mean"], .03)
        for row in rows[1::2]:
            row["scores"]["B_after_B_zeroed"] = 6.
        self.assertEqual(d.screen(rows)["verdict"], "PASS")
        rows[1]["scores"]["B_after_B_zeroed"] = math.nan
        with self.assertRaises(ValueError):
            d.screen(rows)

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
        self.assertEqual(d.screen(rows)["ram_increments"][0], d.EXTRA+1)
        for row in rows[3::2]:
            row["peak_bytes"] += d.EXTRA
        with self.assertRaisesRegex(ValueError, "mean RAM"):
            d.screen(rows)
        rows[1]["peak_bytes"] -= 1
        self.assertEqual(d.screen(rows)["mean_ram_increment"], d.EXTRA)

    def test_thread_siblings(self):
        for lists, expected in ((["0-1,7", "0-1,7", "2,5"], [0, 2]),
                                (["0,1", "0-1"], [0]), (["0", ""], [0]),
                                (["0", "broken"], [0]), (["0", "2"], [0])):
            with patch.object(os, "sched_getaffinity", return_value=set(range(len(lists)))), \
                    patch.object(Path, "read_text", side_effect=lists):
                self.assertEqual(lanes.physical_cores(), expected)
        with patch.object(os, "sched_getaffinity", return_value={3, 5}), \
                patch.object(Path, "read_text", side_effect=OSError):
            self.assertEqual(lanes.physical_cores(), [3])

    def test_forward_barrier(self):
        rows = fixtures()
        rows[3].update(ready_s=37.5, forward_start_s=38.)
        with self.assertRaisesRegex(ValueError, "peer ready"):
            d.screen(rows)

    def test_timestamp_before_parse(self):
        row = fixtures()[0]
        clock = [0.]
        def dispatch(*args, **kwargs):
            clock[0] = 119.995
            return run.encoded(row)
        def parse(raw):
            clock[0] += .006
            return row
        with patch.object(lanes.subprocess, "check_output", dispatch), \
                patch.object(lanes.json, "loads", parse), \
                patch.object(time, "perf_counter", lambda: clock[0]):
            got, = lanes.phase([0], [["dummy"]], 0., 200.)
        self.assertEqual(got["wall_s"], 119.995)

    def simulate_lanes(self, jobs):
        calls = []
        rows = fixtures(jobs)

        def dispatch(cmd, timeout, pass_fds):
            seed, side, fd = map(int, cmd[-3:])
            lane = int(cmd[2])
            calls.append((lane, seed, side))
            if lane == 0:
                time.sleep(.001)  # force unequal throughput
            row = rows[2*d.SEEDS.index(seed)+side]
            row["seconds"] = dict(text=1e-9, forward=1e-9)
            row.update(lanes.rendezvous(os.dup(fd) if fd >= 0 else -1))
            return run.encoded(row)

        with TemporaryDirectory() as tmp, patch("builtins.print"), \
                patch.object(lanes.subprocess, "check_output", dispatch):
            got = run.pairs(Path(tmp), list(range(jobs)), time.perf_counter(), run.cpu_seconds())
            self.assertEqual(d.screen(got, jobs)["verdict"], "PASS")
            self.assertEqual(len(list(Path(tmp).glob("arm-*.json"))), 64)
        return got, calls

    def test_single_lane(self):
        got, calls = self.simulate_lanes(1)
        self.assertEqual(calls, [(0, seed, (i+order)%2)
                                 for i, seed in enumerate(d.SEEDS) for order in (0, 1)])
        self.assertEqual([r["round"] for r in got[::2]], list(range(32)))
        self.assertEqual([r["first"] for r in d.plan(1)["schedule"]], [0, 1]*16)

    def test_lane_order(self):
        got, calls = self.simulate_lanes(2)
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
        with TemporaryDirectory() as tmp, patch.object(lanes.subprocess, "check_output") as mock:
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
        with self.assertRaisesRegex(ValueError, "budget"):
            d.projection(rows, 1)  # 64 serial arms breach wall even when CPU fits
        serial = d.projection([dict(r, loop_s=6) for r in rows], 1)
        self.assertEqual(serial["wall_s"], 30 + 64*60)
        self.assertEqual(serial["peak_bytes"], 492*d.MIB)
        for bad in (dict(wall_s=15, loop_s=10), dict(peak_bytes=6*10**9)):
            with self.assertRaises(ValueError):
                d.projection([dict(rows[0], **bad), rows[1]], 2)

    def test_full_width_medians(self):
        def arm(side, times):
            return dict(treatment=side, ctx=512, batch=2, warmup=2, causal=True, exact_readout=True,
                        head_sha256=str(side), step_seconds=times, forward_seconds=times.copy(),
                        peak_bytes=1000, allocator_sample_peak=900, swap_bytes=0)
        full = dict(control=arm(False, [1.]*7+[5.]), treatment=arm(True, [1.08]*8),
                    ratios=dict(step_seconds=1.08, forward_seconds=1.08),
                    ram_increment=0, allocator_increment=0)
        preflight.check_full(full)
        for key in ("step_seconds", "forward_seconds"):
            for n, ratio in ((7, 1.08), (8, 1.081)):
                broken = copy.deepcopy(full)
                broken["treatment"][key] = [ratio]*n
                broken["ratios"][key] = ratio
                with self.assertRaises(ValueError):
                    preflight.check_full(broken)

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
