"""Mandatory K13 pre-flight against production interfaces. Zero skips.

Run on the actual CPU with K13_MANIFEST and K13_ARCHIVE set. The live
process-tree test requires readable Linux procfs and kernel wait4 accounting.
"""
import os

from training.experiments.k13.resources import cpu_environment
cpu_environment()

import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch

from training.experiments import k13
from training.experiments.k13 import config as c, data, engine as e, resources, runner, verdict, worker


class Manifest(unittest.TestCase):
    def test_manifest_pin(self):
        p = Path(os.environ.get("K13_MANIFEST", c.MANIFEST))
        m = json.loads(p.read_bytes())
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),
                         "dd2fdfc4775366a6f7d9cea56849091088f2c2961c2a7bac6a8fbb51843a120a")
        self.assertEqual(m["AB_source"]["document_reset_offsets"], [0, 466292])
        for role in ("A", "B"):
            self.assertEqual(m["roles"][role]["heldout_reserve_range_stream_local"], [408005,466292])
        data.verify_reference()

    def test_archive_source_stream_and_concat_pins(self):
        m = json.loads(Path(os.environ.get("K13_MANIFEST", c.MANIFEST)).read_bytes())
        corpus = k13.verified_data()
        r = corpus.receipt
        self.assertEqual(r["archive_sha256"], m["corpus"]["archive"]["sha256"])
        self.assertEqual(r["archive_git_blob"], m["corpus"]["archive"]["git_blob_sha1"])
        self.assertEqual(r["AB_sha256"], m["AB_source"]["sha256"])
        self.assertEqual([x["sha256"] for x in r["members"]],
                         [x["sha256"] for x in m["shards_in_upstream_manifest_order"]])
        for role in ("A","B","D"):
            self.assertEqual(r["roles"][role]["source_sha256"], m["roles"][role]["upstream_document_sha256"])
            self.assertEqual(r["roles"][role]["stream_sha256"], m["roles"][role]["stream_sha256"])
        with zipfile.ZipFile(os.environ["K13_ARCHIVE"]) as z:
            for role in ("A","B"):
                original = z.read(m["roles"][role]["shard_id"])
                self.assertEqual(corpus.streams[role], original[:466292])
        self.assertFalse(r["D_used"])
        self.assertFalse(r["emma_suffix_used"])
        self.assertNotIn("D", corpus.streams)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"bad.json"
            p.write_bytes(Path(os.environ.get("K13_MANIFEST", c.MANIFEST)).read_bytes()+b" ")
            with self.assertRaisesRegex(ValueError,"manifest SHA-256"):
                k13.verified_data(manifest=p)


class Runner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        e.setup_cpu()
        cls.d = k13.verified_data()

    def test_source_and_panels(self):
        expected = 408005 + np.arange(8192)*58279//8192
        for role in ("A","B"):
            np.testing.assert_array_equal(self.d.panel_starts(role), expected)
            self.assertEqual(len(self.d.panel(role)), 8192*9)
            self.assertEqual(len(self.d.window(role,407996,split="train")),9)
            for start in (407997,408004,408005,-1):
                with self.assertRaises(ValueError):
                    self.d.window(role,start,split="train")
            with self.assertRaises(ValueError):
                self.d.window(role,408004,split="heldout")
            with self.assertRaises(ValueError):
                self.d.window(role,466284,split="heldout")
        starts = k13.train_starts(101)
        self.assertGreaterEqual(min(starts),0)
        self.assertLess(max(starts)+8,408005)
        with self.assertRaisesRegex(ValueError,"archive SHA-256"):
            k13.verified_data(flip_archive_byte=0)
        with self.assertRaises(ValueError):
            self.d.window("D",0)
        b_stage = k13.verified_data()
        panel = b_stage.panel("A")
        b_stage.restrict_B_stage()
        self.assertEqual(b_stage.panel("A"),panel)
        self.assertEqual(len(b_stage.streams["A"]),58287)
        with self.assertRaises(ValueError):
            b_stage.window("A",0,split="train")

    def test_mask_and_ambiguity(self):
        s = [0]*8+[1]*8
        v = [-90]+[10]*7+[-10]*7+[90]
        mask = k13.lock_mask(s,v)
        self.assertEqual(np.flatnonzero(mask).tolist(), [0,15])
        self.assertEqual(np.flatnonzero(k13.sham_mask(s,mask,seed=11)).tolist(),[7,15])
        a,b = k13.score(np.zeros((2,256)),[7,9])
        self.assertEqual((a,b),(0.,8.))
        logits = np.full((2,256),-100.)
        logits[:,[7,9]] = 0.
        self.assertEqual(k13.score(logits,[7,9]),(.5,1.))
        logits[0,7] = np.nan
        with self.assertRaisesRegex(ValueError,"nonfinite scored log probability"):
            k13.score(logits,[7,9])

    def test_live_paths(self):
        q = k13.toy_receipt(seed=101)
        self.assertEqual(q["empty_mask_digest"],q["ordinary_digest"])
        self.assertEqual(q["fork_digests"],[q["boundary_digest"]]*4)
        self.assertEqual(len(q["ordinary_B_hashes"]),4)
        self.assertEqual(len(set(q["ordinary_B_hashes"])),1)
        self.assertTrue(set(q["replay_occurrence_ids"]) <= set(q["observed_A_ids"]))
        self.assertEqual(len(q["replay_occurrence_ids"]),4)
        self.assertEqual(q["replay_batch_shape"],(68,9))
        self.assertEqual(q["after_bits"],[0,1])
        self.assertEqual(q["after_evidence"],[80,32])
        self.assertEqual((q["proposed"],q["vetoed"],q["committed"]),(2,1,1))
        self.assertEqual(q["actual_flips"],1)
        self.assertEqual(q["governor"],.85)
        for old,true,sham,target in zip(q["N_bits"],q["true_bits"],q["sham_bits"],q["A_bits"]):
            np.testing.assert_array_equal(true,target)
            self.assertEqual(e.directions(old,true),e.directions(old,sham))
            self.assertEqual(int(true.sum()),int(sham.sum()))
        self.assertTrue(any(not np.array_equal(a,n) for a,n in zip(q["A_bits"],q["N_bits"])))
        self.assertTrue(any(not np.array_equal(a,n) for a,n in zip(q["true_bits"],q["sham_bits"])))
        self.assertEqual(q["hybrid_aux_digests"],[q["N_aux_digest"]]*2)
        np.testing.assert_array_equal(q["hybrid_weight"],q["alpha"]*q["true_bits"][0]+q["beta"])
        self.assertEqual(q["state_before_probes"],q["state_after_probes"])
        self.assertEqual(q["loss_ids"],[1,3])
        self.assertEqual(q["hybrid_correct_on_loss_ids"],[1,0])
        self.assertTrue(q["scored_hybrid_log_probabilities_finite"])

    def test_reducer(self):
        at = [[.50,.20,.03,-.01,-.02]]*8
        good = [[.60,.30,.05,.01,.01]]*8
        kill = [[.60,.30,.00,.01,.01]]*8
        self.assertEqual(k13.fixture_verdict(at),("PASS","PASS"))
        self.assertEqual(k13.fixture_verdict(kill),("PASS","KILL"))
        self.assertEqual(k13.fixture_verdict(good,losses_per_seed=[63]*8),("INCONCLUSIVE",)*2)
        self.assertEqual(k13.fixture_verdict(good,lock_peak=10_000_000_000),("PASS","KILL"))
        self.assertEqual(k13.fixture_verdict(at,lock_time_ratio=1.20),("PASS","PASS"))
        self.assertEqual(k13.fixture_verdict(good,b_gain_per_seed=[.049]*8),("PASS","INCONCLUSIVE"))
        near = [[x+(-.01 if i%2 else .01) for x in c.LINES] for i in range(8)]
        self.assertEqual(k13.fixture_verdict(near),("INCONCLUSIVE",)*2)
        self.assertEqual(k13.fixture_verdict(good[:-1]),("INCONCLUSIVE",)*2)
        self.assertEqual(k13.fixture_verdict(good,acquired_per_seed=[255]*8),("INCONCLUSIVE",)*2)
        self.assertEqual(k13.fixture_verdict(at,recovery_valid=False),("INCONCLUSIVE","PASS"))
        self.assertEqual(k13.fixture_verdict(at,lock_valid=False),("PASS","INCONCLUSIVE"))
        samples = [0.3,0.4,0.5,0.6,0.7,0.4,0.5,0.6]
        expected = np.mean(samples)-1.894579*np.std(samples,ddof=1)/np.sqrt(8)
        self.assertAlmostEqual(verdict.limits(samples)["lower"],expected,places=14)

    def test_relative_and_absolute_ram_gate(self):
        good = [[.60,.30,.05,.01,.01]]*8
        self.assertEqual(k13.fixture_verdict(good,ordinary_peak=700_000_000,lock_peak=750_000_000),
                         ("PASS","PASS"))
        self.assertEqual(k13.fixture_verdict(good,ordinary_peak=700_000_000,lock_peak=750_000_001),
                         ("PASS","KILL"))
        self.assertEqual(k13.fixture_verdict(good,ordinary_peak=950_000_000,lock_peak=999_999_999),
                         ("PASS","PASS"))
        self.assertEqual(k13.fixture_verdict(good,ordinary_peak=950_000_000,lock_peak=1_000_000_000),
                         ("PASS","KILL"))
        self.assertEqual(k13.fixture_verdict(good,isolated_lock_oom=True,lock_valid=False),("PASS","KILL"))
        self.assertEqual(k13.fixture_verdict(good,lock_time_ratio=1.200001),("PASS","KILL"))
        self.assertEqual(c.JOB_BYTES,10_000_000_000)
        p = verdict.reduce_verdict([[None]*5]*8,acquired_per_seed=[None]*8,losses_per_seed=[None]*8,
                    b_gain_per_seed=[None]*8,resources=[{"seed":101,"L_peak":1_000_000_000}],
                    recovery_valid=False,lock_valid=False)
        self.assertEqual((p["recovery"],p["lock"],p["overall"]),("INCONCLUSIVE","KILL","KILL"))

    def test_seeded_ties_and_packed_storage(self):
        bits = np.array([0]*64+[1]*64,dtype=np.uint8)
        evidence = np.where(bits == 1,127,-127).astype(np.int16)
        seed = 101
        rng = random.Random(seed+55000)
        expected = sorted(rng.sample(list(range(64)),8)+rng.sample(list(range(64,128)),8))
        m, groups = k13.lock_mask(bits,evidence,rng=data.tape(seed,"lock"),receipt=True)
        self.assertEqual(np.flatnonzero(m).tolist(),expected)
        self.assertFalse(np.array_equal(m,k13.lock_mask(bits,evidence,rng=data.tape(202,"lock"))))
        self.assertEqual(sum(g["tied_locked"] for g in groups),16)
        self.assertEqual(sum(g["randomized_locked"] for g in groups),16)

        tr = e.Engine(seed)
        for s, v in zip(tr.bi.state,tr.bi.evid):
            v.copy_(((2*s-1)*127).to(torch.int16))
        l, lr = e.build_policy(tr,"L",seed)
        h, hr = e.build_policy(tr,"H",seed)
        self.assertEqual(len(l.masks),12)
        self.assertEqual(l.bytes,h.bytes)
        self.assertEqual(l.bytes,73728)
        self.assertTrue(all(type(x) is bytes for x in l.masks))
        self.assertEqual(lr["tied_fraction"],1.)
        self.assertEqual(lr["randomized_tied_fraction"],1.)
        self.assertEqual(lr["score_dtype"],"int16")
        self.assertEqual(lr["mask_sha256"],e.build_policy(tr,"L",seed)[1]["mask_sha256"])
        for i,(a,b) in enumerate(zip(lr["layers"],hr["layers"])):
            shape = tuple(tr.bi.state[i].shape)
            self.assertTrue(np.array_equal(e.unpack(l.masks[i],shape),
                                          e.unpack(e.packed(e.unpack(l.masks[i],shape)),shape)))
            self.assertEqual([(g["bit"],g["locked"],g["eligible"]) for g in a["groups"]],
                             [(g["bit"],g["locked"],g["eligible"]) for g in b["groups"]])

    def test_model_and_all_position_update(self):
        tr = e.Engine(101)
        a = tr.allocation_receipt()
        self.assertEqual(a["switch_count"],589824)
        self.assertEqual(a["model_parameters"],36*128*128+318*128)
        self.assertEqual(a["switch_dtype"],"torch.float32")  # actual pinned representation
        self.assertEqual(a["evidence_dtype"],"torch.int16")
        self.assertEqual((tr.bi.gamma,tr.bi.tau,tr.bi.total,tr.bi.flip_schedule,tr.bi.ortho),
                         (.98,64,912,"sync",True))
        self.assertTrue(torch.are_deterministic_algorithms_enabled())
        self.assertEqual((torch.get_num_threads(),torch.get_num_interop_threads()),(1,1))
        self.assertIsNone(torch.version.cuda)
        self.assertTrue(all(p.device.type=="cpu" for p in tr.model.parameters()))
        for k,v in resources.THREAD_ENV.items():
            self.assertEqual(os.environ[k],v)
        del tr
        toy = e.Engine(101,dim=8)
        _, payload = toy.next_batch(self.d,"A")
        x = e.as_windows(payload)
        with torch.no_grad():
            logits = toy.model(x[:,:-1])
            expected = float(e.F.cross_entropy(logits.reshape(-1,256),x[:,1:].reshape(-1)))
        initial = toy.snapshot()
        info = toy.update(payload)
        self.assertEqual(info["loss"],expected)
        self.assertEqual(info["supervised_targets"],64*8)
        self.assertEqual(toy.bi.step_n,1)
        expected_digest = toy.digest()
        toy.restore(initial)
        for p in list(toy.model.parameters())+toy.bi.log_a+toy.bi.beta:
            p.grad = torch.full_like(p,99.)
        toy.update(payload)
        self.assertEqual(toy.digest(),expected_digest,"stale model/trainer gradients were not cleared")
        self.assertTrue(all(-127<=int(v.min()) and int(v.max())<=127 for v in toy.bi.evid))

    def test_independent_tapes_reservoir_and_rotation(self):
        class Spy:
            def __init__(self): self.calls=[]
            def randrange(self,n):
                self.calls.append(n)
                return n-1
        spy = Spy()
        self.assertEqual(data.draw_starts(spy),[407996]*64)
        self.assertEqual(spy.calls,[407997]*64)
        for role,offset in (("A",10000),("B",20000)):
            rng = random.Random(101+offset)
            self.assertEqual(k13.train_starts(101,role,1),[rng.randrange(407997) for _ in range(64)])
        self.assertNotEqual(k13.train_starts(101,"A",1),k13.train_starts(101,"B",1))
        expected = [tuple(c.ARMS[i:]+c.ARMS[:i]) for i in range(4)]*2
        self.assertEqual([c.arm_order(seed) for seed in c.SEEDS],expected)
        # Use all 25,600 distinct fixture occurrences and independent algorithm R.
        seed = 101
        raw = b"".join(i.to_bytes(9,"little") for i in range(25600))
        bank = data.Reservoir(seed)
        for i in range(0,len(raw),64*9):
            bank.add(raw[i:i+64*9])
        bank.freeze(25600)
        insert = random.Random(seed+30000)
        ids = list(range(4096))
        for i in range(4096,25600):
            j = insert.randrange(i+1)
            if j < 4096:
                ids[j] = i
        self.assertEqual(bytes(bank.raw),b"".join(i.to_bytes(9,"little") for i in ids))
        self.assertEqual(len(bank.raw),4096*9)
        self.assertIsNone(bank.ids)
        draw = random.Random(seed+40000)
        before = bank.receipt()["raw_sha256"]
        for _ in range(512):
            payload, slots, _ = bank.draw()
            self.assertEqual(slots,[draw.randrange(4096) for _ in range(4)])
            self.assertEqual(payload,b"".join(ids[i].to_bytes(9,"little") for i in slots))
        self.assertEqual(bank.draw_count,2048)
        self.assertEqual(bank.receipt()["raw_sha256"],before)

    def test_frozen_cohort_and_empty_losses(self):
        ids = e.acquired_ids([0,0,1,0,1],[1,0,1,1,1],[1,1,1,1,0])
        self.assertEqual(ids,[0,3])
        self.assertEqual(e.retention(ids,[1,1,0,1]),{"correct":2,"n":2,"retention":1.})
        self.assertEqual(e.natural_losses(ids,[1,0,0,0]),[3])
        self.assertEqual(e.natural_losses(ids,[1,0,0,1]),[])
        tr = e.Engine(101,dim=8)
        before = tr.digest()
        empty = tr.evaluate(b"")
        self.assertEqual((empty["n"],empty["top1"],empty["bpb"]),(0,None,None))
        self.assertEqual(tr.digest(),before)
        h = e.diagnostic_pair(tr,tr.switch_arrays(),self.d,[],3)
        self.assertEqual(h["true"]["recovery"],None)
        self.assertEqual(h["sham"]["recovery"],None)
        self.assertEqual(h["N_full_state"],h["N_full_state_after"])


class ResourceHarness(unittest.TestCase):
    def test_peak_is_measured_not_configured_limit(self):
        from training.experiments.k13 import proc_tree

        measured = proc_tree.ProcessTreePeak()
        baseline = measured.observe(proc_tree.sample_tree(os.getpid()))
        self.assertGreater(baseline, 0)
        self.assertGreaterEqual(measured.peak_bytes, baseline)
        self.assertLess(measured.peak_bytes, c.JOB_BYTES)
        with patch.object(proc_tree, "resident_bytes", side_effect=PermissionError("unreadable smaps")):
            with self.assertRaisesRegex(resources.ResourceHarnessError, "Cannot measure live PID"):
                proc_tree.sample_tree(os.getpid())

    def test_live_process_tree_memory(self):
        # A lightweight supervisor ensures the measured aggregate exceeds
        # any fork-inherited high water from the Torch-loaded test process.
        code = ("import json, sys; "
                "from training.experiments.k13.resources import prove_child_memory; "
                "print(json.dumps(prove_child_memory(directory=sys.argv[1])))")
        with tempfile.TemporaryDirectory() as tmp:
            receipt = json.loads(subprocess.check_output([sys.executable, "-c", code, tmp], timeout=30))
        child, job = receipt["child"], receipt["job"]
        self.assertTrue(child["measurement_verified"])
        self.assertGreaterEqual(child["max_live_processes"], 3)
        self.assertGreaterEqual(child["sampled_peak_bytes"], 96*1024**2)
        self.assertGreater(child["sampled_peak_bytes"], max(v["after"] for v in receipt["observed"]))
        self.assertGreater(child["sampled_peak_bytes"], child["kernel_high_water_bytes"])
        self.assertEqual(child["peak_bytes"], child["sampled_peak_bytes"])
        self.assertGreater(job["sampled_peak_bytes"], child["sampled_peak_bytes"])
        self.assertEqual(job["swap_peak_bytes"], 0)
        self.assertLess(job["peak_bytes"], job["job_ceiling_bytes"])
        print("LIVE PROCESS TREE PEAK", json.dumps(receipt, sort_keys=True), flush=True)

    def test_short_lived_children_exit_mid_sample(self):
        from contextlib import nullcontext
        from training.experiments.k13 import proc_tree

        root = os.getpid()
        read_bytes, inspect = Path.read_bytes, proc_tree.process
        exits = []
        # Keep a second child alive so dropping the entire sample cannot pass.
        command = [sys.executable, "-S", "-c", "import sys; sys.stdin.read()"]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as sibling:
            for opened in (True, False) * 6:
                with subprocess.Popen(command, stdin=subprocess.PIPE) as child:
                    snapshot = inspect(child.pid)

                    def read_during_exit(path):
                        if path != proc_tree.PROC / str(child.pid) / "status":
                            return read_bytes(path)
                        # Release only after enumeration and RSS sampling.
                        # Reading an open descriptor gets ESRCH. Reopen gets ENOENT.
                        try:
                            with (path.open("rb") if opened else nullcontext()) as stream:
                                child.stdin.close()
                                self.assertEqual(child.wait(timeout=5), 0)
                                return stream.read() if opened else read_bytes(path)
                        except (ProcessLookupError, FileNotFoundError) as error:
                            exits.append(type(error).__name__)
                            raise

                    def stat(pid):
                        # Reproduce Colab's lagging /stat even after ESRCH.
                        return snapshot if opened and pid == child.pid else inspect(pid)

                    with patch.object(proc_tree, "process", stat), patch.object(
                            Path, "read_bytes", read_during_exit):
                        rows = proc_tree.sample_tree(root)
                    live = {row.process.pid for row in rows if row.rss_bytes > 0}
                    self.assertTrue({root, sibling.pid} <= live)
                    self.assertNotIn(child.pid, live)
            self.assertEqual(exits, ["ProcessLookupError", "FileNotFoundError"] * 6)
            for error in (ProcessLookupError(), FileNotFoundError(), PermissionError()):
                with patch.object(proc_tree, "resident_bytes", side_effect=error):
                    with self.assertRaises(resources.ResourceHarnessError):
                        proc_tree.sample_tree(root)
            read_rss = proc_tree.resident_bytes
            for error in (FileNotFoundError(), PermissionError()):
                def unreadable_child(pid):
                    if pid == sibling.pid:
                        raise error
                    return read_rss(pid)
                with patch.object(proc_tree, "resident_bytes", unreadable_child):
                    with self.assertRaises(resources.ResourceHarnessError):
                        proc_tree.sample_tree(root)

            # Lose procfs after reading the root, then before enumeration.
            with tempfile.TemporaryDirectory() as tmp, patch.object(proc_tree, "PROC", proc_tree.PROC):
                def lose_proc(pid):
                    if pid == sibling.pid:
                        proc_tree.PROC = Path(tmp)/"absent"
                    return read_rss(pid)
                with patch.object(proc_tree, "resident_bytes", lose_proc):
                    with self.assertRaises(resources.ResourceHarnessError):
                        proc_tree.sample_tree(root)
                with self.assertRaises(resources.ResourceHarnessError):
                    proc_tree.sample_tree(root)
        print("LIVE CHILD EXITS 12 (6 ESRCH, 6 ENOENT), root and sibling retained", flush=True)

    def test_boundary_preparation_is_charged(self):
        class Clock:
            now = 0.
            def __call__(self): return self.now
        clock = Clock()
        timer = resources.ChargedTimer(wall_clock=clock,cpu_clock=clock)
        tr = e.Engine(101,dim=8)
        real = e.build_policy
        def costly_prepare(*args,**kwargs):
            value = real(*args,**kwargs)
            clock.now += 2.5
            return value
        with patch.object(e,"build_policy",side_effect=costly_prepare):
            e.prepare_mechanism(tr,"L",101,timer)
        with timer.measure("B_updates"):
            clock.now += 1.25
        clock.now += 100.  # research probe/logging outside charged segments
        charge = timer.receipt()
        self.assertEqual(charge["segments"]["boundary_prepare"]["wall_seconds"],2.5)
        self.assertEqual(charge["wall_seconds"],3.75)
        self.assertEqual(charge["cpu_seconds"],3.75)

    def test_timing_gate_and_launch_guard(self):
        self.assertEqual(resources.timing_gate(10800,14400),"PASS_TIMING_GATE")
        self.assertEqual(resources.timing_gate(10800.00001,14400),"ABORT_PROJECTED_CPU_ABOVE_3_HOURS")
        self.assertEqual(resources.timing_gate(10000,14400.00001),"ABORT_PROJECTED_WALL_ABOVE_4_HOURS")
        self.assertEqual(c.HARD_SECONDS,14400)
        sample = dict(cpu_seconds=.1,wall_seconds=.1)
        components = {k:sample for k in ("A_updates","N_updates","L_updates","H_updates","R_updates",
                         "full_AB_probes","diagnostic_pairs_worst_case","checkpoint_writes","checkpoint_restores",
                         "A_engine_init","R_A_bank","L_boundary","H_boundary","N_boundary","R_boundary",
                         "source_verify","worker_startup","watch_update_io")}
        p = worker.projection(components,dict(cpu_seconds=1.,wall_seconds=1.))
        self.assertEqual(sum(p["components"][k]["count"] for k in ("A_updates","N_updates","L_updates",
                            "H_updates","R_updates")),19584)
        self.assertEqual(p["components"]["diagnostic_pairs_worst_case"]["count"],32)
        self.assertEqual(p["components"]["full_AB_probes"]["count"],152)
        self.assertEqual(p["components"]["checkpoint_writes"]["count"],136)
        self.assertEqual(p["gate"],"PASS_TIMING_GATE")
        report = dict(benchmark_updates_count=10,process_tree_accounting=True,
                      full_training_launched=False,projection=p)
        self.assertTrue(runner.may_launch(True,report,remaining_seconds=1))
        self.assertFalse(runner.may_launch(False,report,remaining_seconds=1))
        self.assertFalse(runner.may_launch(True,{**report,"process_tree_accounting":False},remaining_seconds=1))
        self.assertFalse(runner.may_launch(True,{**report,"benchmark_updates_count":9},remaining_seconds=1))
        excessive = worker.projection({**components,"A_updates":dict(cpu_seconds=10.,wall_seconds=10.)},
                                      dict(cpu_seconds=1.,wall_seconds=1.))
        self.assertEqual(excessive["gate"],"ABORT_PROJECTED_CPU_ABOVE_3_HOURS")
        self.assertFalse(runner.may_launch(True,{**report,"projection":excessive},remaining_seconds=1))
        self.assertFalse(runner.may_launch(True,report,remaining_seconds=0))
        passed = {"returncode":0,"measurement_verified":True,"stop_reason":None}
        self.assertTrue(runner.preflight_passed(passed,"Ran 17 tests in 1s\n\nOK\n"))
        self.assertFalse(runner.preflight_passed(passed,"Ran 16 tests in 1s\n\nOK\n"))
        self.assertFalse(runner.preflight_passed(passed,"Ran 17 tests in 1s\n\nOK (skipped=1)\n"))
        self.assertFalse(runner.preflight_passed({**passed,"measurement_verified":False},
                                                 "Ran 17 tests in 1s\n\nOK\n"))

    def test_watch_schema(self):
        # Watch samples the current tree with the production procfs meter.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"watch.jsonl"
            w = resources.Watch(p,scope="fixture")
            r = w.log("fixture",step=1,loss=2.,bpb=2./math.log(2),
                      seconds=.2,flips_total=3,tied_fraction=.5)
            self.assertEqual(json.loads(p.read_text()),r)
            self.assertTrue({"step","loss","bpb","s/step","flips_total","CPU_hours","Colab_units",
                             "baseline_ram_bytes","peak_ram_bytes","tied_fraction","verdicts"}<=set(r))
            self.assertEqual(r["verdicts"],resources.PENDING)
            self.assertGreaterEqual(r["peak_ram_bytes"],r["baseline_ram_bytes"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
