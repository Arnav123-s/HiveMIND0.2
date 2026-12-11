"""Guarded CLI, receipt validation and run supervision (no Torch in supervisor)."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import resource
import signal
import subprocess
import sys
import time

from . import config as c, data, verdict
from .resources import (Budget, CgroupJob, ResourceHarnessError, PENDING, THREAD_ENV,
                        group_peak, group_current, write_json, timing_gate, cpu_environment, effective_job_bytes)


def read(path):
    return json.loads(Path(path).read_text())


def preflight_passed(result, text):
    """Unittest's exit zero with skipped tests is not sufficient."""
    return (result["returncode"] == 0 and not result.get("budget_stop") and
            bool(re.search(r"(?m)^Ran \d+ tests? in ", text)) and
            bool(re.search(r"(?m)^OK\s*$", text)) and
            "skipped=" not in text and "expected failures=" not in text)


def may_launch(preflight_ok, benchmark, *, remaining_seconds):
    p = benchmark.get("projection", {})
    return bool(preflight_ok and benchmark.get("benchmark_updates_count") == 10
                and benchmark.get("kernel_cgroup_accounting") is True
                and not benchmark.get("full_training_launched")
                and p.get("gate") == "PASS_TIMING_GATE"
                and timing_gate(p["projected_cpu_seconds"], p["projected_wall_seconds"]) == "PASS_TIMING_GATE"
                and remaining_seconds > 0)


def _runs_ok(jobs, seed, arm):
    row = jobs.get((seed, arm))
    return row is not None and row["returncode"] == 0 and not row["budget_stop"]


def _batch_tape(seed, role, count):
    offsets = data.train_starts(seed, role, count)
    return [data.hash_starts(offsets[i:i+c.BATCH]) for i in range(0, len(offsets), c.BATCH)]


def _unpack_correct(hex_string, count):
    raw = bytes.fromhex(hex_string)
    data.require(len(raw) == (count+7)//8, "wrong packed correctness length")
    return [bool(raw[i//8] & (1 << (i%8))) for i in range(count)]


def _check_boundary(a, seed):
    data.require(a["seed"] == seed and a["A_updates"] == c.A_STEPS and
                 a["A_examples"] == c.A_STEPS*c.BATCH and
                 [r["starts_sha256"] for r in a["A_batches"]] == _batch_tape(seed, "A", c.A_STEPS),
                 "broken shared A tape/clock")
    data.require(a["source"]["manifest_sha256"] == c.MANIFEST_SHA and
                 a["source"]["archive_sha256"] == c.ARCHIVE_SHA and
                 a["acquired_count"] == len(set(a["acquired_ids"])) and
                 all(0 <= i < c.PANEL_SIZE for i in a["acquired_ids"]), "broken acquired cohort/source")
    ix, jx, kx = [_unpack_correct(a["A_correctness_bits"][key],c.PANEL_SIZE)
                  for key in ("init","A384","A400")]
    data.require([i for i,(x,y,z) in enumerate(zip(ix,jx,kx)) if not x and y and z] ==
                 a["acquired_ids"], "cohort differs from frozen A init/384/400 correctness")
    for correct, key in zip((ix,jx,kx),("init","A384","A400")):
        m = a[key]["A"]
        data.require(m["num_correct"] == sum(correct) and m["n"] == c.PANEL_SIZE and
                     m["log_probabilities_finite"] and math.isfinite(m["bpb"]), "invalid A panel")
    bp = a["A400"]["B"]
    data.require(bp["n"] == c.PANEL_SIZE and bp["log_probabilities_finite"] and
                 math.isfinite(bp["bpb"]), "invalid A400 B panel")
    data.require(a["bank"]["seen"] == c.A_STEPS*c.BATCH and
                 a["bank"]["raw_bytes"] == c.CAPACITY*c.WIDTH, "broken A reservoir")


def _check_arm(b, a, seed, arm):
    data.require(b["seed"] == seed and b["arm"] == arm and
                 b["fork_digest"] == a["boundary_digest"] and
                 b["B_updates"] == c.B_STEPS and b["schedule_tick"] == c.TOTAL_STEPS and
                 b["ordinary_B_examples"] == c.B_STEPS*c.BATCH and
                 b["B_examples"] == c.B_STEPS*(c.BATCH+(c.REPLAY_DRAW if arm=="R" else 0)) and
                 [r["starts_sha256"] for r in b["B_batches"]] == _batch_tape(seed, "B", c.B_STEPS) and
                 b["source_manifest_sha256"] == c.MANIFEST_SHA and b["A_train_stream_released"],
                 "broken B fork/clock/tape/source")
    data.require(set(b["horizons"]) == set(map(str, c.HORIZONS)) and
                 all(x["cohort"]["n"] == a["acquired_count"] for x in b["horizons"].values()),
                 "broken B horizon/cohort")
    counts = b["B_flip_counts"]
    data.require(counts["proposed"] == counts["vetoed"]+counts["committed"] and
                 b["flips_total"]-a["flips_total"] == counts["committed"], "broken flip accounting")
    seg = b["charged_B"]["segments"]
    data.require(seg["boundary_prepare"]["calls"] == 1 and seg["B_updates"]["calls"] == c.B_STEPS,
                 "missing charged preparation/updates")
    for key in ("wall_seconds","cpu_seconds"):
        data.require(all(math.isfinite(x[key]) and x[key]>=0 for x in seg.values()) and
                     math.isclose(b["charged_B"][key],math.fsum(x[key] for x in seg.values()),
                                  rel_tol=1e-12) and b["charged_B"][key]>0, "broken charged timer total")
    data.require(all(math.isfinite(x["cohort"]["retention"]) if x["cohort"]["retention"] is not None
                     else a["acquired_count"] == 0 for x in b["horizons"].values()), "nonfinite retention")
    for h in b["horizons"].values():
        data.require(set(h["metrics"]) == {"A","B"}, "missing full-panel score")
        correct = _unpack_correct(h["A_correctness_bits"], c.PANEL_SIZE)
        retained = sum(correct[i] for i in a["acquired_ids"])
        data.require(h["cohort"]["correct"] == retained and
                     h["cohort"]["retention"] == (retained / a["acquired_count"] if a["acquired_count"] else None)
                     and sum(correct) == h["metrics"]["A"]["num_correct"], "cohort/panel numerator mismatch")
        if arm == "N":
            data.require(h["loss_ids"] == [i for i in a["acquired_ids"] if not correct[i]],
                         "natural losses differ from frozen cohort")
        for p in h["metrics"].values():
            data.require(p["log_probabilities_finite"] and p["n"] == c.PANEL_SIZE and
                         math.isfinite(p["bpb"]), "broken full-panel score")
    if arm == "R":
        rng = data.tape(seed, "draw")
        expected = [[rng.randrange(c.CAPACITY) for _ in range(c.REPLAY_DRAW)] for _ in range(c.B_STEPS)]
        bank = b["mechanism"]["final_bank"]
        data.require([r["replay_slots"] for r in b["B_batches"]] == expected and
                     bank["draws"] == c.B_STEPS*c.REPLAY_DRAW and
                     bank["raw_sha256"] == a["bank"]["raw_sha256"] and
                     seg["A_bank_insert"]["calls"] == c.A_STEPS and seg["A_bank_allocate"]["calls"] == 1 and
                     seg["A_bank_freeze"]["calls"] == 1, "broken replay bank/tapes/charge")
    else:
        data.require(all(not r["replay_slots"] and r["ordinary_sha256"] == r["batch_sha256"]
                         for r in b["B_batches"]), "non-replay arm used extra examples")


def _check_lock_masks(dest, a, lock, sham):
    lhs = lock["mechanism"]
    rhs = sham["mechanism"]
    def groups(m):
        return [[(g["bit"], g["eligible"], g["locked"]) for g in x["groups"]] for x in m["layers"]]
    data.require(groups(lhs) == groups(rhs) and lhs["packed_bytes"] == rhs["packed_bytes"] == c.MASK_BYTES,
                 "H group counts differ from L")
    tied = sum(g["tied_locked"] for x in lhs["layers"] for g in x["groups"])
    data.require(lhs["tied_locked"] == tied and lhs["tied_fraction"] ==
                 (tied/lhs["locked_count"] if lhs["locked_count"] else None), "tied fraction mismatch")
    a_raw = (dest/"A400-switches.bin").read_bytes()
    data.require(len(a_raw) == c.MASK_BYTES and data.sha(a_raw) == a["A_switch_sha256"], "A switches pin")
    masks = {}
    for arm, m in (("L", lhs), ("H", rhs)):
        mask = (dest/f"{arm}-mask.bin").read_bytes()
        final = (dest/f"{arm}-final-switches.bin").read_bytes()
        b = lock if arm == "L" else sham
        data.require(len(mask) == len(final) == c.MASK_BYTES and data.sha(mask) == m["mask_sha256"] and
                     data.sha(final) == b["final_switch_sha256"] and
                     sum(x.bit_count() for x in mask) == m["locked_count"], "broken mask/bit hash")
        data.require(not any((x^y)&z for x,y,z in zip(a_raw, final, mask)), "a locked switch changed")
        cursor = 0
        for layer in m["layers"]:
            n = math.prod(layer["shape"])
            size = layer["packed_bytes"]
            aa = a_raw[cursor:cursor+size]
            mm = mask[cursor:cursor+size]
            one = sum(x.bit_count() for x in aa)
            sel = sum(x.bit_count() for x in mm)
            sel_one = sum((x&y).bit_count() for x,y in zip(aa,mm))
            actual_groups = [(0,n-one,sel-sel_one),(1,one,sel_one)]
            data.require(size == n//8 and actual_groups ==
                         [(g["bit"],g["eligible"],g["locked"]) for g in layer["groups"]] and
                         all(locked == eligible//8 for _,eligible,locked in actual_groups),
                         "actual packed group cardinalities differ")
            data.require(data.sha(mm) == layer["sha256"], "layer mask hash mismatch")
            cursor += size
        data.require(cursor == c.MASK_BYTES, "mask matrix lengths")
        masks[arm] = mask
    return sum((x&y).bit_count() for x,y in zip(masks["L"], masks["H"]))


def summarize(root, jobs):
    """Independent receipt cross-check, then the single registered reducer.

    Unavailable comparisons stay unavailable; keep verified measured lock
    breaches even if another budget/control failure prevented all eight pairs.
    """
    root = Path(root)
    rows, acquired, losses, gains, resources, details = [], [], [], [], [], []
    recovery_valid = lock_valid = True
    for seed in c.SEEDS:
        dest = root/str(seed)
        a = n = l = h = r = di = None
        row = [None]*5
        acq = loss_count = gain = None
        invalid = []
        if _runs_ok(jobs, seed, "A"):
            try:
                a = read(dest/"A.json")
                _check_boundary(a, seed)
                acq = a["acquired_count"]
            except (OSError, ValueError, KeyError, TypeError) as err:
                a = None
                invalid.append("A: " + str(err))
        arms = {}
        if a is not None:
            for arm in c.ARMS:
                if _runs_ok(jobs, seed, arm):
                    try:
                        b = read(dest/f"{arm}.json")
                        _check_arm(b, a, seed, arm)
                        arms[arm] = b
                    except (OSError, ValueError, KeyError, TypeError) as err:
                        invalid.append(arm + ": " + str(err))
        n, l, h, r = (arms.get(arm) for arm in c.ARMS)
        endpoint = str(c.B_STEPS)
        recovered = None
        if n is not None:
            nl = n["horizons"][endpoint]["loss_ids"]
            loss_count = len(nl)
            gain = a["A400"]["B"]["bpb"] - n["horizons"][endpoint]["metrics"]["B"]["bpb"]
            if _runs_ok(jobs, seed, "diagnostic"):
                try:
                    di = read(dest/"diagnostics.json")
                    data.require(set(di) == set(map(str,c.HORIZONS)), "missing hybrid horizon")
                    for horizon in c.HORIZONS:
                        d = di[str(horizon)]
                        ordinary = n["horizons"][str(horizon)]
                        data.require(d["N_full_state"] == d["N_full_state_after"] ==
                                     ordinary["full_state_digest"] and
                                     d["loss_ids"] == ordinary["loss_ids"] and
                                     d["losses"] == len(d["loss_ids"]) and
                                     d["A_switch_sha256"] == a["A_switch_sha256"] and
                                     d["true"]["switch_sha256"] == a["A_switch_sha256"] and
                                     all(d[k]["aux_digest"] == d["N_aux_digest"] and
                                         d[k]["n"] == d["losses"] and
                                         0 <= d[k]["correct"] <= d["losses"] and
                                         d[k]["directions"] == d["directions"] and
                                         d[k]["final_ones"] == d["A_ones"] and
                                         d[k]["correct"] == sum(_unpack_correct(d[k]["correctness_bits"],d["losses"])) and
                                         d[k]["log_probabilities_finite"] for k in ("true","sham")),
                                     "broken diagnostic control")
                    recovered = {k:di[endpoint][k]["correct"] for k in ("true","sham")}
                    if loss_count:
                        row[:2] = [recovered["true"]/loss_count,
                                   (recovered["true"]-recovered["sham"])/loss_count]
                except (OSError, ValueError, KeyError, TypeError) as err:
                    di = None
                    invalid.append("diagnostic: " + str(err))
        if not (a is not None and n is not None and di is not None):
            recovery_valid = False
        overlap = None
        lock_ok = all(x is not None for x in (a,n,l,h,r))
        if lock_ok:
            try:
                hashes = [[x["ordinary_sha256"] for x in b["B_batches"]] for b in (n,l,h,r)]
                data.require(all(x == hashes[0] for x in hashes), "paired ordinary B payloads differ")
                overlap = _check_lock_masks(dest, a, l, h)
                if acq:
                    nn, ll, hh, rr = [b["horizons"][endpoint]["cohort"]["correct"] for b in (n,l,h,r)]
                    row[2:] = [(ll-max(nn,hh))/acq, (ll-rr)/acq,
                               n["horizons"][endpoint]["metrics"]["B"]["bpb"]-
                               l["horizons"][endpoint]["metrics"]["B"]["bpb"]]
            except (OSError, ValueError, KeyError, TypeError) as err:
                lock_ok = False
                invalid.append("lock controls: " + str(err))
        lock_valid &= lock_ok
        jn, jl = jobs.get((seed,"N")), jobs.get((seed,"L"))
        # Require an actual L measurement, never process RSS or a configured
        # limit. Partial L can still independently breach the measured cap.
        lr = {"seed": seed}
        if jl is not None:
            lr["isolated_lock_oom"] = jl["isolated_oom"]
            if l is not None or (dest/"L-prepared.json").exists() or jl["isolated_oom"]:
                lr["L_peak"] = jl["peak_bytes"]
        pair_NL = n is not None and l is not None and [
            x["ordinary_sha256"] for x in n["B_batches"]] == [x["ordinary_sha256"] for x in l["B_batches"]]
        partial_L_verified = False
        if l is None and a is not None and (dest/"L-prepared.json").exists():
            try:
                partial_L_verified = read(dest/"L-prepared.json")["fork_digest"] == a["boundary_digest"]
            except (OSError,ValueError,KeyError,TypeError) as err:
                invalid.append("partial L preparation: "+str(err))
        if jn is not None and n is not None and (pair_NL or partial_L_verified):
            lr["N_peak"] = jn["peak_bytes"]
        if pair_NL:
            lr["N_seconds"] = n["charged_B"]["wall_seconds"]
            lr["L_seconds"] = l["charged_B"]["wall_seconds"]
        resources.append(lr)
        rows.append(row)
        acquired.append(acq)
        losses.append(loss_count)
        gains.append(gain)
        details.append({"seed": seed, "acquired": acq, "natural_losses": loss_count,
                        "recovered_numerators": recovered, "B_gain_bpb": gain,
                        "cohort_correct": {arm:b["horizons"][endpoint]["cohort"]["correct"]
                                           for arm,b in arms.items()},
                        "L_H_mask_overlap": overlap, "paired_statistics": dict(zip(c.METRICS,row)),
                        "invalid": invalid, "resource": lr})
    out = verdict.reduce_verdict(rows, acquired_per_seed=acquired, losses_per_seed=losses,
                                 b_gain_per_seed=gains, resources=resources,
                                 recovery_valid=recovery_valid, lock_valid=lock_valid)
    return {**out, "seed_rows": details, "preset": c.preset()}


def _launcher_guard(root):
    leaf, job = os.environ.get("K13_ACTIVE_CGROUP"), os.environ.get("K13_JOB_CGROUP")
    data.require(leaf and job and os.getpid() in [int(i) for i in (Path(leaf)/"cgroup.procs").read_text().split()]
                 and int((Path(job)/"memory.max").read_text()) == effective_job_bytes()
                 and int((Path(job)/"memory.swap.max").read_text()) == 0,
                 "full-training workers require their fresh verified job cgroup")
    launch = read(Path(root)/"launch.json")
    data.require(launch["authorized_full_run"] and launch["preflight_passed"] and
                 launch["timing_gate"] == "PASS_TIMING_GATE", "pre-flight/timing launch guard")
    commit = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    data.require(commit == launch["software"]["software_commit"] and not
                 subprocess.check_output(["git","status","--porcelain","--untracked-files=no"]).strip(),
                 "software changed after benchmark")


def _child_command(kind, root, *args):
    return [sys.executable, "-m", "training.experiments.k13", "_worker", kind, str(root), *map(str,args)]


def _parent_watch(root, summary, budget, memory=None):
    verdicts = {k: summary[k] for k in ("recovery","lock","overall")}
    row = {"kind":"final_verdict", "scope":"run", "step": None, "loss":None, "bpb":None,
           "s/step":None, "flips_total":None, "CPU_hours":budget["CPU_hours"],
           "Colab_units":None if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("K13_ON_COLAB") else 0.,
           "baseline_ram_bytes":None, "peak_ram_bytes":None if memory is None else memory["peak_bytes"],
           "tied_fraction":None, "verdicts":verdicts, "status":summary["status"],
           "scientific_lines":summary["limits"], "lock_resource_breaches":summary["lock_resource_breaches"]}
    with (root/"watch.jsonl").open("a") as f:
        f.write(json.dumps(row, sort_keys=True, allow_nan=False)+"\n")
    print("WATCH", json.dumps(row, sort_keys=True, allow_nan=False), flush=True)


def run_full(root, *, parent=None, start_wall=None, prior_cpu_seconds=0.):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    budget = Budget(start_wall=start_wall,prior_cpu_seconds=prior_cpu_seconds)
    jobs, workers = {}, []
    launched = False
    status = "NOT_RUN"
    notes = []
    memory = None
    write_json(root/"registration.json", c.preset())
    # This is the only full-run entry, called only with --execute-full.
    try:
        with CgroupJob(parent) as job:
            budget = Budget(start_wall=start_wall, job=job.path, reserve_seconds=30., prior_cpu_seconds=prior_cpu_seconds)
            job.budget = budget

            def child(label, cmd, *, seed=None, arm=None):
                result = job.child(label, cmd, root/"worker-logs"/(label+".log"), budget=budget)
                workers.append({**result, "seed":seed, "arm":arm})
                write_json(root/"workers.json", workers)
                if seed is not None:
                    jobs[seed,arm] = result
                print("WORKER", json.dumps({**result,"seed":seed,"arm":arm}, sort_keys=True), flush=True)
                return result
            try:
                check = child("preflight", [sys.executable,"-m","unittest","discover","-s","tests",
                                             "-p","test_k13_preflight.py","-v"])
                check_text = Path(check["log"]).read_text()
                print(check_text, end="", flush=True)
                ok = preflight_passed(check, check_text)
                if not ok:
                    status = "ABORT_PREFLIGHT"
                    notes.append("preflight nonzero / skipped / failed; no full training")
                else:
                    before = budget.receipt()
                    bench = child("benchmark", _child_command("benchmark", root/"benchmark",
                                                               before["cpu_seconds"], before["wall_seconds"]))
                    bpath = root/"benchmark"/"benchmark.json"
                    measured = read(bpath) if bpath.is_file() else {}
                    print(Path(bench["log"]).read_text(), end="", flush=True)
                    if not may_launch(ok, measured, remaining_seconds=budget.remaining()) or bench["returncode"] != 0:
                        status = measured.get("status", "ABORT_BENCHMARK")
                        if status == "PASS_TIMING_GATE":
                            status = "ABORT_BENCHMARK"
                        notes.append("timing/resource gate did not authorize full training")
                    else:
                        write_json(root/"launch.json", {"authorized_full_run":True, "preflight_passed":True,
                                   "timing_gate":"PASS_TIMING_GATE", "software":measured["environment"]})
                        launched = True
                        status = "COMPLETE"
                        for seed in c.SEEDS:
                            if budget.remaining() <= .25:
                                status = "PARTIAL_BUDGET_STOP"
                                break
                            result = child(f"{seed}-A", _child_command("A",root,seed), seed=seed, arm="A")
                            if result["returncode"] != 0:
                                status = "PARTIAL_BUDGET_STOP" if result["budget_stop"] else "PARTIAL_WORKER_FAILURE"
                                if result["budget_stop"]:
                                    break
                                continue
                            for arm in c.arm_order(seed):
                                result = child(f"{seed}-{arm}", _child_command("B",root,seed,arm),
                                               seed=seed, arm=arm)
                                if result["returncode"] != 0:
                                    status = "PARTIAL_BUDGET_STOP" if result["budget_stop"] else "PARTIAL_WORKER_FAILURE"
                                    if result["budget_stop"]:
                                        break
                            if status == "PARTIAL_BUDGET_STOP":
                                break
                            if _runs_ok(jobs,seed,"N"):
                                result = child(f"{seed}-diagnostic", _child_command("diagnostic",root,seed),
                                               seed=seed, arm="diagnostic")
                                if result["returncode"] != 0:
                                    status = "PARTIAL_BUDGET_STOP" if result["budget_stop"] else "PARTIAL_WORKER_FAILURE"
                                    if result["budget_stop"]:
                                        break
            finally:
                memory = job.memory_receipt()
                final_budget = budget.receipt()
                final_account_wall, final_account_cpu = time.monotonic(), time.process_time()
    except (ResourceHarnessError, OSError, ValueError, KeyError, subprocess.SubprocessError) as err:
        status = ("PARTIAL_BUDGET_STOP" if launched and "budget" in str(err).lower() else
                  "PARTIAL_ABORT" if launched else "ABORT_RESOURCE_HARNESS")
        notes.append(str(err))
        if "final_budget" not in locals():
            final_budget = Budget(start_wall=start_wall,prior_cpu_seconds=prior_cpu_seconds).receipt()
            final_account_wall, final_account_cpu = time.monotonic(), time.process_time()
    summary = summarize(root,jobs)
    final_budget["cpu_seconds"] += time.process_time() - final_account_cpu
    final_budget["CPU_hours"] = final_budget["cpu_seconds"]/3600
    final_budget["wall_seconds"] += time.monotonic() - final_account_wall
    if status == "COMPLETE" and not (summary["recovery_controls_valid"] and summary["lock_controls_valid"]):
        status = "COMPLETE_INVALID_CONTROLS"
    if max(final_budget["cpu_seconds"], final_budget["wall_seconds"]) >= c.HARD_SECONDS:
        # The guard normally stops with a 30s reserve for this reduction.
        status = "PARTIAL_BUDGET_STOP"
        notes.append("hard budget reached; invalidate statistical comparisons")
        summary["recovery_controls_valid"] = summary["lock_controls_valid"] = False
        summary["recovery"] = "INCONCLUSIVE"
        summary["lock"] = "KILL" if summary["lock_resource_breaches"] else "INCONCLUSIVE"
        summary["overall"] = "KILL" if summary["lock"] == "KILL" else "INCONCLUSIVE"
    summary.update(status=status, full_training_launched=launched, notes=notes,
                   budget=final_budget, job_memory=memory, workers=workers)
    # R's A-time bank was built during shared A. Report both measured peaks
    # and their maximum, not a guessed process RSS or merely the bank bytes.
    summary["arm_memory"] = [{"seed":seed,"arm":arm,"B_peak_bytes":jobs[seed,arm]["peak_bytes"],
                              "A_shared_peak_bytes":jobs[seed,"A"]["peak_bytes"] if (seed,"A") in jobs else None,
                              "peak_including_charged_A_prep_bytes":max(jobs[seed,arm]["peak_bytes"],
                                  jobs[seed,"A"]["peak_bytes"]) if arm=="R" and (seed,"A") in jobs
                              else jobs[seed,arm]["peak_bytes"]}
                             for seed in c.SEEDS for arm in c.ARMS if (seed,arm) in jobs]
    write_json(root/"summary.json", summary)
    _parent_watch(root, summary, final_budget, memory)
    print("K13", status, {k:summary[k] for k in ("recovery","lock","overall")}, flush=True)
    return 0 if status == "COMPLETE" else 2


def _local_benchmark_limits(prior_cpu, prior_wall):
    # Diagnostic-only on nondelegated hosts. These guard this single process,
    # but never qualify the process-tree RAM/no-swap claim.
    remaining = int(min(c.HARD_SECONDS-prior_cpu, c.HARD_SECONDS-prior_wall))
    if remaining <= 1:
        raise ResourceHarnessError("no time budget remains")
    for limit, value in ((resource.RLIMIT_CPU, remaining), (resource.RLIMIT_AS, c.JOB_BYTES)):
        old_soft, old_hard = resource.getrlimit(limit)
        cap = value if old_hard == resource.RLIM_INFINITY else min(value, old_hard)
        resource.setrlimit(limit, (cap,cap))
    signal.setitimer(signal.ITIMER_REAL, remaining)


def main(argv=None):
    started = time.monotonic()
    pars = argparse.ArgumentParser(description="K13 CPU-only experiment; no implicit full training")
    sub = pars.add_subparsers(dest="command", required=True)
    for name in ("benchmark","run"):
        p = sub.add_parser(name)
        p.add_argument("--archive", required=True, type=Path)
        p.add_argument("--manifest", type=Path, default=c.MANIFEST)
        p.add_argument("--out", required=True, type=Path)
        p.add_argument("--prior-cpu-seconds", type=float, default=0.)
        p.add_argument("--prior-wall-seconds", type=float, default=0.)
        if name == "run":
            p.add_argument("--execute-full", action="store_true", required=True)
            p.add_argument("--cgroup-parent", type=Path)
    p = sub.add_parser("_worker", help=argparse.SUPPRESS)
    p.add_argument("kind", choices=("A","B","diagnostic","benchmark"))
    p.add_argument("root", type=Path)
    p.add_argument("args", nargs="*")
    args = pars.parse_args(argv)
    cpu_environment()
    if args.command in ("benchmark","run"):
        os.environ["K13_ARCHIVE"] = str(args.archive.resolve())
        os.environ["K13_MANIFEST"] = str(args.manifest.resolve())
        data.require(all(math.isfinite(x) and x>=0 for x in
                         (args.prior_cpu_seconds,args.prior_wall_seconds)), "invalid prior time")
        print("PRESET", json.dumps(c.preset(),sort_keys=True), flush=True)
    if args.command == "run":
        # Record/reject an unrelated or dirty source checkout; do not silently
        # change the registered experiment to make it fit.
        code = subprocess.run(["git","merge-base","--is-ancestor",c.BASE,"HEAD"], check=False).returncode
        data.require(code == 0, "run from the pinned K11-derived K13 branch")
        data.require(not subprocess.check_output(["git","status","--porcelain","--untracked-files=no"]).strip(),
                     "commit tracked software before full run")
        return run_full(args.out, parent=args.cgroup_parent,
                        start_wall=started-args.prior_wall_seconds,prior_cpu_seconds=args.prior_cpu_seconds)
    if args.command == "benchmark":
        data.require(args.prior_cpu_seconds >= 0 and args.prior_wall_seconds >= 0, "negative prior time")
        args.out.mkdir(parents=True, exist_ok=False)
        _local_benchmark_limits(args.prior_cpu_seconds,args.prior_wall_seconds)
        print("LOCAL CPU BENCHMARK: self-RSS only unless supervised by a verified child cgroup; "
              "no lock RAM verdict", flush=True)
        os.environ["K13_PRIOR_CPU_SECONDS"] = str(args.prior_cpu_seconds)
        prior_cpu,prior_wall = args.prior_cpu_seconds,args.prior_wall_seconds
    elif args.kind == "benchmark":
        prior_cpu,prior_wall = map(float,args.args)
    else:
        _launcher_guard(args.root)
        from . import worker
        if args.kind == "A":
            worker.run_a(int(args.args[0]),args.root)
        elif args.kind == "B":
            worker.run_b(int(args.args[0]),args.args[1],args.root)
        else:
            worker.run_diagnostic(int(args.args[0]),args.root)
        return 0
    # Heavy imports happen only in the worker; account their actual cost.
    w,p = time.monotonic(),time.process_time()
    from . import worker
    startup = {"wall_seconds":time.monotonic()-w,"cpu_seconds":time.process_time()-p}
    result = worker.benchmark(args.out if args.command=="benchmark" else args.root,
                              startup=startup, prior_cpu=prior_cpu,prior_wall=prior_wall,start_wall=started)
    return 0 if result["status"] == "PASS_TIMING_GATE" else 3
