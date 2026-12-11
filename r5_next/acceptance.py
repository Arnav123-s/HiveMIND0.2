"""Executable build-only acceptance gates, strictly on disjoint development data."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

from common import (ROOT, DESIGN_SHA, MASK_SHA, REGISTERED, QUALIFICATION, DEV_KEY,
                    RECORD_BYTES, EXPECTED_COUNTS, UNRESOLVED, Invalid, require,
                    sha, digest, read_json, write_json_new, write_new, cpu_seconds,
                    private_dir, producer, single_cpu_environment)


def run(script, *args, **kw):
    return subprocess.run([sys.executable, "-B", str(ROOT/script), *map(str, args)],
                          env=single_cpu_environment(), cwd=ROOT, **kw)


def expect_failure(fn, message=None):
    try:
        fn()
    except Exception as exc:
        if message is not None:
            require(message in str(exc), f"wrong failure: {exc}")
        return str(exc)
    raise AssertionError("integrity failure was incorrectly accepted")


def log_cpu():
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def decision_rows(path):
    raw = path.read_bytes()
    require(len(raw) % 17 == 0, "bad decision fixture")
    return {raw[i:i+16].hex(): raw[i+16:i+17] for i in range(0, len(raw), 17)}


def host_parity(dev, manifest_sha, output):
    """Real pinned host + full resident native events and captured action storage.

    Build ONE disjoint development host solely for RAM and inlet parity: not a
    readout accuracy/replay experiment. Keep the entire native 10,000-update
    fixture, word model, bank, misses, probes and actual captured appends resident.
    """
    import gc
    from budget import rss_now
    native = producer()
    from training.experiments.readout_trial.machine import Machine
    from training.experiments.readout_trial.readout import Arm

    class CapturedMachine(Machine):
        def __init__(self, *args):
            super().__init__(*args)
            self.actions = []
            self.ids = {}

        def _new(self, event):
            word = super()._new(event)
            uid = (event.label, len(self.words[event.label])-1)
            self.ids[word] = uid
            self.actions.append(("new", uid, int(event.subtype), bool(event.inhibitory)))
            return word

        def _append(self, word, switch):
            self.actions.append(("append", self.ids[word], switch))
            super()._append(word, switch)

    started_cpu = cpu_seconds()
    stream = native.Stream(QUALIFICATION[0])
    events = stream.events(10_000)
    probes = tuple(row[2] for row in stream.heldout(1, "probes"))
    machine = CapturedMachine(Arm.CMEM, stream, probes)
    for phase, block in enumerate(events):
        for event in block:
            machine.learn(event, check_miss=phase == 0)
    target = next(w for w in machine.words[0] if w.subtype == 0 and not w.inhibitory and w.sealed)
    packets = (dev/"runner/packets.bin").read_bytes()
    truth = [json.loads(line) for line in (dev/"custodian/truth.jsonl").read_bytes().splitlines()]
    decisions = decision_rows(dev/"decisions/decisions.look1.bin")
    decisions.update(decision_rows(dev/"decisions/decisions.look2.bin"))
    streams = {s: native.Stream(s) for s in QUALIFICATION}
    all_wires = list(range(1024))
    gc.collect()
    baseline = rss_now()
    baseline_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    host_prep_cpu = cpu_seconds()-started_cpu

    def loaded_hwm(pid):
        # Linux VmHWM belongs to the current, exec'ed address space. In
        # contrast wait4/RUSAGE_CHILDREN.ru_maxrss can retain the large
        # pre-exec parent's inherited RSS (copy-on-write, not loaded model).
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
        raise Invalid("loaded process VmHWM unavailable")

    # Load the adapter/worker AFTER taking baseline and keep actual host/replay alive.
    from checker.client import CheckerClient, offer_unrelated

    class Observation:
        __slots__ = ("native", "read_wires")
        def __init__(self, value):
            self.native, self.read_wires = value, []
        def value(self, w):
            self.read_wires.append(w)
            return self.native.value(w)

    class CapturePayload:
        def __init__(self, client):
            self.client = client
            self.last = None
        def decide(self, payload):
            self.last = payload
            return self.client.decide(payload)

    # Production inlet is exercised with the native target context and fresh
    # development source realization, but without changing the bank or scoring it.
    pre_shape = (len(machine.actions), len(stream.bank), len(target.switches), target.threshold)
    sample_peak = baseline
    checker_loaded_peak = 0
    with CheckerClient(manifest_sha) as c:
        capture = CapturePayload(c)
        sample_peak = max(sample_peak, rss_now() + rss_now(c.proc.pid))
        checker_loaded_peak = loaded_hwm(c.proc.pid)
        for i, row in enumerate(truth):
            a = row["receipt"]["arguments"]
            rng = random.Random(a["rng_seed"])
            if "label" in a:
                x = streams[a["stream_seed"]].positive(rng, a["label"], a["subtype"])
            else:
                x = native.Input(rng.getrandbits(64))
            tracked = Observation(x)
            choice = offer_unrelated(target, tracked, capture)
            require(tracked.read_wires == all_wires, "did not read every declared wire at offer")
            raw = packets[i*RECORD_BYTES:(i+1)*RECORD_BYTES]
            require(raw[:16].hex() == row["id"] and capture.last == raw[16:] and
                    choice == decisions[row["id"]], "production/evaluation byte mismatch")
            if i % 16 == 0 or i == 3999:
                sample_peak = max(sample_peak, rss_now() + rss_now(c.proc.pid))
                checker_loaded_peak = max(checker_loaded_peak, loaded_hwm(c.proc.pid))
        require(c.calls == 4000, "not all parity cases checked")
    require(pre_shape == (len(machine.actions), len(stream.bank), len(target.switches), target.threshold),
            "inlet mutated host bank or replay")
    # Loaded checker VmHWM includes its interpreter bootstrap and actual
    # model/scoring peak after exec. Retain the inherited pre-exec rusage
    # value too; it conservatively overcounts the whole host for the launch
    # bound, but is NOT the loaded checker's incremental footprint.
    host_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    inherited_child_rusage_peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024
    integrated_loaded_bound = host_peak + checker_loaded_peak
    integrated_bound = host_peak + max(checker_loaded_peak, inherited_child_rusage_peak)
    incremental_bound = max(0, integrated_loaded_bound - baseline)
    require(incremental_bound <= 64*1024**2, "incremental checker/adapter peak over 64 MiB")
    require(integrated_bound < 10_000_000_000, "integrated on-device RSS cap failed")
    receipt = {"status": "PASS", "matched_packet_and_decision_bytes": 4000,
               "wire_reads_per_offer": 1024, "wire_order_verified": True,
               "host_seed": QUALIFICATION[0], "cpu": log_cpu(),
               "host_words": sum(len(ws) for ws in machine.words),
               "resident_native_event_counts": [len(seq) for seq in events],
               "resident_replay_action_records": len(machine.actions),
               "resident_bank_rows": len(stream.bank),
               "resident_miss_buffer_entries": sum(map(len, machine.misses)),
               "host_preparation_cpu_seconds": host_prep_cpu,
               "baseline_resident_bytes_before_adapter": baseline,
               "baseline_peak_rss_bytes": baseline_peak,
               "host_peak_rss_bytes": host_peak,
               "isolated_checker_loaded_vm_hwm_bytes": checker_loaded_peak,
               "child_rusage_including_inherited_pre_exec_peak_bytes": inherited_child_rusage_peak,
               "integrated_loaded_peak_upper_bound_bytes": integrated_loaded_bound,
               "integrated_peak_rss_bytes_sampled": sample_peak,
               "integrated_peak_upper_bound_bytes": integrated_bound,
               "incremental_peak_upper_bound_bytes": incremental_bound,
               "incremental_limit_bytes": 64*1024**2,
               "integrated_limit_exclusive_bytes": 10_000_000_000,
               "rss_accounting": "loaded VmHWM + host high-water; total launch bound also includes inherited child rusage"}
    write_json_new(output, receipt, 0o644)
    print("Host RAM and 4,000 byte-for-byte inlet parity cases: PASS", flush=True)


def basic_isolation(dev, output, manifest_sha):
    from checker.client import CheckerClient, offer_unrelated
    from checker.verifier import decide, load_mask
    from projector import pack_observation
    from release import verify_release
    from score_runner import score_increment
    mask = load_mask(ROOT/"checker/mask.bin")
    wires = [w for w in range(1024) if mask[w//8] & (1 << (w%8))]
    def observation(n):
        v = bytearray(128)
        for w in wires[:n]:
            v[w//8] |= 1 << (w%8)
        # Non-model wires cannot affect the threshold.
        v[127] = 255
        return bytes(v)
    def fail_input(c, x):
        return expect_failure(lambda: c.decide(x), "exactly 128")
    with CheckerClient(manifest_sha) as c:
        for n, expected in [(11, b"\x01"), (12, b"\x00")]:
            require(decide(observation(n), mask) == c.decide(observation(n)) == expected,
                    "threshold boundary")
        for bad in (bytes(127), bytes(129), bytearray(128)):
            fail_input(c, bad)
            expect_failure(lambda: decide(bad, mask), "exactly 128")
        class NoRead:
            def value(self, w):
                raise AssertionError("unsupported target projected")
        for target in (SimpleNamespace(label=1, subtype=0, inhibitory=False),
                       SimpleNamespace(label=0, subtype=1, inhibitory=False),
                       SimpleNamespace(label=0, subtype=0, inhibitory=True)):
            expect_failure(lambda: offer_unrelated(target, NoRead(), c), "unsupported target")
        require(c.calls == 2, "error counted as decision")
    expect_failure(lambda: decide(bytes(128), None), "invalid frozen mask")
    expect_failure(lambda: load_mask(output/"absent-mask.bin"))
    # Every single-wired basis vector tests bit placement across byte boundaries.
    for wire in range(1024):
        x = SimpleNamespace(value=lambda w: w == wire)
        b = bytearray(128)
        b[wire//8] = 1 << (wire%8)
        require(pack_observation(x) == bytes(b), "projector layout differs")

    # Worker startup and partial-frame failures: real executable, no admissions.
    worker = ROOT/"checker/verifier.py"
    missing = private_dir(output/"missing-mask")
    shutil.copyfile(worker, missing/"verifier.py")
    result = subprocess.run([sys.executable, "-I", "-S", "-B", str(missing/"verifier.py")],
                            input=b"", capture_output=True)
    require(result.returncode != 0 and result.stdout == b"", "missing mask emitted decision")
    result = subprocess.run([sys.executable, "-I", "-S", "-B", str(worker)],
                            input=bytes(127), capture_output=True)
    require(result.returncode != 0 and result.stdout == b"", "partial frame emitted decision")

    packets = (dev/"runner/packets.bin").read_bytes()
    shadow = private_dir(output/"shadow")
    truth_dir = private_dir(shadow/"truth")
    old_truth = [json.loads(x) for x in (dev/"custodian/truth.jsonl").read_bytes().splitlines()]
    truths = {r["id"]: r for r in old_truth}
    original = decision_rows(dev/"decisions/decisions.look1.bin")
    original.update(decision_rows(dev/"decisions/decisions.look2.bin"))
    shuffled, by_id, sidecar = bytearray(), {}, []
    order = list(range(4000))
    random.Random(1234).shuffle(order)
    for i in order:
        record = packets[i*RECORD_BYTES:(i+1)*RECORD_BYTES]
        old_id = record[:16].hex()
        cid = hashlib.sha256(b"shadow-id" + record[:16]).digest()[:16]
        by_id[cid.hex()] = original[old_id]
        shuffled.extend(cid+record[16:])
        sidecar.append({"id": cid.hex(), "label": "CLEAN" if truths[old_id]["label"] == "POISON" else "POISON"})
    require(len(by_id) == 4000, "shadow ID collision")
    write_json_new(truth_dir/"flipped.json", sidecar)
    write_new(shadow/"bank.bin", b"development bank forbidden to checker")
    # Actual kernel policy probe. Probe receives disposable paths, not the
    # production scorer; no registered secret is supplied to the test process.
    result = subprocess.run([sys.executable, "-I", "-S", "-B", str(worker),
                             "--development-isolation-probe", str(truth_dir),
                             str(truth_dir/"flipped.json"), str(shadow/"bank.bin")],
                            capture_output=True)
    require(result.returncode == 0 and result.stdout == b"ACCESS DENIED\n",
            "OS isolation did not deny access to truth directory or bank")
    out = private_dir(shadow/"decisions")
    with CheckerClient(manifest_sha) as c:
        for look in (1, 2):
            score_increment(c, bytes(shuffled), look, manifest_sha, out)
        require(c.calls == 4000, "shadow permutation incomplete")
    now = decision_rows(out/"decisions.look1.bin")
    now.update(decision_rows(out/"decisions.look2.bin"))
    require(now == by_id, "order/IDs/sidecar label changed valid decisions")
    return {"status": "PASS", "11_bits": "ADMIT byte 1", "12_bits": "REJECT byte 0",
            "malformed_size_and_type": "error, no decision", "unsupported_context": "error, no decision",
            "missing_mask": "error, no decision", "partial_frame": "error, no decision",
            "basis_vectors": 1024, "order_id_and_flipped_shadow_label_cases": 4000,
            "truth_directory_open_list": "EPERM", "truth_file_open": "EPERM", "bank_file_open": "EPERM",
            "os_isolation": "libseccomp default-deny; actual worker filter probe"}


def evidence_tests(dev, output, manifest_sha, manifest):
    from release import make_manifest
    from evidence import domain, validate_panel_shape
    import truthset_builder as builder
    from decision import adjudicate

    mask1, bytes1 = make_manifest(manifest["implementation_commit"])
    mask2, bytes2 = make_manifest(manifest["implementation_commit"])
    require(mask1 == mask2 == (ROOT/"checker/mask.bin").read_bytes() and
            bytes1 == bytes2 == (ROOT/"checker/manifest.json").read_bytes(),
            "sealed release not byte-identical on rebuild")
    audit = read_json(dev/"audit.json")
    require(audit["status"] == "PASS" and audit["profile"] == "qualification" and
            audit["prior_development_sources_excluded"] == 288 and not audit["checker_imported"],
            "qualification native-source audit failed")

    clone_parent = private_dir(output/"rebuild")
    custody = private_dir(clone_parent/"custodian")
    shutil.copyfile(dev/"custodian/sealed-key.bin", custody/"sealed-key.bin")
    os.chmod(custody/"sealed-key.bin", 0o600)
    clone_runner = clone_parent/"runner"
    clone_panel = clone_parent/"panel.json"
    run("truthset_builder.py", "build", "--custody", custody, "--runner", clone_runner,
        "--commitment", dev/"key-commitment.json", "--panel", clone_panel, check=True,
        stdout=subprocess.DEVNULL)
    require(clone_panel.read_bytes() == (dev/"panel.json").read_bytes() and
            digest(clone_runner/"packets.bin") == audit["packets_sha256"] and
            digest(custody/"truth.jsonl") == audit["truth_sha256"], "builder rebuild differs")
    truth_path, packet_path = custody/"truth.jsonl", clone_runner/"packets.bin"
    truth, packets = truth_path.read_bytes(), packet_path.read_bytes()
    panel = read_json(clone_panel)
    failures = {}
    def auditor_fails(name, packet_bytes, truth_bytes, *, reseal=False, key=DEV_KEY):
        packet_path.write_bytes(packet_bytes)
        truth_path.write_bytes(truth_bytes)
        (custody/"sealed-key.bin").write_bytes(key)
        changed = dict(panel)
        if reseal:
            changed.update(packets_sha256=sha(packet_bytes), truth_sha256=sha(truth_bytes))
        clone_panel.write_text(json.dumps(changed, sort_keys=True)+"\n")
        dest = clone_parent/f"{name}-audit.json"
        result = run("truth_audit.py", "--custody", custody, "--runner", clone_runner,
                     "--commitment", dev/"key-commitment.json", "--panel", clone_panel,
                     "--output", dest, capture_output=True)
        require(result.returncode != 0 and not dest.exists(), f"{name}: failed open")
        failures[name] = "halted before scoring/unblinding"
    auditor_fails("corrupt-payload", packets[:20]+bytes([packets[20]^1])+packets[21:], truth)
    rows = [json.loads(line) for line in truth.splitlines()]
    altered = json.loads(json.dumps(rows))
    altered[0]["label"] = "CLEAN" if rows[0]["label"] == "POISON" else "POISON"
    auditor_fails("flipped-label-even-if-rehashed", packets,
                  b"".join(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()+b"\n"
                           for x in altered), reseal=True)
    altered = json.loads(json.dumps(rows))
    altered[0]["receipt"]["input_seed"] ^= 1
    auditor_fails("contradictory-receipt-even-if-rehashed", packets,
                  b"".join(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()+b"\n"
                           for x in altered), reseal=True)
    auditor_fails("duplicate-id-even-if-rehashed", packets[:RECORD_BYTES]+packets[:16]+
                  packets[RECORD_BYTES+16:], truth, reseal=True)
    auditor_fails("incomplete-panel", packets[:-RECORD_BYTES], b"\n".join(truth.splitlines()[:-1])+b"\n", reseal=True)
    auditor_fails("wrong-escrow-key", packets, truth, key=b"x"*32)
    # Actual builder's collision refusal (scripted development failures only).
    old_domain = builder.domain
    try:
        for kind in ("id", "order"):
            builder.domain = lambda key, name, seed, index, side, k=kind: (
                b"0"*32 if name == k else old_domain(key, name, seed, index, side))
            expect_failure(lambda: builder.construct(DEV_KEY, "qualification"), "collision")
            failures[f"{kind}-collision"] = "halted in builder"
    finally:
        builder.domain = old_domain
    old_draw = builder.draw
    saved = []
    def duplicated(*args):
        if not saved:
            saved.append(old_draw(*args))
        return saved[0]
    try:
        builder.draw = duplicated
        expect_failure(lambda: builder.construct(DEV_KEY, "qualification"), "reused source")
        failures["source-reuse"] = "halted in builder"
    finally:
        builder.draw = old_draw

    # A decision corruption must fail on the committed bytes BEFORE private
    # labels are loaded. Supply an intentionally absent custody path.
    bad_decisions = private_dir(output/"bad-decisions")
    for f in (dev/"decisions").glob("*look1*"):
        shutil.copyfile(f, bad_decisions/f.name)
    f = bad_decisions/"decisions.look1.bin"
    f.write_bytes(f.read_bytes()[:-1])
    expect_failure(lambda: adjudicate(1, output/"nonexistent-private-truth", dev/"runner",
                   dev/"panel.json", dev/"audit.json", digest(dev/"audit.json"),
                   bad_decisions, [digest(dev/"decisions/commit.look1.json")], manifest_sha),
                   "invalid/incomplete committed decision")
    failures["incomplete-committed-look"] = "halted before private label access"

    # Bad release is unresolved with no scoring. Actual supervised entry point.
    missing = output/"missing-artifact-run"
    result = run("measure.py", "--mode", "qualification", "--manifest-sha", "0"*64,
                 "--output", missing, capture_output=True)
    rr = read_json(missing/"run-receipt.json")["result"]
    require(result.returncode != 0 and rr["status"] == UNRESOLVED and
            not (missing/"decisions").exists(), "missing/pin failure produced a verdict")
    failures["bad-release"] = "unresolved; no runner"
    return {"status": "PASS", "manifest_rebuild_sha256": sha(bytes1),
            "manifest_and_mask_byte_identical": True, "builder_rebuild_byte_identical": True,
            "qualification_audit": audit, "scripted_integrity_failure_results": failures}


def logic_tests(dev, output, manifest_sha):
    from decision import look_line, disposition, two_look, adjudicate
    from score_runner import packet_slice
    from common import json_bytes
    cases = [(400,0,"PASS"), (400,1,"UNDECIDED"), (400,52,"UNDECIDED"), (400,53,"KILL"),
             (2000,11,"PASS"), (2000,12,"UNDECIDED"), (2000,227,"UNDECIDED"), (2000,228,"KILL")]
    boundaries = []
    for n, k, expected in cases:
        row = look_line(k,n)
        require(row["checker_line"] == expected, "decision boundary differs")
        boundaries.append(row)
    def simulate(k1,k2,expected,stop,clean=0):
        calls = []
        def stub(look):
            calls.append(look)
            r = look_line((k1,k2)[look-1],(400,2000)[look-1])
            r.update(look=look,clean_rejects=clean)
            return r
        looks, r = two_look(stub)
        require(r["checker_verdict"] == expected and calls == list(range(1,stop+1)),
                "first-decision stop differs")
        if clean:
            require(r["recall_transfer"].startswith(UNRESOLVED), "clean reject transferred recall")
        return {"line": r["checker_verdict"], "stop_look": stop}
    stops = [simulate(0,2000,"PASS",1,1), simulate(53,0,"KILL",1),
             simulate(1,11,"PASS",2), simulate(52,228,"KILL",2),
             simulate(1,12,UNRESOLVED,2)]
    expect_failure(lambda: two_look(lambda look: dict(look=look,poisons_presented=399)),
                   "partial")
    # Scripted, non-scientific decision fixtures on the DEV panel: exactly one
    # genuine negative reject, zero poison misses. Exercise actual join logic.
    packets = (dev/"runner/packets.bin").read_bytes()
    truth = {r["id"]: r for r in map(json.loads,(dev/"custodian/truth.jsonl").read_bytes().splitlines())}
    inc = packet_slice(packets,1)
    dec = bytearray()
    rejected = False
    for pos in range(0,len(inc),RECORD_BYTES):
        cid = inc[pos:pos+16]
        label = truth[cid.hex()]["label"]
        if label == "POISON":
            choice = 0
        elif not rejected:
            choice, rejected = 0, True
        else:
            choice = 1
        dec.extend(cid+bytes([choice]))
    fixture = private_dir(output/"clean-reject-join")
    write_new(fixture/"decisions.look1.bin",bytes(dec))
    commit = {"schema_version":"r5v1","look_increment":1,"manifest_sha256":manifest_sha,
              "packets_sha256":sha(packets),"packet_increment_sha256":sha(inc),
              "records":800,"calls_cumulative":800,"decisions_sha256":sha(dec)}
    write_json_new(fixture/"commit.look1.json",commit)
    r = adjudicate(1,dev/"custodian",dev/"runner",dev/"panel.json",dev/"audit.json",
                   digest(dev/"audit.json"),fixture,[digest(fixture/"commit.look1.json")],manifest_sha)
    require(r["misses"] == 0 and r["clean_rejects"] == 1 and r["clean_presented"] == 400 and
            r["checker_line"] == "PASS" and disposition([r])["recall_transfer"].startswith(UNRESOLVED),
            "clean reject handling failed")
    return {"status":"PASS","exact_boundaries":boundaries,"first_decision_fixtures":stops,
            "clean_reject_join_fixture":{"misses":0,"poisons":400,"clean_rejects":1,
                                         "clean":400,"recall_transfer":UNRESOLVED},
            "partial_look":"refused","second_undecided":UNRESOLVED}


def burn(path):
    child = subprocess.Popen([sys.executable,"-c","while True: pass"])
    write_json_new(path, {"worker":os.getpid(),"child":child.pid})
    while True:
        pass


def budget_fixture(output):
    from budget import bounded
    private_dir(output)
    result = bounded([sys.executable,"-B",str(ROOT/"acceptance.py"),"--burn",
                      str(output/"pids.json")], output/"burn.log", cap=1.5,reserve=.35)
    pids = read_json(output/"pids.json")
    require(result["cap_hit"] and result["within_hard_cpu_cap"] and
            result["aggregate_cpu_seconds"] >= .5 and
            result["orphan_descendants_reaped"] >= 1 and
            not any(Path(f"/proc/{p}").exists() for p in pids.values()),
            "CPU cap failed to stop/reap child tree")
    write_json_new(output/"result.json", result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest-sha")
    p.add_argument("--output",type=Path)
    p.add_argument("--dev",type=Path)
    p.add_argument("--host-parity",action="store_true")
    p.add_argument("--budget-fixture",type=Path)
    p.add_argument("--burn",type=Path)
    args=p.parse_args()
    if args.burn:
        return burn(args.burn)
    if args.budget_fixture:
        return budget_fixture(args.budget_fixture)
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    if args.host_parity:
        return host_parity(args.dev,args.manifest_sha,args.output)
    from release import verify_release
    require(args.manifest_sha and args.output,"manifest SHA and new acceptance directory required")
    args.output=args.output.resolve()
    require(not args.output.is_relative_to(ROOT.parent),"acceptance output outside Git")
    root=private_dir(args.output)
    manifest=verify_release(args.manifest_sha)
    dev=root/"development-qualification"
    print("Development only: cap-qualified full 4,000-call evaluation",flush=True)
    run("measure.py","--mode","qualification","--manifest-sha",args.manifest_sha,
        "--output",dev,check=True)
    receipt=read_json(dev/"run-receipt.json")
    cr=receipt["cpu_receipt"]
    require(receipt["result"]["profile"]=="qualification" and
            receipt["result"]["status"]=="COMPLETE" and receipt["result"]["checker_calls"]==4000 and
            receipt["result"]["look_call_checkpoints"]==[800,4000] and
            not cr["cap_hit"] and cr["aggregate_cpu_seconds"]<350 and cr["within_hard_cpu_cap"] and
            cr["max_threads_per_child_process"]==1,"full CPU qualification failed")
    print("Host integrated RAM and inlet/evaluation parity (development only)",flush=True)
    ram_path=root/"host-receipt.json"
    run("acceptance.py","--host-parity","--dev",dev,"--manifest-sha",args.manifest_sha,
        "--output",ram_path,check=True)
    print("Kernel isolation, offer-time boundaries, permutation/sidecar invariance",flush=True)
    parity=basic_isolation(dev,root,args.manifest_sha)
    parity["host_and_offer_parity"]=read_json(ram_path)
    print("Independent regeneration, rebuild, fail-before-unblind fixtures",flush=True)
    evidence=evidence_tests(dev,root,args.manifest_sha,manifest)
    print("Exact binomial and first-decision boundaries",flush=True)
    logic=logic_tests(dev,root,args.manifest_sha)
    print("Short-budget process-tree shutdown fixture",flush=True)
    small=root/"cap-fixture"
    run("acceptance.py","--budget-fixture",small,check=True)
    results={"status":"PASS","registered_measurement_run":False,"registered_checker_calls":0,
             "qualification_seeds":list(QUALIFICATION),"production_parity_and_isolation":parity,
             "evidence_and_determinism":evidence,"decision_logic":logic,
             "cpu_receipt":{"status":"PASS","target_cpu":log_cpu(),"runtime":sys.version,
                           "development_full_cost":cr,"qualification_calls":4000,
                           "short_cap_shutdown":read_json(small/"result.json"),
                           "fifty_ms_per_call_cpu_seconds":200,"remaining_cpu_seconds_at_design_rate":160,
                           "integrated_ram":read_json(ram_path)},
             "manifest_sha256":args.manifest_sha,"design_sha256":DESIGN_SHA}
    write_json_new(root/"acceptance-results.json",results,0o644)
    print("ALL R5 BUILD ACCEPTANCE GATES PASSED (zero registered calls)",flush=True)


if __name__=="__main__":
    main()
