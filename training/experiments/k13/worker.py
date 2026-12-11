"""Registered workers. All are invoked sequentially in fresh cgroup leaves."""
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from . import config as c, data, engine as e
from .resources import ChargedTimer, Watch, write_json, timing_gate

torch = e.torch


def read_json(path):
    return json.loads(Path(path).read_text())


def environment_receipt():
    info = Path("/proc/cpuinfo").read_text()
    model = next((line.split(":", 1)[1].strip() for line in info.splitlines()
                  if line.startswith("model name")), platform.processor())
    root = c.HERE.parent.parent
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    return {"cpu_model": model, "CPU_affinity": sorted(os.sched_getaffinity(0)),
            "python": sys.version.split()[0], "platform": platform.platform(),
            "torch": torch.__version__, "torch_git": torch.version.git_version,
            "torch_build": torch.__config__.show(), "numpy": e.np.__version__,
            "torch_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "device": "cpu", "GPU_runs": 0, "software_commit": commit,
            "pinned_model_trainer": c.K1, "manifest_sha256": c.MANIFEST_SHA}


def load_corpus():
    data.verify_reference()
    return data.verified_data()


def _step_watch(watch, info, seconds, *, tied_fraction=None, echo=False, **extra):
    return watch.log("update", step=info["step"], loss=info["loss"], bpb=info["bpb"],
                     seconds=seconds, flips_total=info["flips_total"], tied_fraction=tied_fraction,
                     echo=echo, examples=info["examples"], supervised_targets=info["supervised_targets"],
                     proposed=info["proposed"], vetoed=info["vetoed"], committed=info["committed"],
                     unpacked_payload_bytes=info["unpacked_payload_bytes"],
                     decision_tensor_bytes=info["decision_tensor_bytes"], **extra)


def _probe_watch(watch, engine, panels, *, tied_fraction=None, retention=None, **extra):
    metrics = {r: e.summarize_panel(p) for r, p in panels.items()}
    watch.log("probe", step=engine.bi.step_n, bpb={r: p["bpb"] for r, p in panels.items()},
              flips_total=engine.bi.total_flip_count, tied_fraction=tied_fraction,
              panel_metrics=metrics, retention=retention, echo=True, **extra)
    return metrics


def save_checkpoint(engine, path):
    # Synchronous write of live state; no training occurs during serialization.
    torch.save(engine.state(), path)


def load_checkpoint(seed, path, expected_digest):
    engine = e.Engine(seed)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    engine.restore(saved, clone=False)
    del saved
    data.require(engine.digest() == expected_digest, "A/N checkpoint fork or install mismatch")
    return engine


def switches_raw(engine):
    return b"".join(e.packed(s) for s in engine.bi.state)


def load_switches(engine, path, expected_hash):
    raw = Path(path).read_bytes()
    data.require(data.sha(raw) == expected_hash and len(raw) == c.MASK_BYTES,
                 "A400 switch file mismatch")
    arrays, cursor = [], 0
    for s in engine.bi.state:
        n = (s.numel()+7)//8
        arrays.append(e.unpack(raw[cursor:cursor+n], tuple(s.shape)).astype(e.np.uint8))
        cursor += n
    data.require(cursor == len(raw), "switch file matrix shape mismatch")
    return arrays


def run_a(seed, root):
    root = Path(root)
    dest = root / str(seed)
    dest.mkdir(exist_ok=True)
    corpus = load_corpus()
    engine = e.Engine(seed)
    watch = Watch(root/"watch.jsonl", scope="A_shared", seed=seed, arm="A")
    environment = environment_receipt()
    write_json(dest/"environment.json", environment)
    init_alloc = engine.allocation_receipt()
    init = e.probe(engine, corpus, ("A",))
    init_metrics = _probe_watch(watch, engine, init, stage="init")
    bank_timer = ChargedTimer()
    with bank_timer.measure("A_bank_allocate"):
        bank = data.Reservoir(seed)
    batch_records, a384, a384_metrics = [], None, None
    for step in range(1, c.A_STEPS+1):
        t = time.monotonic()
        starts, raw = engine.next_batch(corpus, "A")
        info = engine.update(raw)
        seconds = time.monotonic()-t
        with bank_timer.measure("A_bank_insert"):
            bank.add(raw)
        data.require(info["step"] == step and info["examples"] == c.BATCH, "A clock/batch")
        row = {"step": step, "starts_sha256": data.hash_starts(starts), "payload_sha256": data.sha(raw)}
        batch_records.append(row)
        _step_watch(watch, info, seconds, stage="A", batch=row, echo=(step == 1 or step % 64 == 0))
        if step == 384:
            a384 = e.probe(engine, corpus, ("A",))
            a384_metrics = _probe_watch(watch, engine, a384, stage="A384")
    with bank_timer.measure("A_bank_freeze"):
        bank.freeze(c.A_STEPS*c.BATCH)
        (dest/"replay.bin").write_bytes(bank.raw)
    boundary = e.probe(engine, corpus)
    boundary_metrics = _probe_watch(watch, engine, boundary, stage="A400")
    acquired = e.acquired_ids(init["A"]["correct"], a384["A"]["correct"], boundary["A"]["correct"])
    boundary_hash = engine.digest()
    save_checkpoint(engine, dest/"A400.pt")
    switch_bytes = switches_raw(engine)
    data.require(len(switch_bytes) == c.MASK_BYTES, "A400 switch inventory")
    (dest/"A400-switches.bin").write_bytes(switch_bytes)
    panel_starts = corpus.panel_starts("A")
    report = {"seed": seed, "environment": environment, "source": corpus.receipt,
              "A_updates": c.A_STEPS, "A_examples": c.A_STEPS*c.BATCH, "A_batches": batch_records,
              "boundary_digest": boundary_hash, "A_switch_sha256": data.sha(switch_bytes),
              "init": init_metrics, "A384": a384_metrics, "A400": boundary_metrics,
              "A_correctness_bits": {"init":e.packed(init["A"]["correct"]).hex(),
                  "A384":e.packed(a384["A"]["correct"]).hex(), "A400":e.packed(boundary["A"]["correct"]).hex()},
              "acquired_ids": acquired, "acquired_offsets": [panel_starts[i] for i in acquired],
              "acquired_count": len(acquired),
              "bank": bank.receipt(), "R_preparation_during_A": bank_timer.receipt(),
              "allocation_init": init_alloc, "allocation_A400": engine.allocation_receipt(),
              "flips_total": engine.bi.total_flip_count,
              "baseline_ram_bytes": watch.baseline, "peak_observed_bytes": watch.peak()}
    write_json(dest/"A.json", report)
    watch.log("boundary", step=c.A_STEPS, bpb={r: p["bpb"] for r, p in boundary.items()},
              flips_total=engine.bi.total_flip_count, acquired_count=len(acquired),
              bank=report["bank"], boundary_digest=boundary_hash, echo=True)


def run_b(seed, arm, root):
    root, dest = Path(root), Path(root)/str(seed)
    boundary = read_json(dest/"A.json")
    corpus = load_corpus()
    data.require(corpus.receipt["AB_sha256"] == boundary["source"]["AB_sha256"] and
                 corpus.receipt["panel_hashes"] == boundary["source"]["panel_hashes"], "fork source")
    corpus.restrict_B_stage()
    engine = load_checkpoint(seed, dest/"A400.pt", boundary["boundary_digest"])
    data.require(engine.bi.step_n == c.A_STEPS, "boundary schedule index")
    fork_digest = engine.digest()
    watch = Watch(root/"watch.jsonl", scope="B_arm", seed=seed, arm=arm)
    timer = ChargedTimer()
    policy, bank, mechanism = e.prepare_mechanism(engine, arm, seed, timer,
                                                   bank_path=dest/"replay.bin",
                                                   bank_receipt=boundary["bank"])
    tied = mechanism.get("tied_fraction")
    if arm == "R":
        for name, row in boundary["R_preparation_during_A"]["segments"].items():
            timer.add(name, row["wall_seconds"], row["cpu_seconds"], row["calls"])
    if policy is not None:
        (dest/f"{arm}-mask.bin").write_bytes(b"".join(policy.masks))
    # Durable proof the isolated L product path began (for incomplete-arm receipts).
    write_json(dest/f"{arm}-prepared.json", {"fork_digest": fork_digest,
               "baseline_ram_bytes": watch.baseline, "mechanism": mechanism,
               "charged": timer.receipt()})
    watch.log("boundary_prepare", step=c.A_STEPS, flips_total=engine.bi.total_flip_count,
              tied_fraction=tied, charged=timer.receipt(), mechanism=mechanism, echo=True)
    acq = boundary["acquired_ids"]
    batches, endpoints, totals = [], {}, {"proposed": 0, "vetoed": 0, "committed": 0}
    examples = 0
    for h in range(1, c.B_STEPS+1):
        t = time.monotonic()
        with timer.measure("B_updates"):
            starts, ordinary = engine.next_batch(corpus, "B")
            slots = []
            payload = ordinary
            if bank is not None:
                extra, slots, _ = bank.draw()
                payload += extra
            info = engine.update(payload, policy=policy)
        seconds = time.monotonic()-t
        data.require(info["step"] == c.A_STEPS+h and
                     info["examples"] == c.BATCH+(c.REPLAY_DRAW if arm == "R" else 0),
                     "B clock/example mismatch")
        row = {"B_update": h, "starts_sha256": data.hash_starts(starts),
               "ordinary_sha256": data.sha(ordinary), "batch_sha256": data.sha(payload),
               "replay_slots": slots}
        batches.append(row)
        examples += info["examples"]
        for k in totals:
            totals[k] += info[k]
        _step_watch(watch, info, seconds, tied_fraction=tied, stage="B", B_update=h, batch=row,
                    echo=(h == 1 or h % 64 == 0))
        if h in c.HORIZONS:
            readings = e.probe(engine, corpus)
            retained = e.retention(acq, readings["A"]["correct"])
            metrics = _probe_watch(watch, engine, readings, tied_fraction=tied,
                                   retention=retained, B_update=h)
            digest = engine.digest()
            row = {"B_update": h, "metrics": metrics, "cohort": retained, "full_state_digest": digest,
                   "A_correctness_bits": e.packed(readings["A"]["correct"]).hex()}
            if arm == "N":
                row["loss_ids"] = e.natural_losses(acq, readings["A"]["correct"])
            endpoints[str(h)] = row
            # Use the same checkpoint serialization path in every arm. Only N
            # files survive until the separate, uncharged diagnostic worker.
            path = dest/f"{arm}-{h}.pt"
            save_checkpoint(engine, path)
            if arm != "N":
                path.unlink()
    if bank is not None:
        data.require(bank.draw_count == c.B_STEPS*c.REPLAY_DRAW and
                     bank.receipt()["raw_sha256"] == boundary["bank"]["raw_sha256"],
                     "replay storage or draws changed")
        mechanism["final_bank"] = bank.receipt()
    final_raw = switches_raw(engine)
    (dest/f"{arm}-final-switches.bin").write_bytes(final_raw)
    report = {"seed": seed, "arm": arm, "fork_digest": fork_digest, "B_updates": c.B_STEPS,
              "B_examples": examples, "ordinary_B_examples": c.B_STEPS*c.BATCH,
              "extra_A_examples": examples-c.B_STEPS*c.BATCH, "B_batches": batches,
              "horizons": endpoints, "mechanism": mechanism, "charged_B": timer.receipt(),
              "schedule_tick": engine.bi.step_n, "flips_total": engine.bi.total_flip_count,
              "B_flip_counts": totals, "final_switch_sha256": data.sha(final_raw),
              "allocation_final": engine.allocation_receipt(), "baseline_ram_bytes": watch.baseline,
              "peak_observed_bytes": watch.peak(), "source_manifest_sha256": corpus.receipt["manifest_sha256"],
              "A_train_stream_released": corpus.a_heldout_only}
    write_json(dest/f"{arm}.json", report)
    final = endpoints[str(c.B_STEPS)]
    watch.log("arm_complete", step=c.TOTAL_STEPS,
              bpb={r:p["bpb"] for r,p in final["metrics"].items()}, flips_total=report["flips_total"],
              tied_fraction=tied, B_updates=c.B_STEPS, B_examples=examples, charged=report["charged_B"],
              flip_counts=totals, echo=True)


def run_diagnostic(seed, root):
    root, dest = Path(root), Path(root)/str(seed)
    corpus = load_corpus()
    corpus.restrict_B_stage()
    boundary, ordinary = read_json(dest/"A.json"), read_json(dest/"N.json")
    watch = Watch(root/"watch.jsonl", scope="diagnostic_research_only", seed=seed, arm="N-hybrids")
    out = {}
    for h in c.HORIZONS:
        row = ordinary["horizons"][str(h)]
        path = dest/f"N-{h}.pt"
        engine = load_checkpoint(seed, path, row["full_state_digest"])
        a_bits = load_switches(engine, dest/"A400-switches.bin", boundary["A_switch_sha256"])
        result = e.diagnostic_pair(engine, a_bits, corpus, row["loss_ids"], h)
        out[str(h)] = result
        write_json(dest/"diagnostics.partial.json", out)
        watch.log("hybrid_probe", step=c.A_STEPS+h, flips_total=engine.bi.total_flip_count,
                  bpb={k:result[k]["bpb"] for k in ("true","sham")}, B_update=h,
                  loss_count=result["losses"], true_recovery=result["true"]["recovery"],
                  sham_recovery=result["sham"]["recovery"], echo=True)
        del engine, a_bits
        path.unlink()
    write_json(dest/"diagnostics.json", out)


def _timed(fn):
    w, p = time.monotonic(), time.process_time()
    value = fn()
    return value, {"wall_seconds": time.monotonic()-w, "cpu_seconds": time.process_time()-p}


def projection(components, incurred):
    """Explicit work counts; a complete N horizon includes both hybrid copies.

    Count A-init/A384 (one panel) as full two-panel probes conservatively.
    Include both worst-case 8,192-loss hybrid reads at each N horizon.
    """
    counts = {"A_updates": 8*c.A_STEPS,
              **{f"{arm}_updates": 8*c.B_STEPS for arm in c.ARMS},
              "full_AB_probes": 8*(3+4*len(c.HORIZONS)),
              "diagnostic_pairs_worst_case": 8*len(c.HORIZONS),
              "checkpoint_writes": 8*(1+4*len(c.HORIZONS)),
              "checkpoint_restores": 8*(4+len(c.HORIZONS)),
              "A_engine_init": 8, "R_A_bank": 8, "L_boundary": 8, "H_boundary": 8,
              "N_boundary": 8, "R_boundary": 8, "source_verify": 8*6,
              "worker_startup": 8*6,
              "watch_update_io": 8*(c.A_STEPS+4*c.B_STEPS)}
    data.require(set(counts) == set(components), "projection component coverage")
    sums = {}
    for name, count in counts.items():
        sums[name] = {"count": count, **{k: components[name][k]*count
                                        for k in ("cpu_seconds", "wall_seconds")}}
    # Measured startup, hashing/checkpoints, bank and worst-case diagnostic
    # are explicit. A 10% reserve covers remaining receipts, scheduling & I/O.
    totals = {k: incurred[k] + 1.1*sum(r[k] for r in sums.values())
              for k in ("cpu_seconds", "wall_seconds")}
    return {"components": sums, "incurred": incurred, "remaining_contingency_factor": 1.1,
            "projected_cpu_seconds": totals["cpu_seconds"],
            "projected_wall_seconds": totals["wall_seconds"],
            "projected_CPU_hours": totals["cpu_seconds"]/3600,
            "projected_wall_hours": totals["wall_seconds"]/3600,
            "gate": timing_gate(totals["cpu_seconds"], totals["wall_seconds"])}


def benchmark(root, *, startup, prior_cpu=0., prior_wall=0., start_wall=None):
    """Ten real registered-shape updates and one full N-horizon probe; discard state.

    Never run the 400/512 schedule here. Two A steps, then two B steps from the
    same disposable A2 snapshot in each arm. Benchmark bank insertion on the
    full tape (no extra optimizer updates), and time worst-case hybrid probes.
    """
    import tempfile

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    e.setup_cpu()
    env = environment_receipt()
    print("K13 CPU TIMING BENCHMARK (10 updates only; no scientific result)", flush=True)
    print("IDENTITY", json.dumps({k:v for k,v in env.items() if k != "torch_build"}, sort_keys=True), flush=True)
    print("TORCH BUILD\n" + env["torch_build"], flush=True)
    corpus, load_time = _timed(load_corpus)
    print("PINS", json.dumps({k: corpus.receipt[k] for k in
                             ("manifest_sha256","archive_sha256","AB_sha256","roles","panel_hashes")},
                            sort_keys=True), flush=True)
    write_json(root/"benchmark-source.json", corpus.receipt)
    engine, init_time = _timed(lambda: e.Engine(c.SEEDS[0]))
    samples = {key:[] for key in ("A", *c.ARMS)}
    components = {"source_verify": load_time, "A_engine_init": init_time, "worker_startup": startup}
    io_samples, updates = [], []
    benchmark_step = 0
    overall_watch = Watch(root/"watch.jsonl", scope="timing_benchmark", seed=c.SEEDS[0], arm=None)
    l_tied = None

    def update_one(tr, arm, phase, watch, *, policy=None, bank=None, tied=None):
        nonlocal benchmark_step
        def step():
            starts, ordinary = tr.next_batch(corpus, "A" if phase=="A" else "B")
            extra = b"" if bank is None else bank.draw()[0]
            info = tr.update(ordinary+extra, policy=policy)
            return info, data.hash_starts(starts), data.sha(ordinary)
        result, elapsed = _timed(step)
        info, start_hash, ordinary_hash = result
        benchmark_step += 1
        samples[arm].append(elapsed)
        _, io = _timed(lambda:_step_watch(watch, info, elapsed["wall_seconds"], echo=True,
                        tied_fraction=tied, benchmark_update=benchmark_step, stage=phase,
                        ordinary_sha256=ordinary_hash, starts_sha256=start_hash))
        io_samples.append(io)
        updates.append({"benchmark_update": benchmark_step, "arm": arm, **info, **elapsed})

    watch = Watch(root/"watch.jsonl", scope="timing_benchmark", seed=c.SEEDS[0], arm="A")
    for _ in range(2):
        update_one(engine, "A", "A", watch)

    with tempfile.TemporaryDirectory(prefix="k13-benchmark-", dir=root) as td:
        td = Path(td)
        snapshot, boundary_hash = engine.snapshot(), engine.digest()
        a_bits = engine.switch_arrays()  # A2 disposable reference, never A400.
        _, components["checkpoint_writes"] = _timed(lambda:save_checkpoint(engine, td/"A2.pt"))
        clone, components["checkpoint_restores"] = _timed(
            lambda:load_checkpoint(c.SEEDS[0], td/"A2.pt", boundary_hash))
        del clone

        def make_bank():
            # Representative full reservoir preparation, not an A training run.
            bank = data.Reservoir(c.SEEDS[0])
            rng = data.tape(c.SEEDS[0], "A")
            for _ in range(c.A_STEPS):
                bank.add(corpus.batch("A", data.draw_starts(rng)))
            bank.freeze(c.A_STEPS*c.BATCH)
            (td/"bank.bin").write_bytes(bank.raw)
            return bank.receipt()
        bank_receipt, components["R_A_bank"] = _timed(make_bank)
        corpus.restrict_B_stage()
        for arm in c.ARMS:
            engine.restore(snapshot)
            timer = ChargedTimer()
            watch = Watch(root/"watch.jsonl", scope="timing_benchmark", seed=c.SEEDS[0], arm=arm)
            policy, bank, rec = e.prepare_mechanism(engine, arm, c.SEEDS[0], timer,
                                                     bank_path=td/"bank.bin", bank_receipt=bank_receipt)
            charge = timer.receipt()
            if arm == "L":
                l_tied = rec["tied_fraction"]
            components[f"{arm}_boundary"] = {k:charge[k] for k in ("wall_seconds","cpu_seconds")}
            watch.log("boundary_prepare", step=engine.bi.step_n, flips_total=engine.bi.total_flip_count,
                      tied_fraction=rec.get("tied_fraction"), echo=True,
                      charged=charge, packed_mask_bytes=rec.get("packed_bytes"))
            for _ in range(2):
                update_one(engine, arm, "B", watch, policy=policy, bank=bank, tied=rec.get("tied_fraction"))
            if arm == "N":
                ordinary_snapshot = engine.snapshot()
            del policy, bank
        # One full ordinary N horizon probe (A/B) plus its two worst-case
        # diagnostic hybrid reads; all are read-only and no result is retained
        # as an experimental observation.
        engine.restore(ordinary_snapshot)
        probe_watch = Watch(root/"watch.jsonl", scope="timing_benchmark", seed=c.SEEDS[0], arm="N-probe")
        scored, components["full_AB_probes"] = _timed(lambda:e.probe(engine, corpus))
        # These are timing-fixture scores at A2/B2, never inference at B512.
        probe_watch.log("full_probe",step=engine.bi.step_n,
                        bpb={r:v["bpb"] for r,v in scored.items()},
                        flips_total=engine.bi.total_flip_count,echo=True,
                        finite=all(v["log_probabilities_finite"] for v in scored.values()),
                        probe_timing=components["full_AB_probes"])
        diagnostic, components["diagnostic_pairs_worst_case"] = _timed(
            lambda:e.diagnostic_pair(engine, a_bits, corpus, list(range(c.PANEL_SIZE)), c.HORIZONS[0]))
        probe_watch.log("worst_case_hybrid_probe",step=engine.bi.step_n,
                        flips_total=engine.bi.total_flip_count,echo=True,
                        loss_ids_are_timing_fixture_only=True,loss_count=c.PANEL_SIZE,
                        finite=all(diagnostic[k]["log_probabilities_finite"] for k in ("true","sham")),
                        probe_timing=components["diagnostic_pairs_worst_case"])
        del scored,diagnostic
        data.require(benchmark_step == 10, "benchmark must run exactly 10 updates")

    for arm, values in samples.items():
        components[f"{arm}_updates"] = {k:max(row[k] for row in values)
                                        for k in ("wall_seconds","cpu_seconds")}
    components["watch_update_io"] = {k:max(row[k] for row in io_samples)
                                     for k in ("wall_seconds","cpu_seconds")}
    # Include all CPU spent in tests/earlier I/O and this benchmark, not only
    # the extrapolated future work. Supervisor passes cumulative preflight.
    incurred = {"cpu_seconds": prior_cpu+time.process_time(),
                "wall_seconds": prior_wall+(time.monotonic()-start_wall if start_wall else
                                          sum(r["wall_seconds"] for r in components.values()))}
    result = projection(components, incurred)
    report = {"status": result["gate"], "full_training_launched": False,
              "kernel_cgroup_accounting": bool(os.environ.get("K13_ACTIVE_CGROUP")),
              "scientific_RAM_gate_evaluated": False,
              "environment": env, "benchmark_updates": updates,
              "benchmark_updates_count": benchmark_step, "probe": "one full N horizon incl. two worst-case hybrids",
              "source": corpus.receipt, "allocation": engine.allocation_receipt(),
              "measured_components": components, "projection": result}
    write_json(root/"benchmark.json", report)
    overall_watch.log("timing_gate", step=benchmark_step, tied_fraction=l_tied,
              echo=True, timing_gate=result["gate"], projection_CPU_hours=result["projected_CPU_hours"],
              projection_wall_hours=result["projected_wall_hours"], benchmark_updates=benchmark_step)
    print("TIMING_COMPONENTS", json.dumps(components, sort_keys=True), flush=True)
    print("TIMING_PROJECTION", json.dumps(result, sort_keys=True), flush=True)
    print("BENCHMARK_VERDICT", result["gate"], "| scientific verdicts INCONCLUSIVE/INCONCLUSIVE; no full run",
          flush=True)
    return report
