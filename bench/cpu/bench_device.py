"""Cloud CPU verification of the fixed P3b S-W8 protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from benchmark_p3 import git_rev, hardware, held_blocks, write_json
from checkpoint_inputs import p3b_inputs, sha256_file
from p3_engine import P3Model
from portable import peak_rss_bytes as peak_bytes

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "experiments"))
import ondevice as device

WINDOWS = ((7, 4096), (8, 16384), (9, 32768))
README_SHA = "e2f427828755f7c9e0c33bafefd546a794ecf84abb0b28ab39170a65edaf49d4"
DOMAIN_LIMIT = 0.005
RSS_LIMIT = 2_000_000_000


def inputs(directory):
    files, manifest = p3b_inputs(directory)
    data, info = held_blocks(files["heldout"], "original", held_only=True,
                             expected_eval_sha256=manifest["eval_slice_sha256"])
    return files, manifest, torch.from_numpy(data), info


def packed(files, manifest, threads, **kwargs):
    return P3Model(files["packed"], files["scales"], files["shared"], threads=threads,
                   expected_packed_sha256=manifest["packed_sha256"], **kwargs)


@torch.inference_mode()
def prepare_packed(directory, threads, scratch):
    """Compute W2 blocks 0..10 once per held block, streaming FP32 to scratch.

    The four scored models share exactly this prefix. No training reads this
    file. Keep only one sequence resident and bind it to the verified inputs.
    """
    start = time.perf_counter()
    files, manifest, data, info = inputs(directory)
    path = scratch / "w2-prefix.f32"
    with packed(files, manifest, threads) as engine, path.open("wb") as out:
        for i, tokens in enumerate(data.split(1), 1):
            h = F.embedding(tokens, engine.shared["tok.weight"])
            h, _ = engine._blocks(h, 0, 11)
            if not h.isfinite().all():
                raise ValueError("nonfinite W2 prefix")
            h.numpy().tofile(out)
            if i % 16 == 0:
                print(f"W2 prefix {i}/{len(data)}", flush=True)
    record = dict(held_sha256=info["held_slice_sha256"], packed_sha256=manifest["packed_sha256"],
                  sha256=sha256_file(path), backend=engine.actual_backend, threads=threads,
                  seconds=time.perf_counter() - start, peak_rss_bytes=peak_bytes())
    write_json(scratch / "w2-prefix.json", record)
    return record

# Each index selects eight adjacent held blocks *outside* P3b's 256.
# These are topic samples from the same web corpus, plus five different
# formats from the pinned checkouts. No training or rate selection uses them.
TOPICS = {"drug_policy": 37, "psychiatry_bibliography": 48, "economics": 53,
          "species_distribution": 60, "oncology": 76, "climatology": 86,
          "microscopy": 90, "wine_transcript": 110, "byzantine_history": 117,
          "art_criticism": 123}
FORMATS = {"python": ["training/lineage.py"], "cpp": ["bench/cpu/hm_cpu.cpp"],
           "json": ["docs/knowledge.json"],
           "shell": ["scripts/capped_run.sh", "scripts/cloud_setup.sh"],
           "csv": ["docs/loop_log.csv", "docs/runs.csv", "docs/selfreliance.csv"]}


def domains(eval_path, root=ROOT):
    tail = eval_path.read_bytes()
    samples, sources = [], {}
    for name, index in TOPICS.items():
        offset = index * 4096
        if offset < 256 * 512:
            raise ValueError("topic overlaps official holdout")
        samples.append(tail[offset:offset+4096])
        sources[name] = dict(files=[eval_path.name], offset=offset)
    for name, paths in FORMATS.items():
        samples.append(b"".join((root / f).read_bytes() for f in paths)[:4096])
        sources[name] = dict(files=paths, offset=0)
    if len(set(samples)) != len(samples) or len(samples) < 10:
        raise ValueError("need at least ten distinct domains")
    for source, data in zip(sources.values(), samples, strict=True):
        if len(data) != 4096:
            raise ValueError("short domain")
        source.update(bytes=len(data), targets=8*511, sha256=hashlib.sha256(data).hexdigest())
    return torch.from_numpy(np.frombuffer(b"".join(samples), np.uint8).astype(np.int64)
                            .reshape(-1, 512)), sources


def timed_pairs(directory, scratch, threads, seed, offset, *, rescue=False):
    """Alternate order. Every measurement reloads the verified export and saves a new file."""
    pairs, first_hash = [], None
    for i in range(5):
        pair = {}
        for control in ([False, True] if i % 2 == 0 else [True, False]):
            name = "control" if control else "w8"
            path = scratch / f"{seed}-{i}-{name}.npz"
            cmd = [sys.executable, device.__file__, str(directory), str(ROOT / "README.md"),
                   str(path), "--seed", str(seed), "--offset", str(offset), "--threads", str(threads)]
            if control:
                cmd.append("--control")
            if rescue:
                cmd.append("--rescue")
            start = time.perf_counter()
            result = json.loads(subprocess.check_output(cmd))
            result["process_wall_s"] = time.perf_counter() - start
            digest = sha256_file(path)
            first_hash = first_hash or digest
            if first_hash != digest:
                raise ValueError("repeat or control overlay changed")
            pair[name] = result
        pairs.append(pair)
        print(f"seed {seed} pair {i+1}: W8 {pair['w8']['wall_s']:.3f}s "
              f"control {pair['control']['wall_s']:.3f}s", flush=True)
    fast, slow = (statistics.median(p[k]["wall_s"] for p in pairs) for k in ("w8", "control"))
    peak = max(result["peak_rss_bytes"] for pair in pairs for result in pair.values())
    return dict(pairs=pairs, median_wall_s=fast, median_control_s=slow, speedup=slow/fast,
                median_process_s=statistics.median(p["w8"]["process_wall_s"] for p in pairs),
                median_updates_s=statistics.median(p["w8"]["updates_s"] for p in pairs),
                worst_wall_s=max(p["w8"]["wall_s"] for p in pairs),
                peak_rss_bytes=peak, overlay_sha256=first_hash,
                passed=fast < 5 and slow/fast >= 1.5 and peak < RSS_LIMIT)


def digest(tensors):
    h = hashlib.sha256()
    for tensor in tensors:
        h.update(tensor.detach().contiguous().numpy())
    return h.hexdigest()


def replay(directory, seed, offset, control, scratch, *, rescue=False, simd=None, low_ram=False):
    """Untimed proof. Compare each step, including installed matrices and Adam counters."""
    options = {} if simd is None else {"simd": simd}
    if low_ram:
        options["low_ram"] = True
    model, u, manifest = device.load(directory, seed, control=control, rescue=rescue, **options)
    frozen = [p for p in model.parameters() if not p.requires_grad]
    # QKV still produces a gradient for the voting control in S-W8b.
    fixed_rows = [u.alpha[0], u.beta[0], u.layers[0].weight] if rescue else []
    streamed = {q.weight: q for q in model.qlinears() if q.weight.is_meta}

    def frozen_digest():
        # Hash each borrowed matrix before the next one overwrites it.
        return digest(streamed[p].materialize() if p in streamed else p
                      for p in frozen + fixed_rows + u.bits)

    original = frozen_digest()
    previous = digest(device.overlay(u).values())
    records, states = [], []
    raw = (ROOT / "README.md").read_bytes()[offset:offset+2049]

    def observe(model, u):
        nonlocal previous
        if frozen_digest() != original or any(p.grad is not None for p in frozen):
            raise ValueError("frozen parameters or bits changed")
        active = [i for i, q in enumerate(model.qlinears()) if q.weight.grad is not None]
        if active != [44, 45, 46, 47] or u.flips:
            raise ValueError("wrong active projections or control flips")
        state = {k: v.detach().clone() for k, v in device.overlay(u).items()}
        current = digest(state.values())
        params = [*state.values(), *(q.weight for q in u.layers)]
        moments = [u.opt.state[p][k] for g in u.opt.param_groups for p in g["params"]
                   for k in ("step", "exp_avg", "exp_avg_sq")]
        records.append(dict(step=u.step_n, parameters_sha256=digest(params),
                            gradients_sha256=digest(q.weight.grad for q in u.layers),
                            margin_scale=u.margin_scale,
                            adam_sha256=digest(moments), frozen_and_bits_sha256=original,
                            overlay_changed=current != previous, flips=u.flips))
        previous = current
        states.append(state)

    losses = device.adapt(model, u, raw[:1025], observe=observe)
    path = scratch / f"{seed}-proof-{control}.npz"
    device.save(path, u, manifest)
    return states, dict(steps=records, losses=losses, overlay_sha256=sha256_file(path))


def audit(directory, scratch, seed, offset, *, rescue=False):
    _, control = replay(directory, seed, offset, True, scratch, rescue=rescue)
    states, fast = replay(directory, seed, offset, False, scratch, rescue=rescue)
    if control != fast or fast["overlay_sha256"] != sha256_file(scratch / f"{seed}-0-w8.npz"):
        raise ValueError(f"seed {seed}: stepwise BiVote mismatch")
    return states, dict(**fast, control_matches_every_step=True, frozen_unchanged=True)


@torch.inference_mode()
def restore(u, state):
    for key, dest in device.overlay(u).items():
        dest.copy_(state[key])
    u.install()


def score(logits, tokens):
    """Same next-byte predictions as p3b_run.py, per independent 512-byte block."""
    if not logits.isfinite().all():
        raise FloatingPointError("nonfinite validation logits")
    return F.cross_entropy(logits[0, :-1], tokens[0, 1:], reduction="sum").item()


def cold_gate(curve):
    # Positive early drift with no net degradation still flags an overshoot.
    early, final = curve[2] - curve[0], curve[-1] - curve[0]
    failed = early > 0.5 * max(final, 0.)
    return dict(first_two_drift=early, total_drift=final,
                first_two_share=early/final if final > 0 else None, passed=not failed)


def drift_report(scores, names):
    curves = {name: scores[:, i+1].tolist() for i, name in enumerate(names)}
    drifts = {k: v[-1]-v[0] for k, v in curves.items()}
    mean, worst = statistics.mean(drifts.values()), max(drifts.values())
    full = scores[:, 0].tolist()
    cold = cold_gate(full)
    domain_cold = {k: cold_gate(v) for k, v in curves.items()}
    mean_cold = cold_gate(scores[:, 1:].mean(axis=1))
    return dict(held_bpb=full, held_drift=full[-1]-full[0], cold=cold, domain_bpb=curves,
                domain_drift=drifts, domain_mean_drift=mean, domain_max_drift=worst,
                worst_domain=max(drifts, key=drifts.get), domain_cold=domain_cold,
                mean_domain_cold=mean_cold,
                gates=dict(held=full[-1]-full[0] <= 0.01, domain_mean=mean <= DOMAIN_LIMIT,
                           domain_max=worst <= DOMAIN_LIMIT, cold=cold["passed"],
                           domain_cold=all(x["passed"] for x in domain_cold.values())
                                       and mean_cold["passed"]))


def domain_summary(results):
    """Summarize S-W8's 45 final comparisons separately from transient breaches."""
    per_seed, final = {}, []
    for seed, offset in WINDOWS:
        result = results[seed]
        curves = result["domain_bpb"]
        if len(curves) != 15:
            raise ValueError("expected all 15 S-W8 domains")
        steps = []
        for i in range(device.STEPS + 1):
            delta = {name: scores[i] - scores[0] for name, scores in curves.items()}
            steps.append(dict(step=i, mean_change_bpb=statistics.mean(delta.values()),
                              max_change_bpb=max(delta.values()),
                              worst_domain=max(delta, key=delta.get) if i else None,
                              above_limit=[k for k, v in delta.items() if v > DOMAIN_LIMIT]))
        final.extend(result["domain_drift"].values())
        per_seed[str(seed)] = dict(
            offset=offset, final_change_bpb=result["domain_drift"], domain_steps=steps,
            first_max_breach=next((s["step"] for s in steps if s["above_limit"]), None),
            first_mean_breach=next((s["step"] for s in steps
                                    if s["mean_change_bpb"] > DOMAIN_LIMIT), None),
            cold_domain_failures={k: v for k, v in result["domain_cold"].items() if not v["passed"]},
            p3b_holdout_bpb=result["held_bpb"], p3b_cold=result["cold"])
    return dict(protocol="Each domain has 8 independent 512-byte blocks and 4,088 targets. "
                         "Positive change is degradation from that domain's P3b baseline. "
                         "Gate separately per seed at step 8.",
                mean_and_max_limit_bpb=DOMAIN_LIMIT, domains_per_seed=15, per_seed=per_seed,
                across_45_comparisons=dict(mean_change_bpb=statistics.mean(final),
                                           max_change_bpb=max(final),
                                           above_limit=sum(v > DOMAIN_LIMIT for v in final)))


def peak_summary(timings, prefix, validation_peak):
    arms = {f"{seed}_{arm}": max(p[arm]["peak_rss_bytes"] for p in row["pairs"])
            for seed, row in timings.items() for arm in ("w8", "control")}
    peak = max(validation_peak, prefix["peak_rss_bytes"], *arms.values())
    method = ("Linux ru_maxrss in KiB multiplied by 1024, maximum per process"
              if sys.platform.startswith("linux") else "Maximum process RSS in bytes")
    return dict(unit="bytes", method=method,
                limit=RSS_LIMIT, worst_by_seed_and_arm=arms, packed_prefix=prefix["peak_rss_bytes"],
                validation=validation_peak, peak_rss_bytes=peak, passed=peak < RSS_LIMIT)


@torch.inference_mode()
def dense_curve(model, u, states, tokens, scratch):
    """Stream the immutable dense prefix once. Score the original and all 24 updates."""
    rope = device.train.rotary_tables(512, model.d // model.heads, "cpu")
    rows = tokens.split(1)
    scores = []
    with tempfile.TemporaryFile(dir=scratch) as cache:
        for i, x in enumerate(rows):
            h = model.tok(x)
            for block in model.blocks[:-1]:
                h = block(h, rope)
            h.numpy().tofile(cache)
            if (i+1) % 64 == 0:
                print(f"Dense prefix {i+1}/{len(rows)}", flush=True)
        for step, state in enumerate([None, *states]):
            if state is not None:
                restore(u, state)
            cache.seek(0)
            nats = []
            for i, x in enumerate(rows):
                h = torch.from_numpy(np.fromfile(cache, np.float32, 512*model.d)).view(1, 512, -1)
                logits = F.linear(model.lnf(model.blocks[-1](h, rope)), model.tok.weight)
                if i == 0 and not torch.equal(logits, model(x)):
                    raise ValueError("dense split disagrees with unsplit forward")
                nats.append(score(logits, x))
            groups = [sum(nats[:256])/256, *np.mean(np.reshape(nats[256:], (-1, 8)), axis=1)]
            scores.append(np.array(groups) / (511 * math.log(2)))
            print(f"Dense state {step}/{len(states)} held {scores[-1][0]:.9f}", flush=True)
    return np.array(scores)


@torch.inference_mode()
def parity(engine, model, data, scratch, dense_bpb, reference=None):
    """W2 vs training-model FP32, including KV decoding and all 130,816 targets."""
    started = time.perf_counter()
    prompt = data[:1, :256]
    dense, actual = model(prompt), torch.from_numpy(engine(prompt))
    if not dense.isfinite().all() or not actual.isfinite().all():
        raise FloatingPointError("nonfinite parity logits")
    matches = int((dense.argmax(-1) == actual.argmax(-1)).sum())
    error = float((dense-actual).abs().max())
    seed = prompt[:, :32]
    generated = torch.from_numpy(engine.generate(seed, 256))
    # Exact greedy verification by induction: at position i the causal
    # reference has only seen the prompt and generated bytes strictly before i.
    # If every argmax agrees, its free-running trajectory is identical.
    check = model(torch.cat([seed, generated[:, :-1]], 1))[:, 31:]
    if not check.isfinite().all():
        raise FloatingPointError("nonfinite rollout logits")
    greedy = check.argmax(-1)
    rollout_matches = int((greedy == generated).sum())
    total = 0.
    with (scratch / "w2-prefix.f32").open("rb") as fp:
        for i, x in enumerate(data.split(1)):
            h = torch.from_numpy(np.fromfile(fp, np.float32, 512*768)).reshape(1, 512, 768)
            h, _ = engine._blocks(h, 11, 12)
            logits = engine._head(h)
            if i == 0 and not np.array_equal(engine(x), logits.numpy()):
                raise ValueError("W2 cached prefix disagrees with unsplit forward")
            total += score(logits, x)
    bpb = total / (256 * 511 * math.log(2))
    dense_bpb = float(dense_bpb)
    gap = abs(bpb-dense_bpb)
    gates = dict(argmax=matches == 256, logits=error <= 0.001, greedy=rollout_matches == 256,
                 bpb=gap <= 0.0005)
    if reference is not None:
        gates["p3b"] = max(abs(dense_bpb-reference), abs(bpb-reference)) <= 0.0005
    return dict(backend=engine.actual_backend, argmax_matches=matches, max_abs_logit_error=error,
                prompt_bytes=32, rollout_matches=rollout_matches,
                rollout_sha256=hashlib.sha256(generated.byte().numpy()).hexdigest(),
                dense_bpb=dense_bpb, w2_bpb=bpb, absolute_gap=gap, p3b_reference=reference,
                gates=gates, passed=all(gates.values()), seconds=time.perf_counter()-started)


@torch.inference_mode()
def local_bpb(model, readme, offset):
    x, y = device.windows(readme[offset+1024:offset+2049])
    result = device.train.chunked_ce_loss(model, x, y).item() / math.log(2)
    if not math.isfinite(result):
        raise FloatingPointError("nonfinite local bpb")
    return result


def verify(directory, output, scratch, threads, prefix, *, rescue=False):
    torch.set_num_threads(threads)
    files, manifest, data, info = inputs(directory)
    info["file"] = files["heldout"].name
    extra, sources = domains(files["heldout"])
    if (prefix["held_sha256"] != info["held_slice_sha256"]
            or prefix["packed_sha256"] != manifest["packed_sha256"]
            or prefix["threads"] != threads
            or prefix["sha256"] != sha256_file(scratch / "w2-prefix.f32")):
        raise ValueError("wrong W2 prefix")
    if sha256_file(ROOT / "README.md") != README_SHA:
        raise ValueError("expected the pinned trainer README")
    readme = (ROOT / "README.md").read_bytes()
    timings, results, snapshots = {}, {}, []
    for seed, offset in WINDOWS:
        timing = timed_pairs(directory, scratch, threads, seed, offset, rescue=rescue)
        timings[str(seed)] = timing
        write_json(output / "timings.json", timings)
    started = time.perf_counter()
    for seed, offset in WINDOWS:
        states, proof = audit(directory, scratch, seed, offset, rescue=rescue)
        snapshots.extend(states)
        results[seed] = dict(seed=seed, offset=offset, train_targets=1024, probe_targets=1024,
                             readme_sha256=README_SHA, step_equivalence=proof)
        print(f"seed {seed} exact replay", flush=True)
    model, u, _ = device.load(directory, rescue=rescue)
    base = {k: v.detach().clone() for k, v in device.overlay(u).items()}
    scores = dense_curve(model, u, snapshots, torch.cat([data, extra]), scratch)
    for i, (seed, offset) in enumerate(WINDOWS):
        rows = scores[[0, *range(1+8*i, 9+8*i)]]
        result = results[seed]
        result.update(drift_report(rows, list(sources)))
        restore(u, base)
        before = local_bpb(model, readme, offset)
        restore(u, snapshots[8*i+7])
        after = local_bpb(model, readme, offset)
        result.update(local_before_bpb=before, local_after_bpb=after, local_gain=before-after)
        result["gates"].update(local=before-after >= 0.001, timing=timings[str(seed)]["passed"])
        write_json(output / f"seed-{seed}.json", result)
        print(f"seed {seed} local gain {before-after:.6f}, drift {result['held_drift']:.6f}, "
              f"domain max {result['domain_max_drift']:.6f}", flush=True)
    write_json(output / "domain-drift.json", domain_summary(results))
    checks = {}
    for index, seed in enumerate([None, *results]):
        restore(u, base if seed is None else snapshots[8*index-1])
        path = None if seed is None else scratch / f"{seed}-0-w8.npz"
        with packed(files, manifest, threads, last_block_path=path) as engine:
            reference = manifest["held_bpb_final"] if seed is None else None
            check = parity(engine, model, data, scratch, scores[8*index, 0], reference)
        name = "base" if seed is None else str(seed)
        checks[name] = check
        write_json(output / "parity.json", checks)
        print(f"{name} W2 bpb {check['w2_bpb']:.9f}, parity {check['passed']}", flush=True)
        if seed is not None:
            results[seed]["gates"]["parity"] = check["passed"]
            results[seed]["passed"] = all(results[seed]["gates"].values())
            write_json(output / f"seed-{seed}.json", results[seed])

    gain = statistics.mean(r["local_gain"] for r in results.values())
    memory = peak_summary(timings, prefix, peak_bytes())
    write_json(output / "peak-rss.json", memory)
    gates = dict(parity=all(c["passed"] for c in checks.values()), rss=memory["passed"],
                 plan_mean_gain=gain >= 0.01, all_windows=all(r["passed"] for r in results.values()))
    machine = hardware()
    machine.pop("flags")
    report = dict(variant="S-W8b" if rescue else "S-W8",
                  verdict="KEEP" if all(gates.values()) else "KILL", gates=gates,
                  failed_by_seed={str(k): [g for g, ok in r["gates"].items() if not ok]
                                  for k, r in results.items()},
                  mean_local_gain=gain, peak_rss_bytes=memory["peak_rss_bytes"],
                  threads=threads, hardware=machine,
                  runtime=dict(python=sys.version.split()[0], torch=torch.__version__, numpy=np.__version__),
                  revision=git_rev(), trainer=manifest["commit"], engine="0f5f17475dfc8895d1cd4d3c9e96122e31e3bfe2",
                  p3b_hash_list_sha256=device.P3B_HASHES, held_out=info, domains=sources,
                  packed_prefix=prefix, offline_validation_s=time.perf_counter()-started+prefix["seconds"])
    write_json(output / "verification.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--rescue", action="store_true", help="use S-W8b in both update arms")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        prefix = prepare_packed(args.export, args.threads, scratch)
        report = verify(args.export, args.output, scratch, args.threads, prefix, rescue=args.rescue)
    print(report["verdict"], report["failed_by_seed"])
    return 0 if report["verdict"] == "KEEP" else 1


if __name__ == "__main__":
    raise SystemExit(main())
