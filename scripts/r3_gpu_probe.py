"""R3: can the t80 8B body train one real g82 child on a Colab GPU, does it fit, and how fast is it?

Objective: one real child trained by the repo's own trainer on the GPU, measured: fit, peak VRAM, speed, reload.
Non-Goals: no full generation, no merge, no change to the trainer's behaviour.
Fake-Success: a run that "passes" without the trainer stepping on the GPU, or a speed not from the real trainer.

    python3 scripts/r3_gpu_probe.py [--measure-minutes 40] [--reload-minutes 8] [--work /tmp/r3] [--out /content/r3]
                                    [--dry-run] [--import-check]

The frozen spec is docs/specs/R3.md. It reuses scripts/r2_probe.py's discipline: the trainer's import chain is
checked in a fresh process before anything is downloaded; the parent, trunk and rows come from the store at ONE
pinned revision, each checked against its extract-time SHA-256; every trainer line is time-stamped.

The command is the archived t80 child config WITHOUT --int8-base: training/grow.py trains on the GPU only without
it (gpu = torch.cuda.is_available() and not int8_base), as the repo's own Colab path (training/colab.py grow) does.
The verdict is "trained" only if the trainer itself says it trained on the GPU and stepped; it fails closed.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import r2_probe as P  # noqa: E402

GPU_READY = re.compile(r"^this machine: .*trained on the GPU")
GPU_STEP_MEM = re.compile(r", on the GPU ([\d.]+) GB")
OOM = re.compile(r"CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|out of memory on device", re.I)
RELOAD_NAME = P.RELOAD_NAME
MIN_STEP_RECORDS = 3


def command(rows, parent, trunk, minutes, **kw):
    """r2_probe's archived t80 command, less --int8-base (the one switch that keeps the trainer off the GPU)."""
    return [a for a in P.command(rows, parent, trunk, minutes, **kw) if a != "--int8-base"]


def gpus(smi=None):
    """[{"name", "vram_gb", "driver"}] from nvidia-smi, [] when there is none."""
    try:
        out = (smi or (lambda: subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                                              capture_output=True, text=True, timeout=30).stdout))()
    except (OSError, subprocess.SubprocessError):
        return []
    res = []
    for ln in out.strip().splitlines():
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) >= 3:
            try:
                res.append({"name": parts[0], "vram_gb": round(float(parts[1]) / 1024, 1), "driver": parts[2]})
            except ValueError:
                continue
    return res


class VramSampler:
    """nvidia-smi memory.used every SAMPLE_S seconds, from start() to stop(): the whole GPU, so the trainer's
    process and anything it spawns are counted."""

    def __init__(self, sample_s=2.0, read=None):
        self.sample_s, self.samples, self._stop = sample_s, [], threading.Event()
        self._read = read or (lambda: subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                                     capture_output=True, text=True, timeout=20).stdout)
        self._t0, self._th = None, None

    def start(self):
        self._t0 = time.time()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()
        return self

    def _loop(self):
        while not self._stop.is_set():
            try:
                used = sum(float(x) for x in self._read().split())
                self.samples.append((round(time.time() - self._t0, 1), round(used / 1024, 2)))
            except (ValueError, OSError, subprocess.SubprocessError):
                pass
            self._stop.wait(self.sample_s)

    def stop(self):
        self._stop.set()
        if self._th:
            self._th.join(timeout=10)
        return max((g for _t, g in self.samples), default=None)


def parse_gpu(r):
    """What a GPU run says: when it began training on the GPU (or never), its steps, the trainer's own VRAM peak,
    whether CUDA ran out of memory."""
    base = P.parse(r)
    ready = next((t for t, ln in r["lines"] if GPU_READY.match(ln)), None)
    gpu_peak = max((float(m.group(1)) for _t, ln in r["lines"] for m in [GPU_STEP_MEM.search(ln)] if m and P.STEP.match(ln)), default=None)
    oom = any(OOM.search(ln) for _t, ln in r["lines"])
    return base | {"gpu_ready_at_s": ready, "trainer_gpu_peak_gb": gpu_peak, "oom": oom}


def verdict(run_exit, parsed):
    """("trained" | "OOM" | "blocked", why). Fails closed: trained only on the trainer's own word that it trained on
    the GPU, with steps behind it, and a clean exit."""
    if parsed["oom"]:
        return "OOM", "CUDA ran out of memory (see train-main.log)"
    if parsed["gpu_ready_at_s"] is None:
        return "blocked", "the trainer never said it trained on the GPU: no GPU speed exists"
    if len(parsed["steps"]) < MIN_STEP_RECORDS:
        return "blocked", f"only {len(parsed['steps'])} step records (one every 5 steps; at least {MIN_STEP_RECORDS} needed)"
    if run_exit != 0:
        return "blocked", f"the run ended with exit {run_exit}"
    return "trained", f"{len(parsed['steps'])} step records on the GPU, exit 0"


def verify_edit(saved, parent):
    """The saved edit loads, every value is finite, and its tensor names and shapes are its parent's."""
    import numpy as np
    from safetensors.numpy import load_file
    try:
        a, b = load_file(str(saved)), load_file(str(parent))
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "why": f"cannot load: {type(e).__name__}: {e}"}
    if set(a) != set(b):
        return {"ok": False, "why": f"tensor names differ from the parent's ({len(set(a) ^ set(b))} not shared)"}
    bad = [k for k in a if a[k].shape != b[k].shape]
    if bad:
        return {"ok": False, "why": f"{len(bad)} tensors differ in shape from the parent's, e.g. {bad[0]}"}
    nonfinite = [k for k, v in a.items() if not np.isfinite(v.astype(np.float32)).all()]
    if nonfinite:
        return {"ok": False, "why": f"{len(nonfinite)} tensors hold non-finite values, e.g. {nonfinite[0]}"}
    changed = sum(not np.array_equal(a[k], b[k]) for k in a)
    return {"ok": True, "tensors": len(a), "changed_from_parent": changed, "why": "loads, finite, same names and shapes as its parent"}


def report(res):
    g = (res.get("gpus") or [{}])[0]
    s = res.get("steady") or {}
    ph = res.get("phases") or {}
    tt = res.get("train_threads")
    L = ["# R3: one real g82 child on this GPU", "", f"GPU: {g.get('name', 'none')}, {g.get('vram_gb', '?')} GB VRAM (driver {g.get('driver', '?')}).",
         f"Trainer imports: {'ok' if (res.get('imports') or {}).get('ok') else 'FAILED'} (torch {(res.get('imports') or {}).get('torch', '?')}).",
         f"Machine: {(res.get('machine') or {}).get('cpu', '?')}."
         + (f" Training threads: {tt} (pinned to physical core count, OMP_NUM_THREADS={tt})." if tt else ""), "",
         f"**Fit verdict: {res.get('verdict', 'not reached')}**: {res.get('verdict_why', '')}", ""]
    if ph.get("throughput"):
        t, w = ph["throughput"], ph["window"]
        L.append(f"- **Speed (phase-based):** {t['passes']} passes over {t['rows']} rows in a window of {w['seconds']} s "
                 f"(trainer counter {w['trainer_counter_s']} s). **{t['s_a_pass_pure']} s a pass of pure training** "
                 f"({t['passes_an_hour_pure']} passes an hour); {t['s_a_pass_window']} s a pass across the window.")
        wr = ph["whole_run"]
        L.append(f"  Whole run: {wr['passes']} passes in {wr['seconds']} s: {wr['s_a_pass']} s a pass ({wr['passes_an_hour']} passes an hour).")
    elif s.get("seconds_a_step"):
        L.append(f"- **Speed:** {s['seconds_a_step']} s a step ({s['seconds_a_row']} s a row): **{s['steps_an_hour']} steps an hour, "
                 f"{round(s['steps_an_hour'] * 4)} rows an hour**, after a warm-up of {s['warmup_steps']} steps ({s['warmup_seconds']} s). "
                 f"By thirds: {s['by_third_seconds_a_step']} s a step.")
    L.append(f"- **Peak VRAM:** {res.get('peak_vram_gb')} GB on the GPU (nvidia-smi), the trainer's own peak {res.get('trainer_gpu_peak_gb')} GB "
             f"of {g.get('vram_gb', '?')} GB. Host RAM peak {res.get('peak_ram_gb')} GB.")
    rl = res.get("reload") or {}
    L.append(f"- **Reload:** {'ok' if rl.get('ok') else 'NOT ok'}: {rl.get('why', 'not reached')}"
             + (f"; a new run from the saved edit was training on the GPU after {rl.get('ready_s')} s" if rl.get("ready_s") is not None else ""))
    L += ["", "## How this was measured", "",
          "The repo's own trainer (`training/grow.py train`), on the real child (`g82code`, parent `g80code`, trunk `g81trunk`, "
          "`--pairs --layers last14 --no-checkpoint --read 40 --judged 10`), with inputs from the store at revision "
          f"`{P.STORE_REVISION}`, each SHA-256-checked. No `--int8-base`: with it the trainer trains on the CPU even here "
          "(`gpu = cuda and not int8_base`), as the repo's own Colab path also leaves it out.", ""]
    if res.get("blockers"):
        L += ["## Blockers", ""] + [f"- {b}" for b in res["blockers"]] + [""]
    return "\n".join(L)


def main(argv):
    opts, it = {}, iter(argv)
    for a in it:
        opts[a] = True if a in ("--dry-run", "--import-check") else next(it)
    measure, reload_min = float(opts.get("--measure-minutes", 40)), float(opts.get("--reload-minutes", 8))
    work = Path(opts.get("--work", "/tmp/r3"))
    out = Path(opts.get("--out", "/content/r3" if Path("/content").exists() else str(ROOT / "runs" / "r3")))
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    res = {"store": P.STORE, "store_revision": P.STORE_REVISION, "child": P.CHILD, "measure_minutes": measure, "blockers": [],
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "train_threads": None}

    def save():
        (out / "results.json").write_text(json.dumps(res, indent=1, default=str))
        (out / "report.md").write_text(report(res))

    def stop(why, verdict_="blocked"):
        res["blockers"].append(why)
        res["verdict"], res["verdict_why"] = verdict_, why
        save()
        print(report(res))
        return 1

    res["machine"] = P.machine(work)
    res["train_threads"] = int(res["machine"].get("physical_cores") or os.cpu_count() or 2)
    res["imports"] = P.import_check()  # first, before anything is downloaded (R2 run 1)
    if not res["imports"]["ok"]:
        return stop("environment: the trainer's import chain fails (nothing was downloaded): " + res["imports"].get("error", "?").splitlines()[-1])
    if opts.get("--import-check"):
        save()
        print(json.dumps(res["imports"], indent=1))
        return 0
    res["gpus"] = gpus()
    if not res["gpus"]:
        return stop("no GPU (nvidia-smi lists none): Runtime -> Change runtime type -> a GPU")
    res["command"] = " ".join(command("rows.jsonl", "parent.safetensors", "trunk.safetensors", int(measure)))
    if opts.get("--dry-run"):
        res["dry_run"] = True
        res["inputs_planned"] = {k: v[0] for k, v in P.wanted().items()}
        save()
        print(report(res))
        return 0
    tok = P.token()
    if not tok:
        return stop("no HF_TOKEN (Colab Secrets or the environment): the private store cannot be read")
    t0 = time.time()
    try:
        files, res["inputs"] = P.fetch(work / "store", tok)
        res["base"] = P.fetch_base(tok)
    except SystemExit as e:
        return stop(str(e))
    res["setup"] = {"download_s": round(time.time() - t0, 1)}
    save()
    vram = VramSampler().start()
    main_run = P.run(command(files["rows"], files["parent"], files["trunk"], int(measure)), out / "train-main.log",
                     timeout_s=(measure + 45) * 60, env={"HIVE_GPU": "1", "OMP_NUM_THREADS": str(res["train_threads"])})
    res["peak_vram_gb"] = vram.stop()
    (out / "vram.csv").write_text("seconds,gpu_used_gb\n" + "".join(f"{t},{g}\n" for t, g in vram.samples))
    (out / "memory.csv").write_text("seconds,tree_rss_gb,available_gb,swap_used_gb\n" + "".join(",".join(map(str, x)) + "\n" for x in main_run["memory"]))
    pm = parse_gpu(main_run)
    res["main_run"] = {"exit": main_run["exit"], "seconds": main_run["seconds"], "step_records": len(pm["steps"]),
                       "gpu_ready_at_s": pm["gpu_ready_at_s"], "killed_by_timeout": main_run["killed_by_timeout"]}
    res["trainer_gpu_peak_gb"] = pm["trainer_gpu_peak_gb"]
    res["peak_ram_gb"] = max((x[1] for x in main_run["memory"]), default=None)
    res["surprises"] = pm["surprises"]
    res["verdict"], res["verdict_why"] = verdict(main_run["exit"], pm)
    res["steady"] = P.steady(pm["steps"]) if res["verdict"] == "trained" else None
    ph = P.phases(main_run)
    res["phases"] = {k: v for k, v in ph.items() if k != "blockers"}
    res["blockers"] += [f"speed: {b}" for b in ph["blockers"]]
    if res["verdict"] != "trained":
        res["blockers"].append(f"fit verdict {res['verdict']}: {res['verdict_why']}")
        save()
        print(report(res))
        return 1
    save()
    adapter = ROOT / "runs" / "grow" / f"{P.CHILD['dna']}+{P.CHILD['name']}" / "adapter_model.safetensors"
    if not adapter.exists():
        return stop("the trainer stepped but left no saved edit (runs/grow/t80+g82code/adapter_model.safetensors)", verdict_="blocked")
    keep = work / "probe-parent.safetensors"
    shutil.copyfile(adapter, keep)
    check = verify_edit(keep, files["parent"])
    rr = P.run(command(files["rows"], keep, files["trunk"], int(reload_min), name=RELOAD_NAME, parent_cell=P.CHILD["name"], read=0, judged=0, limit=40),
               out / "train-reload.log", timeout_s=(reload_min + 30) * 60,
               env={"HIVE_GPU": "1", "OMP_NUM_THREADS": str(res["train_threads"])})
    pr = parse_gpu(rr)
    ok = check["ok"] and pr["gpu_ready_at_s"] is not None and rr["exit"] == 0 and not pr["oom"]
    res["reload"] = {"ok": ok, "edit_check": check, "ready_s": pr["gpu_ready_at_s"], "exit": rr["exit"],
                     "why": check["why"] if not check["ok"] else ("the restart trained on the GPU and exited 0" if ok else
                                                                  f"the restart did not train cleanly on the GPU (exit {rr['exit']}, oom {pr['oom']})")}
    if not ok:
        res["blockers"].append("reload: " + res["reload"]["why"])
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()
    print(report(res))
    return 0 if not res["blockers"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
