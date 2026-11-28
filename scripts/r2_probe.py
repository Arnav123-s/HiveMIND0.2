"""R2: how fast does the hive train on Kaggle's free CPU? A bounded probe of the REAL g82 training path.

    python3 scripts/r2_probe.py [--measure-minutes 45] [--reload-minutes 12] [--work /tmp/r2] [--out /kaggle/working/r2]
                                [--threads N] [--dry-run] [--import-check]

Before anything is downloaded it runs the trainer's own import chain (peft -> transformers -> Qwen3 -> training.grow)
in a fresh interpreter and stops at once if it fails (--import-check: only that).

It trains one real g82 child the way the archived workflow's train job did (archive/workflows/grow.yml), for a bounded
time, and measures it. Nothing it makes is uploaded or kept as a cell: it is a measurement.

    child      g82code: parent g80code, the body's trunk g81trunk, organ code, generation g82 (lineage.py plan g82)
    command    training/grow.py train --parent P --parent-cell g80code --trunk T --read 40 --judged 10 --gen g82
               --rows rows.jsonl --base t80 --name g82code --lean code --epochs 2 --minutes M --pairs
               --layers last14 --no-checkpoint --int8-base        (HIVE_CHUNK_CE=0, HIVE_ROW_CHECKPOINT=0, as "auto")
    weights    parent, trunk and rows from the Hugging Face store at ONE pinned revision, each checked against its
               extract-time SHA-256 (manifests/r1-files.json); the DNA (prism-ml/Ternary-Bonsai-8B-unpacked) downloaded
               first and timed on its own, so the download does not eat the trainer's budget
    token      HF_TOKEN from Kaggle Secrets, else the environment; never printed, never written

What it answers (results.json and report.md in --out):
    1. seconds a step and steps an hour, steady state, with the warm-up (start to first steps) reported apart
    2. peak RAM during training (the process tree, sampled every 2 s, beside the trainer's own ru_maxrss)
    3. checkpoint: save time and size (the trainer's own save of the cell), reload time (a second, short run that
       starts from the saved cell as its parent: the cost of starting a new session from a checkpoint)
    4. useful steps in one 12-hour session, setup and checkpoint overhead taken out
    5. CPU surprises: no fast 16-bit arithmetic (the trainer falls back to 32-bit), thread scaling, swap, rows the
       memory guard skipped, rows that took too long, an out-of-memory kill

What the code already says, before any run (also in the report): the trainer saves the cell only at the end of a run
and keeps no optimizer state, and the only way to continue a child in a new session is --parent, which pulls the start
toward the trunk again (--pull 0.1). Splitting a child across sessions is therefore a restart from the saved edit, not
a resume; the probe measures what that restart costs.
"""
import hashlib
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
STORE = "asrinna118/hivemind-cells"
STORE_REVISION = "71f3b5baad9042e785bca254e0190cbebb7de60f"  # the revision verified 86/86 (manifests/g82.json)
BASE_REPO = "prism-ml/Ternary-Bonsai-8B-unpacked"  # training/grow.UNPACKED["t80"]
CHILD = {"name": "g82code", "parent": "g80code", "organ": "code", "trunk": "g81trunk", "gen": "g82", "dna": "t80"}
RELOAD_NAME = "g82code9"  # a valid cell name that is no planned g82 child: the restart run's own cell, never kept
SESSION_HOURS = 12.0
SAFETY_HOURS = 0.5  # what a session keeps back so the save finishes before Kaggle stops it
ACTIONS_SECONDS_A_ROW = (9.0, 18.0)  # g81's train job on GitHub's 4-vCPU runners (training/colab.py); accum is 4

STEP = re.compile(r"^step (\d+) \((\d+)% done.*?\) loss ([\d.]+) (\d+)s, most memory ([\d.]+) GB"
                  r"(?:, available ([\d.]+) GB, swap used ([\d.]+) GB, a piece ([\d.]+) MB, (\d+) rows skipped)?")
READY = re.compile(r"^memory guard: ")  # printed once the DNA, the edit and the rows are all in place: training starts
SURPRISES = {
    "fp32_fallback": re.compile(r"no quick 16-bit arithmetic"),
    "row_too_slow": re.compile(r"one row has taken more than"),
    "no_row_fits": re.compile(r"no row left fits in the memory"),
    "rows_skipped_for_memory": re.compile(r"memory guard: \d+ passes skipped a row"),
    "slow_row_warning": re.compile(r"^still in .* after \d+ s; memory free"),
}


# --- the token ---------------------------------------------------------------------------------------------------

def token():
    """HF_TOKEN from Kaggle Secrets, else the environment, else None (the store is private: fetches then fail)."""
    try:
        from kaggle_secrets import UserSecretsClient
        t = UserSecretsClient().get_secret("HF_TOKEN")
        if t:
            return t
    except Exception:  # noqa: BLE001 - not on Kaggle, or no such secret: fall back
        pass
    return os.environ.get("HF_TOKEN") or None


# --- the machine -------------------------------------------------------------------------------------------------

def machine(work):
    import platform
    info = {"python": platform.python_version(), "logical_cpus": os.cpu_count(), "kaggle": bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))}
    try:
        import psutil
        info["physical_cores"] = psutil.cpu_count(logical=False)
        vm, sw = psutil.virtual_memory(), psutil.swap_memory()
        info.update(ram_gb=round(vm.total / 2**30, 1), available_gb=round(vm.available / 2**30, 1), swap_gb=round(sw.total / 2**30, 1))
    except Exception as e:  # noqa: BLE001
        info["psutil"] = f"unavailable: {e}"
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text()
        info["cpu"] = next((ln.split(":", 1)[1].strip() for ln in cpuinfo.splitlines() if ln.startswith("model name")), "?")
        flags = set(next((ln.split(":", 1)[1].split() for ln in cpuinfo.splitlines() if ln.startswith("flags")), []))
        info["avx512_bf16"] = "avx512_bf16" in flags
        info["amx"] = any(f.startswith("amx") for f in flags)
        info["avx512_vnni"] = "avx512_vnni" in flags
    except OSError:
        pass
    Path(work).mkdir(parents=True, exist_ok=True)
    info["disk_free_gb"] = round(shutil.disk_usage(work).free / 2**30, 1)
    try:
        import torch
        info.update(torch=torch.__version__, torch_threads=torch.get_num_threads())
    except Exception as e:  # noqa: BLE001
        info["torch"] = f"unavailable: {e}"
    return info


def thread_scaling(seconds=6.0):
    """Matrix products per second at 1, half and all logical threads: does the box scale, or are half its CPUs
    hyperthreads that only add contention (a common free-tier surprise)?"""
    import torch
    out, n = {}, os.cpu_count() or 1
    a = torch.randn(1024, 1024)
    for t in sorted({1, max(1, n // 2), n}):
        torch.set_num_threads(t)
        a @ a
        k, t0 = 0, time.time()
        while time.time() - t0 < seconds / 3:
            a @ a
            k += 1
        out[str(t)] = round(k / (time.time() - t0), 1)
    torch.set_num_threads(n)
    best = max(out, key=out.get)
    return {"matmuls_per_s_by_threads": out, "fastest_threads": int(best)}


# --- the environment, before anything is downloaded ------------------------------------------------------------------

# The trainer's own import chain (training/grow.py train: peft -> transformers -> the Qwen3 model code), run in a fresh
# interpreter. Kaggle R2, 2026-11-28: the repo's pinned torch was installed over Kaggle's own, Kaggle's preinstalled
# torchvision no longer matched it, and the trainer died 16.7 s in ("operator torchvision::nms does not exist"),
# after 108 s of downloads. This fails in seconds instead.
IMPORT_CHAIN = """
import importlib.util, json, sys
sys.path.insert(0, ".")
import torch, transformers, peft
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
import transformers.models.qwen3.modeling_qwen3
import training.grow, training.ternary_base, training.quarantine
print(json.dumps({"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
                  "torchvision_installed": importlib.util.find_spec("torchvision") is not None,
                  "torchaudio_installed": importlib.util.find_spec("torchaudio") is not None}))
"""


def import_check(timeout_s=300):
    """{"ok", "seconds", versions...} of the trainer's import chain in a fresh interpreter, or the error's last lines."""
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, "-c", IMPORT_CHAIN], cwd=ROOT, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"ok": False, "seconds": round(time.time() - t0, 1), "error": f"the imports took over {timeout_s} s"}
    out = {"ok": p.returncode == 0, "seconds": round(time.time() - t0, 1)}
    if p.returncode == 0:
        try:
            out.update(json.loads(p.stdout.strip().splitlines()[-1]))
        except (ValueError, IndexError):
            pass
    else:
        out["error"] = "\n".join((p.stderr or p.stdout).strip().splitlines()[-6:])
    return out


# --- the inputs, pinned and checked ------------------------------------------------------------------------------

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def wanted():
    """{store path: extract-time SHA-256} of the three store files the child needs."""
    sys.path.insert(0, str(ROOT))
    from training import hf_store
    spec = json.loads((ROOT / "manifests" / "r1-files.json").read_text())
    sums = {f["store_name"]: f["sha256"] for a in spec["archives"].values() for f in a["files"]}
    names = {"parent": f"{CHILD['dna']}.{CHILD['parent']}.safetensors", "trunk": f"{CHILD['dna']}.{CHILD['trunk']}.safetensors", "rows": "rows.jsonl"}
    return {k: (hf_store.path_in_store(n), sums[n]) for k, n in names.items()}


def fetch(dest, tok, download=None):
    """{role: local path} for parent, trunk and rows, each from the store at STORE_REVISION and checked."""
    if download is None:
        from huggingface_hub import hf_hub_download as download
    out, rec = {}, {}
    for role, (path, want) in wanted().items():
        t0 = time.time()
        p = Path(download(repo_id=STORE, filename=path, repo_type="model", revision=STORE_REVISION, token=tok, local_dir=str(dest)))
        got = sha(p)
        if got != want:
            raise SystemExit(f"r2: {path} at revision {STORE_REVISION} is not the verified file ({got} != {want}): stop")
        out[role] = p
        rec[role] = {"path": path, "bytes": p.stat().st_size, "seconds": round(time.time() - t0, 1), "sha256_ok": True}
    return out, rec


def fetch_base(tok, snapshot=None, info=None):
    """The DNA downloaded before the trainer starts (the trainer's clock starts before its own download)."""
    if snapshot is None:
        from huggingface_hub import snapshot_download as snapshot
    rev = None
    try:
        from huggingface_hub import HfApi
        rev = (info or HfApi(token=tok).model_info)(BASE_REPO).sha
    except Exception:  # noqa: BLE001
        pass
    t0 = time.time()
    path = Path(snapshot(BASE_REPO, revision=rev, token=tok))
    size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return {"repo": BASE_REPO, "revision": rev, "seconds": round(time.time() - t0, 1), "gb": round(size / 1e9, 2),
            "note": "the trainer itself loads it unpinned (snapshot_download(UNPACKED['t80'])); this is the revision it found"}


# --- one trainer run, timed line by line -------------------------------------------------------------------------

def command(rows, parent, trunk, minutes, name=None, parent_cell=None, read=40, judged=10, limit=0):
    c = CHILD
    cmd = [sys.executable, str(ROOT / "training" / "grow.py"), "train", "--parent", str(parent), "--parent-cell", parent_cell or c["parent"],
           "--trunk", str(trunk), "--read", str(read), "--judged", str(judged), "--gen", c["gen"], "--rows", str(rows), "--base", c["dna"],
           "--name", name or c["name"], "--lean", c["organ"], "--epochs", "2", "--minutes", str(minutes), "--pairs",
           "--layers", "last14", "--no-checkpoint", "--int8-base"]
    return cmd + (["--limit", str(limit)] if limit else [])


def run(cmd, log_path, timeout_s, env=None, sample_s=2.0):
    """Run CMD, stamp every line it prints with the seconds since start, and sample the process tree's memory."""
    import psutil
    t0 = time.time()
    lines, mem = [], []
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         env=dict(os.environ, HIVE_CHUNK_CE="0", HIVE_ROW_CHECKPOINT="0", **(env or {})))
    stop = threading.Event()

    def sample():
        try:
            proc = psutil.Process(p.pid)
        except psutil.Error:
            return
        while not stop.is_set():
            try:
                rss = proc.memory_info().rss + sum(ch.memory_info().rss for ch in proc.children(recursive=True))
                vm, sw = psutil.virtual_memory(), psutil.swap_memory()
                mem.append((round(time.time() - t0, 1), round(rss / 2**30, 2), round(vm.available / 2**30, 2), round(sw.used / 2**30, 2)))
            except psutil.Error:
                pass
            stop.wait(sample_s)
    th = threading.Thread(target=sample, daemon=True)
    th.start()
    killer = threading.Timer(timeout_s, p.kill)
    killer.start()
    with open(log_path, "w") as log:
        for ln in p.stdout:
            stamp = round(time.time() - t0, 1)
            lines.append((stamp, ln.rstrip("\n")))
            log.write(f"{stamp:9.1f}  {ln}")
    code = p.wait()
    killer.cancel()
    stop.set()
    th.join(timeout=5)
    return {"exit": code, "seconds": round(time.time() - t0, 1), "lines": lines, "memory": mem, "killed_by_timeout": code == -9 and time.time() - t0 >= timeout_s - 1}


# --- reading a run -----------------------------------------------------------------------------------------------

def parse(r):
    """What a run says: when training started, every step record, the save phase, the surprises."""
    ready = next((t for t, ln in r["lines"] if READY.match(ln)), None)
    steps = []
    for t, ln in r["lines"]:
        m = STEP.match(ln)
        if m:
            g = m.groups()
            steps.append({"at": t, "step": int(g[0]), "done_pct": int(g[1]), "loss": float(g[2]), "trainer_s": int(g[3]),
                          "maxrss_gb": float(g[4]), "available_gb": float(g[5]) if g[5] else None,
                          "swap_gb": float(g[6]) if g[6] else None, "rows_skipped": int(g[8]) if g[8] else None})
    surprises = {k: sum(1 for _t, ln in r["lines"] if rx.search(ln)) for k, rx in SURPRISES.items()}
    last_step_at = steps[-1]["at"] if steps else None
    return {"ready_at_s": ready, "steps": steps, "last_step_at_s": last_step_at,
            "save_phase_s": round(r["seconds"] - last_step_at, 1) if last_step_at is not None else None,
            "surprises": {k: v for k, v in surprises.items() if v}}


def steady(steps, warm_share=0.3):
    """Seconds a step after warm-up: a least-squares slope of the trainer's own clock over its step count, on the
    records after the first WARM_SHARE of them (the frozen-prefix cache makes a row's first pass slower than the
    next, so early steps run slow). Also the slope of each third, so a drift shows."""
    if len(steps) < 3:
        return None
    k = max(1, int(len(steps) * warm_share))
    tail = steps[k:] if len(steps) - k >= 2 else steps

    def slope(pts):
        xs, ys = [p["step"] for p in pts], [p["trainer_s"] for p in pts]
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        den = sum((x - mx) ** 2 for x in xs)
        return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else None
    s = slope(tail)
    thirds = [steps[i * len(steps) // 3:(i + 1) * len(steps) // 3] for i in range(3)]
    return {"seconds_a_step": round(s, 2) if s else None, "steps_an_hour": round(3600 / s, 1) if s else None,
            "seconds_a_row": round(s / 4, 2) if s else None, "warmup_steps": steps[k - 1]["step"],
            "warmup_seconds": steps[k - 1]["trainer_s"],
            "by_third_seconds_a_step": [round(slope(t), 2) if len(t) >= 2 and slope(t) else None for t in thirds]}


def extrapolate(download_s, ready_s, reload_ready_s, sec_a_step, save_s):
    """Useful steps in one 12-hour session. Every Kaggle session starts empty, so each pays the downloads again; the
    first then pays the cold start of a fresh child (READY_S), each later one the cold start of a restart from the saved
    edit (RELOAD_READY_S, measured; READY_S if not); every session ends with a save; SAFETY_HOURS are kept back."""
    if not sec_a_step:
        return None
    session = (SESSION_HOURS - SAFETY_HOURS) * 3600
    first_over = download_s + (ready_s or 0) + (save_s or 0)
    later_over = download_s + (reload_ready_s if reload_ready_s is not None else (ready_s or 0)) + (save_s or 0)
    first = max(0.0, session - first_over)
    later = max(0.0, session - later_over)
    return {"session_hours": SESSION_HOURS, "kept_back_hours": SAFETY_HOURS,
            "first_session": {"overhead_s": round(first_over), "steps": int(first / sec_a_step), "rows": int(first / sec_a_step) * 4},
            "each_later_session": {"overhead_s": round(later_over), "steps": int(later / sec_a_step), "rows": int(later / sec_a_step) * 4,
                                   "note": "downloads paid again (a Kaggle session keeps no cache) + " +
                                   ("the measured cold start of a restart from the saved edit" if reload_ready_s is not None else "the fresh cold start (reload not measured)")},
            "actions_comparison": {"actions_seconds_a_step": [x * 4 for x in ACTIONS_SECONDS_A_ROW],
                                   "kaggle_vs_actions": [round(sec_a_step / (x * 4), 2) for x in ACTIONS_SECONDS_A_ROW]}}


# --- the report --------------------------------------------------------------------------------------------------

def report(res):
    m, s, e, ck = res.get("machine", {}), res.get("steady") or {}, res.get("extrapolation") or {}, res.get("checkpoint", {})
    peak = res.get("peak_ram_gb")
    L = ["# R2: training speed on this machine (one real g82 child, bounded)", ""]
    L.append(f"Machine: {m.get('cpu', '?')}, {m.get('logical_cpus')} logical CPUs ({m.get('physical_cores', '?')} cores), "
             f"{m.get('ram_gb', '?')} GB RAM, fast 16-bit math: {'yes' if m.get('avx512_bf16') or m.get('amx') else 'NO (the trainer falls back to 32-bit)'}.")
    imp = res.get("imports") or {}
    if imp:
        L.append(f"Trainer imports: {'ok' if imp.get('ok') else 'FAILED'} in {imp.get('seconds')} s (torch {imp.get('torch', '?')}, "
                 f"transformers {imp.get('transformers', '?')}, peft {imp.get('peft', '?')}; torchvision installed: {imp.get('torchvision_installed', '?')}).")
    if res.get("verdict"):
        L += ["", f"**Verdict: {res['verdict']}**"]
    L += ["", "## The answers", ""]
    if s.get("seconds_a_step"):
        L.append(f"1. **Speed:** {s['seconds_a_step']} s a step ({s['seconds_a_row']} s a row), **{s['steps_an_hour']} steps an hour** after "
                 f"warm-up. Warm-up: the first {s['warmup_steps']} steps took {s['warmup_seconds']} s of training time; before that, "
                 f"{res.get('setup', {}).get('trainer_ready_s', '?')} s to load the DNA, the edits and the rows. By thirds of the run: {s['by_third_seconds_a_step']} s a step.")
    else:
        L.append("1. **Speed:** not measured: the run printed too few step records (see the blockers below and train-main.log).")
    L.append(f"2. **Peak RAM:** {peak} GB for the whole process tree (sampled), the trainer's own peak {res.get('trainer_maxrss_gb')} GB; "
             f"least available {res.get('min_available_gb')} GB; most swap {res.get('max_swap_gb')} GB.")
    L.append(f"3. **Checkpoint:** save phase {ck.get('save_phase_s')} s (the trainer's own end of run: the edit saved, the GGUF made, "
             f"the kept-back lessons measured again); edit {ck.get('adapter_mb')} MB, GGUF {ck.get('gguf_mb')} MB. "
             f"Reload (a new run starting from the saved edit): ready to train after {ck.get('reload_ready_s')} s.")
    if e:
        L.append(f"4. **One 12-hour session:** about **{e['first_session']['steps']} steps ({e['first_session']['rows']} rows)** in the first, "
                 f"**{e['each_later_session']['steps']}** in each later one ({SAFETY_HOURS} h kept back). On GitHub's runners a step took "
                 f"{e['actions_comparison']['actions_seconds_a_step']} s: this machine is {e['actions_comparison']['kaggle_vs_actions']} times that.")
    sp = res.get("surprises") or {}
    L.append("5. **Surprises:** " + (", ".join(f"{k} ({v})" for k, v in sp.items()) if sp else "none recorded") +
             f". Thread scaling (matrix products a second by threads): {res.get('threads', {}).get('matmuls_per_s_by_threads')}.")
    L += ["", "## Known from the code, before any run", "",
          "- The trainer saves the cell only at the end of a run and keeps no optimizer state. A child split across sessions "
          "is restarted from its saved edit with `--parent`, which also pulls the start toward the trunk again (`--pull 0.1`). "
          "So the numbers above are for a restart, not a true resume; a resume would need a trainer change.",
          f"- Weights came from the store at revision `{STORE_REVISION}`, each file checked against its verified SHA-256.", ""]
    if res.get("blockers"):
        L += ["## Blockers / not measured", ""] + [f"- {b}" for b in res["blockers"]] + [""]
    return "\n".join(L)


def main(argv):
    opts = {}
    it = iter(argv)
    for a in it:
        if a in ("--dry-run", "--import-check"):
            opts[a] = True
        else:
            opts[a] = next(it)
    measure = float(opts.get("--measure-minutes", 45))
    reload_min = float(opts.get("--reload-minutes", 12))
    work = Path(opts.get("--work", "/tmp/r2"))
    out = Path(opts.get("--out", "/kaggle/working/r2" if Path("/kaggle/working").exists() else str(ROOT / "runs" / "r2")))
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    if opts.get("--threads"):
        os.environ["AGENT_TEAM_THREADS"] = str(int(opts["--threads"]))
    res = {"store": STORE, "store_revision": STORE_REVISION, "child": CHILD, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "measure_minutes": measure, "blockers": []}

    def save():
        (out / "results.json").write_text(json.dumps(res, indent=1, default=str))
        (out / "report.md").write_text(report(res))

    res["machine"] = machine(work)
    res["imports"] = import_check()
    if not res["imports"]["ok"]:
        res["blockers"].append("environment: the trainer's import chain fails (nothing was downloaded): "
                               + res["imports"].get("error", "?").splitlines()[-1])
        save()
        print(report(res))
        print(res["imports"].get("error", ""), file=sys.stderr)
        return 1
    if opts.get("--import-check"):
        save()
        print(json.dumps(res["imports"], indent=1))
        return 0
    res["command"] = " ".join(command("rows.jsonl", "parent.safetensors", "trunk.safetensors", int(measure)))
    if res["machine"].get("disk_free_gb", 0) < 30:
        res["blockers"].append(f"only {res['machine'].get('disk_free_gb')} GB free at {work}: the 8B DNA needs about 17 GB plus room")
    if opts.get("--dry-run"):
        res["dry_run"] = True
        res["inputs_planned"] = {k: v[0] for k, v in wanted().items()}
        save()
        print(report(res))
        return 0
    tok = token()
    if not tok:
        res["blockers"].append("no HF_TOKEN (Kaggle Secrets or environment): the private store cannot be read")
        save()
        print(report(res))
        return 1
    res["threads"] = thread_scaling()
    save()
    t_setup = time.time()
    try:
        files, res["inputs"] = fetch(work / "store", tok)
        res["base"] = fetch_base(tok)
    except SystemExit as e:
        res["blockers"].append(str(e))
        save()
        raise
    res["setup"] = {"download_s": round(time.time() - t_setup, 1)}
    save()
    # the main measurement: the trainer's own clock is `measure` minutes; a hard stop well after it
    main_run = run(command(files["rows"], files["parent"], files["trunk"], int(measure)), out / "train-main.log", timeout_s=(measure + 45) * 60)
    pm = parse(main_run)
    res["main_run"] = {"exit": main_run["exit"], "seconds": main_run["seconds"], "killed_by_timeout": main_run["killed_by_timeout"],
                       "step_records": len(pm["steps"]), "last_step": pm["steps"][-1]["step"] if pm["steps"] else None}
    res["setup"]["trainer_ready_s"] = pm["ready_at_s"]
    res["steady"] = steady(pm["steps"])
    res["surprises"] = pm["surprises"]
    mem = main_run["memory"]
    res["peak_ram_gb"] = max((x[1] for x in mem), default=None)
    res["min_available_gb"] = min((x[2] for x in mem), default=None)
    res["max_swap_gb"] = max((x[3] for x in mem), default=None)
    res["trainer_maxrss_gb"] = max((s["maxrss_gb"] for s in pm["steps"]), default=None)
    with open(out / "memory.csv", "w") as f:
        f.write("seconds,tree_rss_gb,available_gb,swap_used_gb\n" + "".join(",".join(map(str, x)) + "\n" for x in mem))
    if main_run["exit"] not in (0,):
        res["blockers"].append(f"the main run ended with exit {main_run['exit']}" + (" (killed: out of memory, or the probe's hard stop)" if main_run["exit"] == -9 else "")
                               + ": see train-main.log")
    if not res["steady"]:
        res["blockers"].append(f"only {len(pm['steps'])} step records (one every 5 steps): too few for a speed")
    cell_dir = ROOT / "runs" / "grow" / f"{CHILD['dna']}+{CHILD['name']}"
    adapter = cell_dir / "adapter_model.safetensors"
    gguf = ROOT / "cells" / "members" / f"{CHILD['dna']}+{CHILD['name']}.gguf"
    res["checkpoint"] = {"save_phase_s": pm["save_phase_s"], "adapter_mb": round(adapter.stat().st_size / 2**20, 1) if adapter.exists() else None,
                         "gguf_mb": round(gguf.stat().st_size / 2**20, 1) if gguf.exists() else None}
    save()
    # reload: a short run that starts from the saved edit, as a new session would; raw reading off so it measures loading
    if adapter.exists() and reload_min > 0:
        keep = work / "probe-parent.safetensors"
        shutil.copyfile(adapter, keep)
        rr = run(command(files["rows"], keep, files["trunk"], int(reload_min), name=RELOAD_NAME, parent_cell=CHILD["name"], read=0, judged=0, limit=40),
                 out / "train-reload.log", timeout_s=(reload_min + 30) * 60)
        pr = parse(rr)
        res["checkpoint"].update(reload_ready_s=pr["ready_at_s"], reload_exit=rr["exit"], reload_seconds=rr["seconds"])
        if pr["ready_at_s"] is None:
            res["blockers"].append("the reload run never reached training: see train-reload.log")
    else:
        res["blockers"].append("no saved edit to reload from: reload not measured")
    s = res["steady"] or {}
    res["extrapolation"] = extrapolate(res["setup"]["download_s"], pm["ready_at_s"], res["checkpoint"].get("reload_ready_s"),
                                       s.get("seconds_a_step"), pm["save_phase_s"])
    e = res["extrapolation"]
    res["verdict"] = (f"{s['steps_an_hour']} steps an hour; about {e['first_session']['steps']} steps in a first 12-hour session"
                      if e else "speed not measured")
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()
    print(report(res))
    return 0 if not res["blockers"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
