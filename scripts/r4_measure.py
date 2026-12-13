"""R4: does g81 generalise? Measurement only: the site-walking capability check and the fixed held-out exam.

Objective: g81's site-walking verdict (PASS / ROUTING / ABSENT) and its per-kind scores on kinds never practised.
Non-Goals: no training, no practice, no fixes, no change to scripts/capability_check.py's verdict logic.
Fake-Success: a score from a practised kind presented as held-out, or a verdict without the raw logs behind it.

    python3 scripts/r4_measure.py [--work /tmp/r4] [--out /content/r4] [--seconds 900] [--seats 1-8]
                                  [--skip-capability] [--skip-held] [--dry-run]

The frozen spec is docs/specs/R4.md. Order, failing closed at each step:
    1. integrity, before any download: every held-out task is made by a kind in kinds.HELD_OUT; no held-out kind has a
       lesson solver; practice draws without them; every command this runner will run is a sitting (no train,
       practice, dream, gather or rows command can be issued)
    2. the body's 25 members (training/lineage.py members t80), each .gguf from the store at the revision verified
       86/86 (manifests/g82.json), checked against its extract-time SHA-256 (manifests/r1-files.json); the training
       rows the same way, searched for any row of a held-out kind (such a kind is CONTAMINATED, not held-out)
    3. the ternary runtime (team.ternary install / fetch), as the gate used it
    4. (a) scripts/capability_check.py sit --set walk; (b) training/exam.py held, seats 1..8 of 8, as the gate sat it
    5. results.json and report.md from the raw files only (copied to raw/); a verdict whose raw files are missing is
       not reported
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DNA = "t80"
RUNS = ROOT / "runs" / "exam"  # training/exam.RUNS: where sit_one keeps each task's exam.json and REPORT.md
FORBIDDEN = {"train", "practice", "dream", "gather", "rows"}  # grow.py subcommands that make or use training rows
SITTING_ENV = {"AGENT_TEAM_SOLO": "2", "AGENT_TEAM_SOLO_ALONE": "1", "HIVE_LIGHT": "1", "AGENT_TEAM_ENGINE": "gguf"}  # the gate's own (grow.yml env)

# infrastructure error detection: patterns that identify an environment/import fault, not a genuine task failure
INFRA_ERROR_PATTERNS = (
    "ModuleNotFoundError: No module named",
    "Error: browserType.launch: Executable doesn't exist",
    "playwright._impl._errors.Error",
    "ImportError:",
)
NOT_MEASURED = "NOT MEASURED: infrastructure error"


def store():
    g82 = json.loads((ROOT / "manifests" / "g82.json").read_text())["store"]
    return g82["repo"], g82["verification"]["final"]["revision"]


# --- 1. integrity -------------------------------------------------------------------------------------------------

def integrity():
    """(ok, facts): the held-out exam is made of held-out kinds only, and the hive never practises or is taught them."""
    from training import exam, exam_hard, kinds
    tasks = exam.held_exam()
    makers = [getattr(t[4], "maker", None) for t in tasks]
    facts = {"held_out_kinds": sorted(kinds.HELD_OUT), "held_tasks": len(tasks),
             "tasks_not_of_a_held_out_kind": sorted({m for m in makers if m not in kinds.HELD_OUT}),
             "held_out_kinds_with_a_lesson": sorted(set(kinds.SOLVERS) & kinds.HELD_OUT),
             "practice_excludes_held_out": "without=exam_hard.HELD_OUT" in (ROOT / "training" / "grow.py").read_text(),
             "exam_hard_held_out_is_kinds_held_out": exam_hard.HELD_OUT == set(kinds.HELD_OUT)}
    ok = (tasks and not facts["tasks_not_of_a_held_out_kind"] and not facts["held_out_kinds_with_a_lesson"]
          and facts["practice_excludes_held_out"] and facts["exam_hard_held_out_is_kinds_held_out"])
    return bool(ok), facts


def held_kind_descriptions():
    """{kind description as rows carry it: held-out kind module}, from the fixed exam's own tasks."""
    from training import exam
    return {t[2]: t[4].maker for t in exam.held_exam()}


def check_command(cmd):
    """Refuse anything that is not a sitting: no training-row command of training/grow.py, no trainer at all."""
    words = [str(c) for c in cmd]
    if any(w.endswith("grow.py") for w in words) and FORBIDDEN & set(words):
        raise SystemExit(f"r4: refused, not a measurement: {' '.join(words)}")
    if "train" in words or "--int8-base" in words:
        raise SystemExit(f"r4: refused, not a measurement: {' '.join(words)}")
    return cmd


def verify_playwright():
    """(ok, error_str): playwright is importable and chromium launches. Must pass before any task sits.
    Called in --dry-run (gates the whole run) and again immediately before sittings."""
    try:
        r = subprocess.run(
            [sys.executable, "-c",
             "from playwright.sync_api import sync_playwright\n"
             "with sync_playwright() as p:\n"
             "    b = p.chromium.launch()\n"
             "    b.close()\n"
             "print('ok')"],
            capture_output=True, text=True, timeout=30,
        )
        if r.returncode == 0 and "ok" in r.stdout:
            return True, None
        err = (r.stderr + r.stdout).strip()[-300:]
        return False, f"playwright/chromium check: {err}"
    except Exception as e:  # noqa: BLE001
        return False, f"playwright/chromium check raised: {e}"


def infra_error_in_log(log_path):
    """First INFRA_ERROR_PATTERNS line from a sitting's log, or None. Marks a sitting as NOT MEASURED."""
    try:
        text = Path(log_path).read_text(errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        if any(p in line for p in INFRA_ERROR_PATTERNS):
            return line.strip()[:300]
    return None


def plan(seats=range(1, 9), seconds=900, capability=True, held=True):
    """Every command R4 will run, each checked."""
    cmds = []
    if capability:
        cmds.append(("capability-walk", [sys.executable, "scripts/capability_check.py", "sit", "--set", "walk", "--seconds", str(seconds),
                                         "--out", "runs/capcheck/summary-walk.json"]))
    if held:
        cmds += [(f"held-seat-{k}", [sys.executable, "training/exam.py", "held", "--seat", str(k), "--seats", "8", "--per", "3",
                                     "--seconds", str(seconds)]) for k in seats]
    for _name, c in cmds:
        check_command(c)
    return cmds


# --- 2. the body, pinned and checked -----------------------------------------------------------------------------

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def roster():
    p = subprocess.run([sys.executable, str(ROOT / "training" / "lineage.py"), "members", DNA], capture_output=True, text=True, check=True)
    return p.stdout.strip()


def expected():
    from training import hf_store
    spec = json.loads((ROOT / "manifests" / "r1-files.json").read_text())
    return {f["store_name"]: (hf_store.path_in_store(f["store_name"]), f["sha256"]) for a in spec["archives"].values() for f in a["files"]}


def fetch_body(members, dest_members, work, tok, download=None):
    """Each member's .gguf at the pinned revision, checked, placed where team.ternary loads it (t80+<cell>.gguf)."""
    if download is None:
        from huggingface_hub import hf_hub_download as download
    repo, rev = store()
    want, rec = expected(), {}
    dest_members.mkdir(parents=True, exist_ok=True)
    for m in members.split(","):
        cell = m.split("+", 1)[1]
        name = f"{DNA}.{cell}.gguf"
        if name not in want:
            raise SystemExit(f"r4: {name} is in no verified record (manifests/r1-files.json): stop")
        path, digest = want[name]
        got = Path(download(repo_id=repo, filename=path, repo_type="model", revision=rev, token=tok, local_dir=str(work / "store")))
        if sha(got) != digest:
            raise SystemExit(f"r4: {path} at revision {rev} is not the verified file: stop")
        shutil.copyfile(got, dest_members / f"{DNA}+{cell}.gguf")
        rec[cell] = {"path": path, "sha256_ok": True, "bytes": got.stat().st_size}
    return rec


def contamination(rows_file, descriptions):
    """{held-out kind: training rows of it}: a held-out kind with any training row is not held out."""
    n = defaultdict(int)
    with open(rows_file) as f:
        for ln in f:
            try:
                k = json.loads(ln).get("kind")
            except ValueError:
                continue
            if k in descriptions:
                n[descriptions[k]] += 1
    return dict(n)


# --- 4./5. sitting and reading ------------------------------------------------------------------------------------

def run_logged(name, cmd, logs, env, timeout_s):
    check_command(cmd)
    t0 = time.time()
    with open(logs / f"{name}.log", "w") as log:
        try:
            p = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=timeout_s)
            code = p.returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    return {"exit": code, "seconds": round(time.time() - t0, 1), "log": f"logs/{name}.log"}


def read_held(held_dir, raw, contaminated, infra_errors=None):
    """Per task and per kind, from the held_<seat>.json files only; a task not of a held-out kind is never scored.
    infra_errors: {sitting_name: error_str} for seats whose subprocess hit an infrastructure fault.
    Tasks from an infra-errored seat are excluded from scoring; their kinds are marked NOT MEASURED."""
    from training import kinds
    infra_errors = infra_errors or {}
    tasks, rejected = [], []
    for f in sorted(Path(held_dir).glob("held_*.json")):
        seat_num = f.stem.split("_")[-1]
        if f"held-seat-{seat_num}" in infra_errors:
            continue  # this seat's data is from an infrastructure fault, not a genuine attempt
        shutil.copyfile(f, raw / f.name)
        for t in json.loads(f.read_text()).get("tasks", []):
            if t.get("maker") not in kinds.HELD_OUT:
                rejected.append(t.get("id"))
                continue
            tasks.append({k: t.get(k) for k in ("id", "maker", "kind", "ok", "seconds", "why", "note")} | {"seat": f.stem})
    by = defaultdict(lambda: {"passed": 0, "sat": 0})
    for t in tasks:
        by[t["maker"]]["sat"] += 1
        by[t["maker"]]["passed"] += bool(t["ok"])
    ie_sample = (next(iter(infra_errors.values()))[:200]) if infra_errors else None
    per_kind = {}
    for k in sorted(kinds.HELD_OUT):
        v = by.get(k, {"passed": 0, "sat": 0})
        if contaminated.get(k):
            status = "CONTAMINATED: has training rows, not a held-out score"
        elif v["sat"] > 0:
            status = "measured"
        elif ie_sample is not None:
            status = f"{NOT_MEASURED}: {ie_sample}"  # 0 sat because seats errored, not because kind was absent
        else:
            status = "not sat"
        per_kind[k] = v | {"status": status}
    clean = [t for t in tasks if not contaminated.get(t["maker"])]
    not_measured = sum(1 for v in per_kind.values() if v["status"].startswith(NOT_MEASURED))
    return {"tasks": tasks, "per_kind": per_kind, "rejected_not_held_out": rejected,
            "held_out_score": {"passed": sum(bool(t["ok"]) for t in clean), "sat": len(clean),
                               "kinds_measured": sum(1 for k, v in per_kind.items() if v["status"] == "measured"),
                               "kinds_not_measured": not_measured}}


def read_capability(summary, runs_dir, raw, infra_error=None):
    """The capability check's own summary, reported only if every task it scored has its exam.json behind it.
    infra_error: if set, the sitting hit an infrastructure fault; verdict is NOT MEASURED, never a score."""
    if infra_error:
        return {"verdict": "NOT MEASURED", "why": f"infrastructure error: {infra_error[:300]}"}
    if not Path(summary).exists():
        return {"verdict": None, "why": "no summary written: see logs/capability-walk.log"}
    s = json.loads(Path(summary).read_text())
    missing = []
    for arm, rs in (s.get("results") or {}).items():
        for r in rs:
            d = Path(runs_dir) / arm / r["id"]
            if not (d / "exam.json").exists():
                missing.append(f"{arm}/{r['id']}")
    if Path(runs_dir).exists():
        shutil.copytree(runs_dir, raw / "capcheck-walk", dirs_exist_ok=True)
    shutil.copyfile(summary, raw / "capability-summary-walk.json")
    if missing or not s.get("results"):
        return {"verdict": None, "why": f"verdict withheld: {len(missing)} scored task(s) have no raw exam.json ({missing[:3]})"}
    return {"verdict": s.get("verdict"), "hive": s.get("hive"), "by_arm": s.get("by_arm"),
            "solved_but_not_by_the_hive": s.get("solved_but_not_by_the_hive"), "dump_shaped_answers": s.get("dump_shaped_answers")}


def report(res):
    L = ["# R4: does g81 generalise? (measurement only)", ""]
    i = res.get("integrity") or {}
    L.append(f"Integrity: {'ok' if res.get('integrity_ok') else 'FAILED'}: {i.get('held_tasks')} held-out tasks, all of the "
             f"{len(i.get('held_out_kinds', []))} held-out kinds; none has a lesson; practice excludes them.")
    c = res.get("capability") or {}
    cv = c.get("verdict") or "not reported"
    L += ["", "## (a) Site-walking capability check", "",
          f"**Verdict: {cv}**" + (f" (hive {c.get('hive')}; by arm {c.get('by_arm')})" if c.get("verdict") not in (None, "NOT MEASURED") else f": {c.get('why', 'not run')}")]
    if c.get("solved_but_not_by_the_hive"):
        L.append(f"Solved by a cell or member but not by the hive: {c['solved_but_not_by_the_hive']}")
    h = res.get("held") or {}
    L += ["", "## (b) The fixed held-out exam (kinds never practised)", ""]
    if h:
        sc = h["held_out_score"]
        nm = sc.get("kinds_not_measured", 0)
        nm_note = f" ({nm} kind(s) NOT MEASURED due to infrastructure errors, not counted)" if nm else ""
        L.append(f"**{sc['passed']} of {sc['sat']} tasks** across {sc['kinds_measured']} measured kinds{nm_note}.")
        L += ["", "| kind | passed | sat | status |", "|---|---:|---:|---|"]
        L += [f"| {k} | {v['passed']} | {v['sat']} | {v['status']} |" for k, v in h["per_kind"].items()]
        if h["rejected_not_held_out"]:
            L.append(f"\nNot scored (not a held-out kind): {h['rejected_not_held_out']}")
    else:
        L.append("not run")
    if res.get("blockers"):
        L += ["", "## Blockers", ""] + [f"- {b}" for b in res["blockers"]]
    L.append("")
    return "\n".join(L)


def main(argv):
    opts, it = {}, iter(argv)
    for a in it:
        opts[a] = True if a in ("--dry-run", "--skip-capability", "--skip-held") else next(it)
    work = Path(opts.get("--work", "/tmp/r4"))
    out = Path(opts.get("--out", "/content/r4" if Path("/content").exists() else str(ROOT / "runs" / "r4")))
    seconds = int(opts.get("--seconds", 900))
    a, b = (int(x) for x in str(opts.get("--seats", "1-8")).split("-"))
    seats = range(a, b + 1)
    for d in (work, out, out / "logs", out / "raw"):
        d.mkdir(parents=True, exist_ok=True)
    repo, rev = store()
    res = {"store": repo, "store_revision": rev, "blockers": [], "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    def save():
        (out / "results.json").write_text(json.dumps(res, indent=1, default=str))
        (out / "report.md").write_text(report(res))

    def stop(why):
        res["blockers"].append(why)
        save()
        print(report(res))
        return 1
    res["integrity_ok"], res["integrity"] = integrity()
    if not res["integrity_ok"]:
        return stop("integrity: the held-out exam is not made of never-practised kinds only (see results.json integrity)")
    try:
        cmds = plan(seats, seconds, not opts.get("--skip-capability"), not opts.get("--skip-held"))
    except SystemExit as e:
        return stop(str(e))
    res["plan"] = [" ".join(c[1][1:]) for c in cmds]
    res["roster"] = roster()
    if opts.get("--dry-run"):
        res["dry_run"] = True
        pw_ok, pw_err = verify_playwright()
        res["playwright_ok"] = pw_ok
        if not pw_ok:
            return stop(f"playwright/browser verification failed: {pw_err}; fix this before running tasks")
        save()
        print(report(res))
        return 0
    tok = None
    try:
        from kaggle_secrets import UserSecretsClient
        tok = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:  # noqa: BLE001
        pass
    tok = tok or os.environ.get("HF_TOKEN")
    if not tok:
        return stop("no HF_TOKEN (Secrets or environment): the private store cannot be read")
    members_dir = work / "members"
    try:
        res["body"] = fetch_body(res["roster"], members_dir, work, tok)
        from huggingface_hub import hf_hub_download
        path, digest = expected()["rows.jsonl"]
        rows = Path(hf_hub_download(repo_id=repo, filename=path, repo_type="model", revision=rev, token=tok, local_dir=str(work / "store")))
        if sha(rows) != digest:
            return stop(f"r4: {path} at revision {rev} is not the verified file: stop")
    except SystemExit as e:
        return stop(str(e))
    res["contamination"] = contamination(rows, held_kind_descriptions())
    env = dict(os.environ, HIVE_MEMBERS=res["roster"], HIVE_ADAPTERS_HOME=str(members_dir), **SITTING_ENV)
    res["runtime"] = {"install": run_logged("ternary-install", [sys.executable, "-m", "team.ternary", "install"], out / "logs", env, 3600),
                      "fetch": run_logged("ternary-fetch", [sys.executable, "-m", "team.ternary", "fetch"], out / "logs", env, 3600)}
    if any(v["exit"] != 0 for v in res["runtime"].values()):
        return stop("the ternary runtime could not be installed or its models fetched: see logs/ternary-*.log")
    pw_ok, pw_err = verify_playwright()
    if not pw_ok:
        return stop(f"playwright/browser verification failed before any task sat: {pw_err}")
    save()
    res["sittings"] = {}
    res["infra_errors"] = {}
    for name, cmd in cmds:
        res["sittings"][name] = run_logged(name, cmd, out / "logs", env, timeout_s=seconds * 40 + 1800)
        ie = infra_error_in_log(out / "logs" / f"{name}.log")
        if ie:
            res["infra_errors"][name] = ie
        save()
    cap_infra = res["infra_errors"].get("capability-walk")
    held_infra = {k: v for k, v in res["infra_errors"].items() if k.startswith("held-seat-")}
    if not opts.get("--skip-capability"):
        res["capability"] = read_capability(ROOT / "runs" / "capcheck" / "summary-walk.json", RUNS / "capcheck" / "walk", out / "raw",
                                            infra_error=cap_infra)
        if res["capability"]["verdict"] in (None, "NOT MEASURED"):
            res["blockers"].append("capability: " + res["capability"]["why"])
    if not opts.get("--skip-held"):
        res["held"] = read_held(ROOT / "training" / "reports" / "exams", out / "raw", res["contamination"],
                                infra_errors=held_infra)
        for d in RUNS.glob("exam_held_*"):
            shutil.copytree(d, out / "raw" / d.name, dirs_exist_ok=True)
        if held_infra:
            res["blockers"].append(f"held: {len(held_infra)} seat(s) had infrastructure errors; "
                                   f"tasks from these seats are NOT MEASURED, not scored: {sorted(held_infra)}")
        elif not res["held"]["tasks"]:
            res["blockers"].append("held: no held-out task was sat (see logs/held-seat-*.log)")
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()
    print(report(res))
    return 0 if not res["blockers"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
