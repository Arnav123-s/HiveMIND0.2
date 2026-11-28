"""J4: regenerate a fresh, checked batch of training rows (about 800) with the repo's own practice stage.

Objective: replace the ~786 g81 rows lost with the old repo by a fresh batch made by the normal practice generator.
Non-Goals: no training, no exam or held-out task, no change to the generator or the checks, no upload.
Fake-Success: rows from exam seeds or held-out kinds, web rows passed by a loose check, or counts without a manifest.

    python3 scripts/regen_rows.py [--target 800] [--max-shards 40] [--hours 10] [--work /tmp/regen] [--out /content/regen]
                                  [--dry-run]

The frozen spec is docs/specs/J4-row-regen.md. The g81 body (25 members) comes from the store at the verified revision,
each .gguf SHA-256-checked (scripts/r4_measure.py fetch_body). Every shard is the archived practice job's own command:
    training/grow.py practice --seed 18810000+k --tasks 8 --minutes 210 --level ladder --out rows_k.jsonl
    (HIVE_ROTATE=k, HIVE_TASK_SECONDS=600, HIVE_MEMBERS = the body)
A finished shard is never run again, so a run cut off by its session goes on from where it stopped in the next one.
"""
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import r4_measure as M  # noqa: E402

SEED_BASE = 18_810_000  # fresh: no generation, exam, dream or probe seed lies in 18_810_001 .. 18_810_999
SEED_MAX_K = 999
TAKEN = [(10_000_000, 10_100_000, "generation practice (10_000_000 + gen*100 + shard)"),
         (19_990_001, 19_990_002, "the R2 probe's practice seed"), (20_000_000, 10**12, "exams, the gate, dreams and probes")]
EXACT_FILE = {"h_quotes", "h_table"}  # web kinds whose check demands an exact file (no answer to dump into)
PRACTICE_ENV = {"HIVE_TASK_SECONDS": "600", "HIVE_LIGHT": "1", "AGENT_TEAM_ENGINE": "gguf"}


def seed(k):
    if not 1 <= k <= SEED_MAX_K:
        raise SystemExit(f"regen: shard {k} is outside the fresh range")
    s = SEED_BASE + k
    for lo, hi, what in TAKEN:
        if lo <= s < hi:
            raise SystemExit(f"regen: seed {s} is in {what}: refused")
    return s


def command(k, rows_out, tasks=8):
    return [sys.executable, "training/grow.py", "practice", "--seed", str(seed(k)), "--tasks", str(tasks), "--minutes", "210",
            "--level", "ladder", "--out", str(rows_out)]


def check_command(cmd):
    """Only two things may run: training/grow.py practice, and the ternary runtime's own install / fetch. No train,
    dream, gather, exam or anything else is ever issued by this runner."""
    words = [str(c) for c in cmd]
    practice = len(words) >= 3 and words[1].endswith("training/grow.py") and words[2] == "practice"
    runtime = len(words) == 4 and words[1:3] == ["-m", "team.ternary"] and words[3] in ("install", "fetch")
    if not (practice or runtime) or {"train", "dream", "gather", "--int8-base"} & set(words):
        raise SystemExit(f"regen: refused, not the practice stage: {' '.join(words)}")
    return cmd


def checker_state():
    """(ok, facts): every network kind is under the strict web standard; the quarantine loads; practice excludes the
    held-out kinds. Read from the code itself."""
    from training import kinds, quarantine
    common = (ROOT / "training" / "kinds" / "_common.py").read_text()
    facts = {"eval_v2_in_common": "def _v2(" in common and "def _dumped(" in common and "DUMP = re.compile" in common, "kinds": {}}
    for m in kinds.ALL:
        if not m.NETWORK:
            continue
        src = (ROOT / "training" / "kinds" / f"{m.KIND}.py").read_text()
        std = "eval_v2" if re.search(r"\b(_v2|_states)\(|DUMP\.search\(", src) else "exact_file" if m.KIND in EXACT_FILE else None
        facts["kinds"][m.KIND] = std
    facts["unclassified_web_kinds"] = sorted(k for k, v in facts["kinds"].items() if v is None)
    try:
        facts["quarantine_keys"] = len(quarantine.keys())
    except quarantine.QuarantineError as e:
        facts["quarantine_error"] = str(e)
    facts["practice_excludes_held_out"] = "without=exam_hard.HELD_OUT" in (ROOT / "training" / "grow.py").read_text()
    ok = facts["eval_v2_in_common"] and not facts["unclassified_web_kinds"] and "quarantine_keys" in facts and facts["practice_excludes_held_out"]
    return bool(ok), facts


def web_kind_descriptions():
    """The kind descriptions rows carry for the network kinds, drawn from their makers with no network (the makers
    draw tasks; only checks go online, and h_web's maker is given a fixed pick)."""
    import random
    from training import kinds
    out = {}
    for m in kinds.ALL:
        if not m.NETWORK:
            continue
        try:
            r = random.Random(0)
            made = m.make(r, pick=lambda *a: ("Q1", "x", "")) if m.KIND == "h_web" else m.make(r)
            out[made[1]] = m.KIND
        except Exception:  # noqa: BLE001 - a maker that cannot draw offline: its rows are still checked by answer shape
            pass
    return out


def screen(rows, held_descriptions, web_descriptions):
    """(kept, dropped): rows of a held-out kind stop the run (the generator's guarantee broken); web-kind task-member
    groups whose recorded answer is dump-shaped are dropped; duplicates removed as training/grow.once does."""
    from training import grow
    from training.kinds._common import _dumped
    held = [r for r in rows if r.get("kind") in held_descriptions]
    if held:
        raise SystemExit(f"regen: {len(held)} row(s) of a held-out kind ({sorted({r['kind'] for r in held})}): stop")
    groups, bad = defaultdict(list), set()
    for r in rows:
        groups[(r.get("task"), str(r.get("seed")), r.get("member"))].append(r)
    for g, rs in groups.items():
        if not any(r.get("kind") in web_descriptions for r in rs):
            continue
        for r in rs:
            ms = r.get("messages") or []
            if r.get("type") == "done" and ms and str(ms[-1].get("content", "")).startswith("OUTPUT:"):
                body = ms[-1]["content"][len("OUTPUT:"):].rsplit("\n\n", 1)[0]
                if _dumped(body, 8):
                    bad.add(g)
    kept = [r for g, rs in groups.items() if g not in bad for r in rs]
    return grow.once(kept), {"dump_shaped_web_groups": len(bad), "rows_dropped": sum(len(groups[g]) for g in bad)}


def report(res):
    m = res.get("manifest") or {}
    L = ["# J4: regenerated rows (the practice stage, fresh seeds)", "",
         f"Checker: {'strict (eval_v2 on every web kind)' if res.get('checker_ok') else 'NOT verified'}; quarantine keys {(res.get('checker') or {}).get('quarantine_keys')}.", ""]
    if m:
        L += [f"**{m['rows']} rows** from {m['tasks_confirmed']} confirmed of {m['tasks_practised']} practised tasks over shards "
              f"{m['shards_done']} (seeds {m['seed_range']}); target {m['target']}.", "", "| kind | rows |", "|---|---:|"]
        L += [f"| {k} | {v} |" for k, v in sorted(m["by_kind"].items(), key=lambda x: -x[1])]
        L += ["", f"By type: {m['by_type']}. Dropped: {m['dropped']}."]
    if res.get("blockers"):
        L += ["", "## Blockers", ""] + [f"- {b}" for b in res["blockers"]]
    return "\n".join(L) + "\n"


def main(argv):
    opts, it = {}, iter(argv)
    for a in it:
        opts[a] = True if a == "--dry-run" else next(it)
    target, max_shards, hours = int(opts.get("--target", 800)), int(opts.get("--max-shards", 40)), float(opts.get("--hours", 10))
    work = Path(opts.get("--work", "/tmp/regen"))
    out = Path(opts.get("--out", "/content/regen" if Path("/content").exists() else str(ROOT / "runs" / "regen")))
    for d in (work, out, out / "logs", out / "shards"):
        d.mkdir(parents=True, exist_ok=True)
    repo, rev = M.store()
    res = {"store": repo, "store_revision": rev, "blockers": [], "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    def save():
        (out / "results.json").write_text(json.dumps(res, indent=1, default=str))
        (out / "report.md").write_text(report(res))

    def stop(why):
        res["blockers"].append(why)
        save()
        print(report(res))
        return 1
    res["checker_ok"], res["checker"] = checker_state()
    if not res["checker_ok"]:
        return stop("the checker or the quarantine is not in its strict state (see results.json checker): no rows are made")
    try:
        res["plan"] = [" ".join(check_command(command(k, f"shards/rows_{k}.jsonl"))[1:]) for k in range(1, max_shards + 1)]
    except SystemExit as e:
        return stop(str(e))
    res["roster"] = M.roster()
    if opts.get("--dry-run"):
        res["dry_run"] = True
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
    members = work / "members"
    try:
        res["body"] = M.fetch_body(res["roster"], members, work, tok)
    except SystemExit as e:
        return stop(str(e))
    env = dict(os.environ, HIVE_MEMBERS=res["roster"], HIVE_ADAPTERS_HOME=str(members), **PRACTICE_ENV)
    for name, cmd in (("ternary-install", [sys.executable, "-m", "team.ternary", "install"]), ("ternary-fetch", [sys.executable, "-m", "team.ternary", "fetch"])):
        r = M.run_logged(name, check_command(cmd), out / "logs", env, 3600)
        if r["exit"] != 0:
            return stop(f"the ternary runtime failed ({name}): see logs/{name}.log")
    held_desc = M.held_kind_descriptions()
    web_desc = web_kind_descriptions()
    t0, shards, all_rows = time.time(), [], []
    for k in range(1, max_shards + 1):
        rows_k, done_k = out / "shards" / f"rows_{k}.jsonl", out / "shards" / f"rows_{k}.done"
        if not done_k.exists():
            if time.time() - t0 > hours * 3600:
                res["blockers"].append(f"hour budget reached before shard {k}: run again to go on (finished shards are kept)")
                break
            rows_k.unlink(missing_ok=True)  # an unfinished shard starts again whole
            r = M.run_logged(f"practice-{k}", check_command(command(k, rows_k)), out / "logs", dict(env, HIVE_ROTATE=str(k)), timeout_s=(210 + 40) * 60)
            if r["exit"] != 0:
                res["blockers"].append(f"shard {k} ended with exit {r['exit']}: see logs/practice-{k}.log")
                break
            log = (out / "logs" / f"practice-{k}.log").read_text()
            summary = json.loads(log.strip().splitlines()[-1]) if log.strip().splitlines()[-1].startswith("{") else {}
            done_k.write_text(json.dumps(summary))
        rows = [json.loads(x) for x in rows_k.read_text().splitlines() if x.strip()] if rows_k.exists() else []
        shards.append({"k": k, "seed": seed(k), "rows": len(rows), "summary": json.loads(done_k.read_text() or "{}")})
        all_rows += rows
        if len(all_rows) >= target * 1.15:  # a margin for rows the screen drops
            break
        save()
    try:
        kept, dropped = screen(all_rows, held_desc, web_desc)
    except SystemExit as e:
        return stop(str(e))
    with open(out / "rows.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in kept)
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    res["manifest"] = {"rows": len(kept), "target": target, "by_kind": dict(Counter(r.get("kind") for r in kept)),
                       "by_type": dict(Counter(r.get("type") for r in kept)), "shards_done": [s["k"] for s in shards],
                       "seed_range": f"{seed(shards[0]['k'])}-{seed(shards[-1]['k'])}" if shards else None,
                       "tasks_practised": sum((s["summary"] or {}).get("tasks", 0) for s in shards),
                       "tasks_confirmed": sum((s["summary"] or {}).get("right", 0) for s in shards),
                       "checker_version": {"eval": "v2", "repo_commit": head, "standard_by_web_kind": res["checker"]["kinds"]},
                       "held_out_kinds_excluded": sorted(set(held_desc.values())), "dropped": dropped,
                       "quarantine_keys": res["checker"]["quarantine_keys"], "hours": round((time.time() - t0) / 3600, 2)}
    (out / "manifest.json").write_text(json.dumps(res["manifest"], indent=1))
    if len(kept) < target:
        res["blockers"].append(f"{len(kept)} rows, under the target {target}: run again to add shards (finished ones are kept)")
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()
    print(report(res))
    return 0 if not res["blockers"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
