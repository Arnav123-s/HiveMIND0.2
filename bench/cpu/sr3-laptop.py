"""Offline S-R3 laptop acceptance. Use --check for local CLI checks without sensors.

Adapted from hivemind-team/speed-r3-next-wave/sr3-laptop.py, SHA-256
7cb9bfed690fabcb84066afdb0ecfd60e605b119c3ee6cef875a3b8bb1ba30ee.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter as clock

from checkpoint_inputs import P3B_HASHES, checked_sha256, p3b_inputs
from cpu_steal import elapsed, quiet, snapshot
from portable import available_cpus, ensure_standalone, peak_rss_bytes, set_affinity

ROOT = Path(__file__).resolve().parents[2]
STREAMS = "758afd5ce9df98a731a51e9ec87cedd76290c8b7"
GUARD = "1c40544b8681adc867870562e3099a62fc75b064"


def require(test, message):
    if not test:
        raise SystemExit("FAIL: " + message)


def tree(ref, path):
    """Offline checkout, including refs available only via the local object store."""
    require(re.fullmatch("[a-f0-9]{7,40}", ref), "invalid commit ID")
    subprocess.run(["git", "clone", "-q", "--local", "--shared", "--no-checkout", ROOT, path],
                   check=True)
    subprocess.run(["git", "checkout", "-q", "--detach", ref], check=True, cwd=path)
    return path


def cli_check(candidate, export, tmp, out):
    """Ten real, fresh processes share one store. Both heads must survive independently."""
    prompt = tmp / "prompt"
    prompt.write_bytes((candidate / "README.md").read_bytes()[:128])
    base = (P3B_HASHES, 0, 0)
    modes = {"default": [], "deep-adapt": ["--deep-adapt"]}
    heads = {}
    publication = None
    rows = []

    def call(mode, phase, *args):
        cmd = [sys.executable, "bench/cpu/standalone.py", export, tmp / "store", *modes[mode], *args]
        before = snapshot()
        start = clock()
        run = subprocess.run(cmd, cwd=candidate, stdout=subprocess.PIPE, text=True)
        row = dict(mode=mode, phase=phase, exit_code=run.returncode,
                   process_s=clock() - start, **elapsed(before))
        if not run.returncode:
            row["result"] = json.loads(run.stdout)
        print(json.dumps(row, allow_nan=False), file=log, flush=True)
        run.check_returncode()
        rows.append(row)
        result = row["result"]
        state = checked_sha256(result["head"]), result["step"], result["cursor"]
        return state, result

    with (out / "cli.jsonl").open("x") as log:
        for mode in modes:
            state, original = call(mode, "base", "--infer", prompt)
            require(state == base, f"{mode} inherited a non-base head")
            digest = checked_sha256(original["logits_sha256"])
            if mode == "default":
                baseline = digest
            require(digest == baseline, "P3b logits differ across modes")
            state, learned = call(mode, "learn", "--learn", "README.md", "--offset", "4096")
            losses = learned["losses"]
            require(state[0] != P3B_HASHES and state[1:] == (8, 1024)
                    and len(losses) == 8 and all(map(math.isfinite, losses)), f"{mode} learn")
            heads[mode] = state
            if mode == "default":
                require(learned["parent"] == P3B_HASHES and learned["sequence"] == 1
                        and learned["state_key"] == state[0] and learned["restored_from"] is None,
                        "missing initial learning receipt")
                publication = learned

        # Undo the deep session first. The default session must still be live.
        for mode in reversed(modes):
            state, active = call(mode, "reload", "--infer", prompt)
            require(state == heads[mode] and checked_sha256(active["logits_sha256"]) != baseline,
                    f"{mode} reload or overlay")
            metadata = ("uuid", "sequence", "parent", "state_key", "restored_from")
            if mode == "default":
                require(all(active[k] == publication[k] for k in metadata), "default receipt reload")
            rolled, receipt = call(mode, "rollback", "--rollback", "P3b")
            if mode == "default":
                require(rolled[0] not in (base[0], heads[mode][0]) and rolled[1:] == (0, 0)
                        and receipt["state_key"] == receipt["restored_from"] == P3B_HASHES
                        and receipt["parent"] == heads[mode][0]
                        and receipt["uuid"] == publication["uuid"]
                        and receipt["sequence"] == publication["sequence"] + 1,
                        "default rollback did not publish the base state as a new generation")
            else:
                require(rolled == base, f"{mode} rollback")
            state, restored = call(mode, "restored", "--infer", prompt)
            require(state == rolled and restored["logits_sha256"] == baseline,
                    f"{mode} rollback did not survive restart")
            if mode == "default":
                require(all(restored[k] == receipt[k] for k in metadata), "rollback receipt changed")
    report = dict(passed=True, scope="local CLI", modes=list(modes), processes=len(rows),
                  base_logits_sha256=baseline, saved_heads={k: v[0] for k, v in heads.items()},
                  quiet_trials=sum(map(quiet, rows)), host_noisy_trials=sum(
                      r["host_noisy"] is True for r in rows))
    (out / "check.json").write_text(json.dumps(report, indent=2) + "\n")


def heat_test(candidate, export, tmp, out):
    from standalone import Standalone
    sensors = [s for h in Path("/sys/class/hwmon").glob("hwmon*")
               if (h/"name").is_file() and (h/"name").read_text().strip() in {"coretemp","k10temp","zenpower"}
               for s in h.glob("temp*_input")]
    require(sensors, "CPU temperature unavailable")
    limits = {s: int(p.read_text()) for s in sensors
              if (p := s.with_name(s.name.replace("_input","_crit"))).is_file()}
    throttle = list(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/thermal_throttle/*_throttle_count"))
    require(limits or throttle, "no thermal limit or throttle counter")
    def trips():
        return sum(int(p.read_text()) for p in throttle)
    initial = trips()
    data = (candidate/"README.md").read_bytes()[4096:5121]
    rows = []
    start = clock()
    with (out/"thermal.jsonl").open("w") as log:
        while clock()-start < 300 or len(rows) < 10:
            before = snapshot()
            a = clock()
            with Standalone(export, tmp/"trial") as m:
                store = m.attach()
                b = clock()
                store.advance(data)
                c = clock()
                store.save()
                d = clock()
                head = store.head
                store.reload()
                require(store.head == head and store.step == 8, "reload")
                e = clock()
                m.rollback()
                f = clock()
                require(store.step == 0, "rollback")
                m.decode(data[:256])
                g = clock()
                steal = elapsed(before)
                temps = {s:int(s.read_text()) for s in sensors}
                row = dict(load=b-a, update=c-b, save=d-c, reload=e-d, rollback=f-e,
                           cycle=f-a, decode_tps=256/(g-f), train_tps=1024/(c-b),
                           plan=m.engine.plan, elapsed=g-start,
                           cpu_C=max(temps.values())/1000, throttle_delta=trips()-initial if throttle else None,
                           rss=peak_rss_bytes(), **steal)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                rows.append(row)
                require(row["rss"] < 2e9 and row["plan"]["autotune_s"] < 2, "RAM or tuning")
                require(not row["throttle_delta"] and all(temps[s] < limits[s] for s in limits), "thermal")
            del store, m
    for key in ("load","update","save","reload","rollback","cycle","cpu_C","rss"):
        values = [r[key] for r in rows]
        print(key, "median", median(values), "max", max(values))
    rows = [r for r in rows if quiet(r)]
    require(len(rows) >= 10, "insufficient quiet thermal trials")
    for key in ("decode_tps","train_tps"):
        rates = [r[key] for r in rows]
        print(key, "first", median(rates[:5]), "last", median(rates[-5:]))
        require(median(rates[-5:]) >= .95*median(rates[:5]), key)
    require(max(r["cycle"] for r in rows) < 5, "cycle including rollback")


def acceptance(candidate, export, tmp, out, cpus):
    """Full laptop-only checks. The reference build supplies the W12b oracle."""
    sources = tree(STREAMS, tmp / "sources")
    reference = tree(GUARD, tmp / "guard")
    subprocess.run(["make", "-C", "bench/cpu", "check-engine"], cwd=reference, check=True)
    sys.path.insert(0, str(candidate / "bench/cpu"))
    from standalone import limit_process
    limit_process()

    def benchmark(name, *args):
        subprocess.run([sys.executable, f"bench/cpu/{name}.py", export, *args],
                       cwd=candidate, check=True)

    for suite in ("ram", "threads"):
        benchmark("device_plan", out / (suite + ".json"), "--suite", suite, "--cpus",
                  *map(str, cpus), "--cores", *(str(k) for k in (1, 2, 4) if k <= len(cpus)))
    benchmark("p3b_gate", out / "p3b.json", "--baseline",
              "results/speed/w11/d5fb8f1-scalar.json")
    before = snapshot()
    start = clock()
    benchmark("standalone", tmp / "cold", "--learn", "README.md", "--offset", "4096")
    cold = dict(process_s=clock() - start, **elapsed(before))
    (out / "cold.json").write_text(json.dumps(cold) + "\n")
    require(quiet(cold), "no quiet cold launch")
    require(cold["process_s"] < 5, "cold launch through save")
    heat_test(candidate, export, tmp, out)
    benchmark("bench_persistence", out / "guard", "--standalone", "--sessions", "100",
              "--threads", str(len(cpus)), "--source-tree", sources)
    benchmark("verify_deep_adapt", reference, out / "deep-adapt.json")


def worker_cpus():
    """Keep one worker per physical core on Linux when topology is exposed."""
    allowed = sorted(available_cpus())
    if not sys.platform.startswith("linux"):
        # No portable CPU-ID to physical-core map. Let the OS place threads
        # within the inherited affinity mask instead of pinning SMT siblings.
        try:
            import psutil
            count = psutil.cpu_count(logical=False) or len(allowed)
        except (ImportError, OSError, NotImplementedError):
            count = len(allowed)
        return allowed[:min(count, 4)]
    physical = {}
    for cpu in allowed:
        siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        try:
            group = siblings.read_text().strip() or cpu
        except OSError:
            group = cpu
        physical.setdefault(group, cpu)
    return list(physical.values())[:4]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("commit", nargs="?", help="optional local integrated commit, default working tree")
    parser.add_argument("--check", action="store_true", help="only exercise both CLI modes locally")
    parser.add_argument("--out", type=Path, help="new receipt directory, default sr3-*")
    args = parser.parse_args()
    if not args.check and not sys.platform.startswith("linux"):
        parser.error("full acceptance requires Linux thermal sensors and CPU steal counters. "
                     "Use --check for the portable offline test of both modes.")
    export = args.export.resolve(strict=True)
    p3b_inputs(export)
    os.environ.update(GIT_ALLOW_PROTOCOL="file", GIT_LFS_SKIP_SMUDGE="1", GIT_NO_LAZY_FETCH="1",
                      CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_WAIT_POLICY="PASSIVE")
    cpus = worker_cpus()
    if sys.platform.startswith("linux"):
        pinned = set_affinity(cpus)
        require(pinned or args.check, "full acceptance requires CPU affinity")
    os.environ.update(OMP_NUM_THREADS=str(len(cpus)), MKL_NUM_THREADS=str(len(cpus)))
    if args.out:
        out = args.out.resolve()
        out.mkdir(parents=True, mode=0o700)
    else:
        out = Path(tempfile.mkdtemp(prefix="sr3-", dir=Path.cwd()))
    print("Reports", out, flush=True)
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        tmp = Path(scratch)
        candidate = tree(args.commit, tmp / "candidate") if args.commit else ROOT
        ensure_standalone(candidate, require_engine=not args.check)
        cli_check(candidate, export, tmp, out)
        if not args.check:
            acceptance(candidate, export, tmp, out, cpus)
    print("PASS", "local CLI (both modes)" if args.check else "laptop acceptance", out)


if __name__ == "__main__":
    if sys.platform == "win32" and not sys.stdout.isatty():
        # Receipt paths may contain characters outside the system code page.
        sys.stdout.reconfigure(encoding="utf-8")
    main()
