"""Explicit frozen R7 coordinator (Linux CPU only). Importing it runs nothing."""
import argparse
import os
from pathlib import Path
import platform
import resource
import signal
import subprocess
import sys
import time

from .decision import choose_grid, decide, inside_limits
from .protocol import (ANALYSIS_RESERVE_SECONDS, ARMS, ARM_ORDERS, ARM_WALL_SECONDS,
                       FROZEN_LINES, FROZEN_TEXT, PILOT_ORDER, PILOT_SECONDS, PILOT_SEED,
                       RSS_LIMIT_BYTES, SCOPE, SEEDS_6, SEEDS_8, TOTAL_SECONDS,
                       assert_frozen, verify_base_hashes)
from .records import read_json, write_json
from .report import render

SOURCE_ROOT = Path(__file__).resolve().parents[3]
WORKER = "training.experiments.r7_org_bc.worker"


class HardBudgetExpired(RuntimeError):
    pass


def cpu_seconds():
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime


class Budget:
    def __init__(self):
        self.start = time.monotonic()
        self.cpu_start = cpu_seconds()
        self.deadline = self.start + TOTAL_SECONDS
        # Reserve time for a single final analysis and publication of missing
        # pairs. This reserve is inside, not additional to, the remaining cap.
        self.work_deadline = self.deadline - ANALYSIS_RESERVE_SECONDS
        self.pilot_deadline = min(self.start + PILOT_SECONDS, self.work_deadline)

    def elapsed(self):
        return time.monotonic() - self.start

    def snapshot(self):
        return {"wall_seconds": self.elapsed(), "cpu_seconds": cpu_seconds() - self.cpu_start,
                "cap_seconds": TOTAL_SECONDS, "pilot_cap_seconds": PILOT_SECONDS,
                "analysis_reserve_seconds": ANALYSIS_RESERVE_SECONDS}


def pin_cpu():
    if sys.platform != "linux" or not hasattr(os, "sched_getaffinity") or not hasattr(os, "wait4"):
        raise RuntimeError("R7 needs Linux CPU affinity and per-child RSS accounting")
    cpu = min(os.sched_getaffinity(0))
    # Every child inherits this single logical CPU. With serial workers and no
    # overlap of training, elapsed wall time is a conservative CPU-hour cap,
    # including Python/torch setup, monitoring, the pilot and analysis.
    os.sched_setaffinity(0, {cpu})
    assert os.sched_getaffinity(0) == {cpu}
    model = platform.processor() or platform.machine()
    for block in Path("/proc/cpuinfo").read_text().split("\n\n"):
        fields = {k.strip(): v.strip() for line in block.splitlines() if ":" in line for k, v in [line.split(":", 1)]}
        if fields.get("processor") == str(cpu):
            model = fields.get("model name") or fields.get("Hardware") or model
            break
    return {"model": model, "logical_cpu": cpu, "threads": 1, "gpu_hours": 0,
            "platform": platform.platform(), "python": sys.version.split()[0]}


def worker_env():
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        env[key] = "1"
    env.update(CUDA_VISIBLE_DEVICES="", R7_INTERNAL_WORKER="1", PYTHONOPTIMIZE="0", PYTHONHASHSEED="0")
    return env


def sampled_rss(pid):
    """Poll a worker's high-water mark; wait4 supplies the exact final peak."""
    try:
        return max((int(line.split()[1]) * 1024 for line in Path(f"/proc/{pid}/status").read_text().splitlines()
                    if line.startswith(("VmRSS:", "VmHWM:"))), default=0)
    except (OSError, ValueError, IndexError):
        return 0


def stop_worker(process):
    """Only terminate our own still-unreaped child, never other runtime jobs."""
    try:
        os.kill(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    _, status, usage = os.wait4(process.pid, 0)
    process.returncode = os.waitstatus_to_exitcode(status)
    return usage


def placeholder(seed, arm, status="not_started"):
    return {"seed": seed, "arm": arm, "status": status, "charged_wall_seconds": None,
            "worker_wall_seconds": None, "charged_training_seconds": None, "peak_rss_bytes": None,
            "ready": None, "result": None}


def run_worker(seed, arm, folder, stop_at, stop_reason, prefix=None):
    """Supervise one isolated process, with common A time/RSS charged to it."""
    start = time.monotonic()
    folder.mkdir(parents=True, exist_ok=False)
    a_wall = prefix["charged_wall_seconds"] if prefix else 0.0
    a_train = prefix["charged_training_seconds"] if prefix else 0.0
    a_rss = prefix["peak_rss_bytes"] if prefix else 0
    arm_deadline = start + ARM_WALL_SECONDS - a_wall
    deadline = min(arm_deadline, stop_at)
    if start >= deadline:
        reason = stop_reason if start >= stop_at else "shared_A_failure"
        return placeholder(seed, arm, reason)
    command = [sys.executable, "-m", WORKER, "--seed", str(seed), "--arm", arm, "--folder", str(folder)]
    if prefix is not None:
        command += ["--prefix", str(folder.parent / "A" / "result.json")]
    peak, usage = 0, None
    with (folder / "stdout.log").open("w") as stdout, (folder / "stderr.log").open("w") as stderr:
        try:
            process = subprocess.Popen(command, cwd=SOURCE_ROOT, env=worker_env(), stdout=stdout, stderr=stderr)
        except OSError as exc:
            stderr.write(f"Could not start worker: {exc}\n")
            return {**placeholder(seed, arm, "worker_error"), "errors": [str(exc)]}
        try:
            while True:
                peak = max(peak, sampled_rss(process.pid))
                pid, status, usage_now = os.wait4(process.pid, os.WNOHANG)
                if pid:
                    process.returncode = os.waitstatus_to_exitcode(status)
                    usage = usage_now
                    break
                now = time.monotonic()
                if now >= deadline or peak >= RSS_LIMIT_BYTES:
                    usage = stop_worker(process)
                    break
                time.sleep(min(0.05, max(0, deadline - now)))
        finally:
            # Also covers a user interruption or the overall hard-budget alarm.
            if process.returncode is None:
                stop_worker(process)
    end = time.monotonic()
    wall = end - start
    peak = max(peak, usage.ru_maxrss * 1024)
    charged_wall, charged_peak = a_wall + wall, max(a_rss, peak)
    errors = []

    def load(name):
        path = folder / name
        if not path.exists():
            return None
        try:
            value = read_json(path)
            assert isinstance(value, dict)
            return value
        except (OSError, ValueError, AssertionError) as exc:
            errors.append(f"{name}: {exc}")
            return None

    result = load("result.json")
    ready = load("ready.json")
    status = "complete"
    # A shared/overall deadline takes precedence over any P-only claim.
    if end >= stop_at:
        status = stop_reason
    elif charged_peak >= RSS_LIMIT_BYTES:
        status = "arm_rss_limit"
    elif charged_wall > ARM_WALL_SECONDS:
        status = "arm_time_limit"
    elif (process.returncode != 0 or errors or not result or not result.get("complete")
          or result.get("seed") != seed or result.get("arm") != arm):
        status = "worker_error"
    train = result.get("training_seconds") if result else None
    if status == "complete" and (not isinstance(train, (int, float)) or train <= 0):
        status = "worker_error"
        errors.append("Missing positive training time")
    return {"seed": seed, "arm": arm, "status": status, "worker_wall_seconds": wall,
            "charged_wall_seconds": charged_wall, "charged_training_seconds": a_train + train if isinstance(train, (int, float)) else None,
            "worker_peak_rss_bytes": peak, "peak_rss_bytes": charged_peak,
            "worker_cpu_seconds": usage.ru_utime + usage.ru_stime, "exit_code": process.returncode,
            "ready": ready, "result": result, "errors": errors,
            "logs": {"stdout": str(folder / "stdout.log"), "stderr": str(folder / "stderr.log"),
                     "phase_progress": [str(path) for path in sorted(folder.glob("*_progress.json"))]}}


def run_seed(seed, order, folder, stop_at, stop_reason):
    """Train A once and fork its verified state in the predeclared arm order."""
    folder.mkdir(parents=True, exist_ok=False)
    record = {"seed": seed, "order": list(order), "A": placeholder(seed, "A"),
              "arms": {arm: placeholder(seed, arm) for arm in ARMS}}
    seed_path = folder / "seed.json"
    write_json(seed_path, record)
    prefix = run_worker(seed, "A", folder / "A", stop_at, stop_reason)
    record["A"] = prefix
    write_json(seed_path, record)
    if not inside_limits(prefix):
        status = stop_reason if prefix["status"] == stop_reason else "shared_A_failure"
        record["arms"] = {arm: placeholder(seed, arm, status) for arm in ARMS}
        write_json(seed_path, record)
        print(f"seed {seed}: A {prefix['status']}; all B/C arms unavailable", flush=True)
        return record
    for arm in order:
        entry = run_worker(seed, arm, folder / arm, stop_at, stop_reason, prefix=prefix)
        record["arms"][arm] = entry
        write_json(seed_path, record)
        # No interim accuracy comparison or performance verdict.
        print(f"seed {seed} {arm}: {entry['status']}", flush=True)
    return record


def budget_hit(records):
    return any(entry["status"] == "overall_budget" for record in records
               for entry in (record["A"], *record["arms"].values()))


def run(output, budget):
    assert_frozen()
    cpu = pin_cpu()
    print(FROZEN_TEXT, flush=True)
    print("\n" + SCOPE, flush=True)
    base = verify_base_hashes(SOURCE_ROOT)
    output.mkdir(parents=True, exist_ok=False)  # No resume/replacements or overwrite.
    ledger_path = output / "ledger.json"
    ledger = {"base": base, "cpu": cpu, "frozen_lines": FROZEN_LINES, "scope": SCOPE,
              "pilot_seed": PILOT_SEED, "predeclared_seeds_6": SEEDS_6, "predeclared_seeds_8": SEEDS_8,
              "pilot_order": PILOT_ORDER, "arm_orders": ARM_ORDERS, "selected_seeds": [], "main": [],
              "decision": {"verdict": "UNRESOLVED", "reasons": ["Not yet complete; no interim performance verdict"]}}
    write_json(ledger_path, ledger)
    # The only initial training is the excluded, full three-arm calibration.
    pilot = run_seed(PILOT_SEED, PILOT_ORDER, output / "pilot" / f"seed_{PILOT_SEED}",
                     budget.pilot_deadline, "pilot_budget")
    selection = choose_grid(pilot, budget.elapsed())
    ledger["selection"] = selection
    seeds = tuple(selection["selected_seeds"])
    records = []
    if seeds:
        assert seeds in (SEEDS_6, SEEDS_8) and PILOT_SEED not in seeds
        ledger["selected_seeds"] = list(seeds)
        ledger["main"] = [{"seed": seed, "order": ARM_ORDERS[i], "status": "not_started",
                           "record": f"main/seed_{seed}/seed.json"} for i, seed in enumerate(seeds)]
        write_json(ledger_path, ledger)
        print(f"Frozen grid selected: {seeds}; {selection['reason']}", flush=True)
        for i, seed in enumerate(seeds):
            ledger["main"][i]["status"] = "running"
            write_json(ledger_path, ledger)
            record = run_seed(seed, ARM_ORDERS[i], output / "main" / f"seed_{seed}",
                              budget.work_deadline, "overall_budget")
            records.append(record)
            ledger["main"][i]["status"] = "recorded"
            ledger["main"][i]["arms"] = {arm: record["arms"][arm]["status"] for arm in ARMS}
            write_json(ledger_path, ledger)
        # The sole main-grid look, on every selected seed (including all
        # learnability failures, or explicit missing pairs on budget expiry).
        decision = decide(seeds, records, overall_exhausted=budget_hit(records))
    else:
        decision = {"verdict": "UNRESOLVED", "n": 0, "seeds": [], "missing_pairs": [], "comparisons": {},
                    "reasons": [selection["reason"] + "; no main grid was launched"]}
    summary = {"base": base, "cpu": cpu, "scope": SCOPE, "frozen_lines": FROZEN_LINES,
               "pilot": pilot, "selection": selection, "main": records, "decision": decision}
    report = render(summary)
    write_json(output / "results.json", summary)
    (output / "report.md").write_text(report, encoding="utf-8")
    timing = budget.snapshot()
    if timing["wall_seconds"] >= TOTAL_SECONDS or timing["cpu_seconds"] >= TOTAL_SECONDS:
        raise HardBudgetExpired("Overall budget exhausted; no performance verdict is valid")
    write_json(output / "timing.json", timing)
    # This is the authoritative completion marker, finalized only *after*
    # all analysis and output writes clear the budget check.
    ledger["decision"] = decision
    ledger["complete"] = True
    write_json(ledger_path, ledger)
    print(f"{decision['verdict']}; report: {output / 'report.md'}", flush=True)
    return decision


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="explicitly authorize the one frozen run")
    parser.add_argument("--output", type=Path, required=True, help="new directory; must not already exist")
    args = parser.parse_args(argv)
    if not args.execute:
        parser.error("Build-only by default. Use --execute only when authorizing the R7 pilot and grid.")
    output = args.output.resolve()
    budget = Budget()

    def expire(_signum, _frame):
        raise HardBudgetExpired(f"Overall {TOTAL_SECONDS} s cap reached. Partial run is UNRESOLVED")

    prior_handler = signal.signal(signal.SIGALRM, expire)
    # The work cutoff leaves 60 s for the report. An independent hard alarm
    # leaves a final second to terminate our child and preserve the ledger.
    signal.setitimer(signal.ITIMER_REAL, max(0.001, budget.deadline - time.monotonic() - 1.0))
    try:
        run(output, budget)
    except HardBudgetExpired as exc:
        # A durable UNRESOLVED ledger and per-arm records already exist. Do
        # not run another look, replace missing pairs, or start another worker.
        ledger_path = output / "ledger.json"
        if ledger_path.exists():
            ledger = read_json(ledger_path)
            ledger.update(complete=False, decision={"verdict": "UNRESOLVED", "reasons": [str(exc)]})
            write_json(ledger_path, ledger)
        print(str(exc), file=sys.stderr)
        return 2
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prior_handler)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
