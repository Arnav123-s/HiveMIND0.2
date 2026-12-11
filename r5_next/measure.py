"""Bounded R5 evaluation launcher (no action without an explicit mode).

Registered runs need the public sealed panel commitments and private escrow
key, regenerate exactly that panel under the cap, then score each look once.
The development-qualification mode is restricted to 30800--30809 and runs
both increments for cost qualification, without a registered verdict.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from budget import bounded, CAP_SECONDS, RESERVE_SECONDS
from common import (ROOT, UNRESOLVED, EXPECTED_COUNTS, require, digest, sha,
                    read_json, write_json_new, write_new, private_dir,
                    single_cpu_environment, cpu_seconds, json_bytes)
from evidence import KEY_NAME, PACKETS_NAME
from release import verify_release
from decision import two_look


def cmd(script, *args):
    return [sys.executable, "-B", str(ROOT / script), *map(str, args)]


def checked(script, *args):
    subprocess.run(cmd(script, *args), cwd=ROOT, check=True, close_fds=True)


def worker(args):
    require(os.environ.get("R5_BOUNDED_WORKER") == "1" and len(os.sched_getaffinity(0)) == 1,
            "worker may only run beneath the single-core budget supervisor")
    verify_release(args.manifest_sha)
    output = args.output
    custody, runner = output / "custodian", output / "runner"
    commitment, panel = output / "key-commitment.json", output / "panel.json"
    audit_path, decisions_dir = output / "audit.json", output / "decisions"
    if args.mode == "qualification":
        # No operator-supplied keys/seeds are accepted for qualification.
        require(args.key_file is None and args.commitment is None and args.panel is None,
                "qualification cannot access registered inputs")
        checked("truthset_builder.py", "seal", "--profile", "qualification",
                "--custody", custody, "--commitment", commitment, "--manifest-sha", args.manifest_sha)
    else:
        require(args.execute_registered and args.key_file is not None and
                args.commitment is not None and args.panel is not None,
                "registered launch requires explicit authorization and sealed artifacts")
        # Reconstruct the identical preregistered panel *inside* this CPU cap.
        require(not args.key_file.resolve().is_relative_to(ROOT.parent) and
                args.key_file.stat().st_mode & 0o077 == 0 and
                args.key_file.parent.stat().st_mode & 0o077 == 0,
                "escrow key must be private and outside Git")
        c = read_json(args.commitment)
        p = read_json(args.panel)
        require(c["profile"] == p["profile"] == "registered" and
                c["manifest_sha256"] == p["manifest_sha256"] == args.manifest_sha and
                digest(args.commitment) == p["key_commitment_sha256"] and
                digest(args.key_file) == c["key_sha256"] == p["key_sha256"],
                "registered seals mismatch")
        private_dir(custody)
        write_new(custody / KEY_NAME, args.key_file.read_bytes())
        write_new(commitment, args.commitment.read_bytes(), 0o644)
    checked("truthset_builder.py", "build", "--custody", custody, "--runner", runner,
            "--commitment", commitment, "--panel", panel)
    if args.mode == "registered":
        require(panel.read_bytes() == args.panel.read_bytes(), "registered panel regeneration differs")
    checked("truth_audit.py", "--custody", custody, "--runner", runner,
            "--commitment", commitment, "--panel", panel, "--output", audit_path)
    a = read_json(audit_path)
    require(a["status"] == "PASS" and a["panel_sha256"] == digest(panel) and
            a["manifest_sha256"] == args.manifest_sha and not a["checker_imported"],
            "pre-scoring source audit failed")
    audit_sha = digest(audit_path)
    p = read_json(panel)
    # Runner gets packet path and public digests ONLY. Its child gets just
    # frozen code/model and the 128-byte input pipe. No key/truth filenames.
    proc = subprocess.Popen(cmd("score_runner.py", "--manifest-sha", args.manifest_sha,
                                "--packets", runner/PACKETS_NAME, "--packets-sha",
                                p["packets_sha256"], "--output", decisions_dir),
                            cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, close_fds=True, bufsize=1)
    commits, scored = [], []
    try:
        require(proc.stdout.readline() == "READY\n", "blinded runner failed to start")

        def score_and_join(look):
            proc.stdin.write(f"{look}\n")
            proc.stdin.flush()
            committed = json.loads(proc.stdout.readline())
            require(committed["look_increment"] == look and
                    committed["calls_cumulative"] == sum(EXPECTED_COUNTS[:look]),
                    "runner did not commit complete increment")
            commits.append(committed["commit_sha256"])
            scored.append(committed["calls_cumulative"])
            report_path = output / f"look{look}.json"
            commitment_args = [arg for h in commits for arg in ("--commit", h)]
            checked("decision.py", "--look", look, "--custody", custody, "--runner", runner,
                    "--panel", panel, "--audit", audit_path, "--audit-sha", audit_sha,
                    "--decisions", decisions_dir, "--manifest-sha", args.manifest_sha,
                    "--output", report_path, *commitment_args)
            return read_json(report_path)

        looks, verdict = two_look(score_and_join, qualification=args.mode == "qualification")
        proc.stdin.write("stop\n")
        proc.stdin.flush()
        proc.stdin.close()
        require(proc.wait() == 0, "blinded runner ended in error")
        require(proc.stdout.read() == "", "unexpected extra runner output")
        verify_release(args.manifest_sha)
        require(digest(audit_path) == audit_sha, "audit changed during scoring")
        result = {"status": "COMPLETE", "profile": args.mode,
                  "manifest_sha256": args.manifest_sha, "panel_sha256": digest(panel),
                  "source_audit_sha256": audit_sha, "checker_calls": scored[-1],
                  "look_call_checkpoints": scored,
                  "decision_commitments": commits, **verdict}
        if args.mode == "registered":
            result["looks"] = looks
        else:
            result["note"] = "Disjoint development cost qualification; not a registered measurement."
        # Scientific result is tentative until the supervisor's CPU receipt
        # declares a complete, valid, in-budget run.
        write_json_new(output / "worker-result.json", result)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        for f in (proc.stdin, proc.stdout):
            if not f.closed:
                f.close()


def supervise(args):
    # Output is always a new directory, to forbid accidental look reuse.
    private_dir(args.output)
    env = single_cpu_environment()
    env["R5_BOUNDED_WORKER"] = "1"
    flags = ["--mode", args.mode, "--manifest-sha", args.manifest_sha,
             "--output", str(args.output), "--internal-worker"]
    for name in ("key_file", "commitment", "panel"):
        value = getattr(args, name)
        if value is not None:
            flags += ["--"+name.replace("_", "-"), str(value)]
    if args.execute_registered:
        flags.append("--execute-registered")
    receipt = bounded(cmd("measure.py", *flags), args.output/"execution.log", env=env)
    result_path = args.output/"worker-result.json"
    if receipt["cap_hit"] or receipt["exit_code"] != 0 or not result_path.is_file():
        result = {"status": UNRESOLVED, "profile": args.mode, "checker_verdict": UNRESOLVED,
                  "recall_transfer": UNRESOLVED, "reason": receipt["shutdown_reason"] or
                  "missing artifact, integrity error or incomplete look (see execution.log)"}
    else:
        result = read_json(result_path)
    # Serialize the authoritative science report BEFORE the final CPU sample.
    report = dict(result)
    write_json_new(args.output / "report.json", report)
    receipt["aggregate_cpu_seconds"] = cpu_seconds()
    receipt["within_hard_cpu_cap"] = receipt["aggregate_cpu_seconds"] <= CAP_SECONDS
    if receipt["aggregate_cpu_seconds"] >= CAP_SECONDS-RESERVE_SECONDS:
        receipt["cap_hit"] = True
        receipt["shutdown_reason"] = "shutdown reserve used during final reporting"
    if receipt["cap_hit"]:
        result = {"status": UNRESOLVED, "profile": args.mode, "checker_verdict": UNRESOLVED,
                  "recall_transfer": UNRESOLVED, "reason": receipt["shutdown_reason"]}
    final = {"result": result, "cpu_receipt": receipt,
             "authoritative": True, "report_sha256": digest(args.output / "report.json"),
             "note": "CPU sample includes report writing; reserve covers final receipt and shutdown."}
    write_json_new(args.output / "run-receipt.json", final)
    print(json.dumps(final, indent=2, ensure_ascii=False), flush=True)
    # The final receipt, not any partial look or worker result, is authoritative.
    require(cpu_seconds() <= CAP_SECONDS, "hard cap exceeded during receipt serialization")
    return 0 if result["status"] == "COMPLETE" else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("registered", "qualification"), required=True)
    p.add_argument("--manifest-sha", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--execute-registered", action="store_true")
    for name in ("key-file", "commitment", "panel"):
        p.add_argument("--"+name, type=Path)
    p.add_argument("--internal-worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    args.output = args.output.resolve()
    for name in ("key_file", "commitment", "panel"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.resolve())
    require(not args.output.is_relative_to(ROOT.parent), "run output must be outside Git")
    require(args.mode != "registered" or args.execute_registered,
            "NOT RUN: explicit --execute-registered required")
    if args.internal_worker:
        worker(args)
    else:
        sys.exit(supervise(args))


if __name__ == "__main__":
    main()
