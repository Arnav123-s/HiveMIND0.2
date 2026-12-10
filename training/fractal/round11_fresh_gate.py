"""Reexecute the historical frozen ensemble (100 original streams).

Reproduction from the verification checkout:
  git clone --depth 1 --branch codex/fractal-round11-ensemble-audit \
    https://github.com/Arnav123-s/HiveMIND0.2.git /tmp/r11gate
  test "$(git -C /tmp/r11gate rev-parse HEAD)" = 820a20cc8e2b6ee8133bb305e558e21682f10a03
  cp training/fractal/round11_fresh_{gate.py,fast.py,fast.cpp} /tmp/r11gate/training/fractal/
  cd /tmp/r11gate
  python -m training.fractal.round11_fresh_gate --output-dir /tmp/r11-original-gate \
      --receipt /tmp/fresh_stream_gate.json --workers 4

The frozen runner and frozen implementation are executed in their actual
historical checkout. The native shim changes only exact integer arithmetic
and DP implementation, not the input, candidate menu/objective, or wire.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import statistics
import sys
from . import round11_ensemble_audit as audit, round11_ensemble_verify as verify
from . import round11_allocate as allocator, round10
from .round11_fresh_fast import accelerated_allocator, counting_candidates


FROZEN_COMMIT = "820a20cc8e2b6ee8133bb305e558e21682f10a03"
FROZEN_CONFIG_COMMIT = "2027e3d38a1ec8bd418ab8f772c6a2eb6e56c091"
SOURCE_DIGEST = "a1bcf160efa2441456cde9cc8f3f688cd5d0b28441b2eba38caf9c8bd9b97612"


def _worker(job):
    # Original runner constructs every menu and solves through the unchanged
    # historical solver and its exact score/noisy/charge/tie policy.
    old = allocator.counting_candidates
    allocator.counting_candidates = counting_candidates
    try:
        with accelerated_allocator():
            return audit._measure_job(job)
    finally:
        allocator.counting_candidates = old


def run(output_dir: Path, receipt: Path, workers: int):
    pin = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if pin != FROZEN_COMMIT:
        raise RuntimeError(f"wrong frozen runner commit: {pin}")
    if subprocess.check_output(["git", "diff", "--name-only"], text=True).strip():
        raise RuntimeError("tracked historical source has changed; stop")
    frozen_path = audit.round11.REPORT_DIR / "fractal_round11_ensemble_audit.json"
    historical = json.loads(frozen_path.read_text())
    assert historical["stream_count"] == audit.STREAM_COUNT == 100
    output_dir.mkdir(parents=True,exist_ok=True)
    jobs = [(i, audit.STANDARD_SEED_START+2*i, audit.WALK_SEED_START+2*i, False, output_dir)
            for i in range(audit.STREAM_COUNT)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(_worker,job) for job in jobs]):
            print("frozen gate", fut.result(),flush=True)
    # Independently regenerate all sources, decode both actual wire envelopes
    # per stream, reframe, score, and recompute aggregate statistics.
    summary=verify.verify_report(input_dir=output_dir)
    rows=[json.loads((output_dir / f"stream_{i:03d}.json").read_text())
          for i in range(audit.STREAM_COUNT)]
    source_digest=round10.digest([row["source_sha256"] for row in rows])
    assert source_digest==SOURCE_DIGEST
    perfect=sum(r["budget"]["scales_retained"]==160 and
                r["budget"]["indexed_bits"]<=2560 for r in rows)
    mean=statistics.mean(r["budget"]["scales_retained"] for r in rows)
    exact_rows=sum(r==prior for r,prior in zip(rows,historical["streams"]))
    field_matches={arm:{field:sum(r[arm][field]==old[arm][field]
                                  for r,old in zip(rows,historical["streams"]))
                        for field in ("scales_retained","indexed_bits","standalone_bits","serialized_hex","sha256")}
                   for arm in ("full","budget")}
    out={"gate_passed": perfect==88 and mean==159.75 and exact_rows==100,
         "perfect_count":perfect, "mean_scales_retained":mean,
         "stream_count":len(rows),"frozen_runner_commit":pin,
         "frozen_configuration_commit":FROZEN_CONFIG_COMMIT,
         "source_digest_list_sha256":source_digest,
         "expected_source_digest_list_sha256":SOURCE_DIGEST,
         "original_historical_receipt_file_sha256":hashlib.sha256(frozen_path.read_bytes()).hexdigest(),
         "historical_receipt_comparison":{"exact_rows":exact_rows,
           "different_stream_indices":[i for i,(r,prior) in enumerate(zip(rows,historical["streams"])) if r!=prior],
           "arm_field_matches":field_matches},
         "python":sys.version,
         "summary":summary,"streams":rows,
         "verification":{"regenerated_sources":100,"decoded_and_evaluated_wire_envelopes":200,
                         "reframed_exactly":200,"verified_by":"historical round11_ensemble_verify.verify_report"},
         "acceleration":"GMP exact arithmetic enumeration; exact fixed-table DP; exact native hybrid cost, original Python search"}
    receipt.parent.mkdir(parents=True,exist_ok=True)
    receipt.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print("GATE", out["gate_passed"], "perfect",perfect,"mean",mean,
          "exact historical rows",exact_rows,flush=True)
    return out["gate_passed"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--receipt",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    if args.workers<1: p.error("workers must be positive")
    sys.exit(0 if run(args.output_dir,args.receipt,args.workers) else 1)


if __name__=="__main__":
    main()
