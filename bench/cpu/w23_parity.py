"""Replay prompt and training inputs against c558b5c before and after FP32 scaling."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from p3b_gate import HASHES, prepare

BASE = "c558b5c4bd7e6889a369e48f90d2afcf904586b4"
HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.base, text=True).strip() != BASE:
        parser.error("expected clean c558b5c worktree")
    cpu = args.base.resolve() / "bench/cpu"
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "bench/cpu"], cwd=args.base, check=True)
    # Replay calls the old pack, GEMM and XNOR functions in-process. Confirm
    # these really are the base sources, independently of the new dispatcher.
    for name in ("kernel_scalar.cpp", "kernel_avx2.cpp", "pack_avx2.cpp", "xnor16_avx2.cpp",
                 "kernel.cpp", "xnor_tiles.inc"):
        if (cpu / name).read_bytes() != (HERE / name).read_bytes():
            raise RuntimeError(f"changed reference kernel {name}")
    sys.path.insert(0, str(cpu))
    from engine_b import EngineB

    prompt = (args.export / "p3b_eval_slice.bin").read_bytes()[:512]
    source = (args.base / "README.md").read_bytes()[4096:5121]
    cases = [("prompt", prompt[:m]) for m in (1, 4, 7, 8, 16, 17, 31, 32, 33, 63, 128, 256, 512)]
    cases += [(f"window-{i}", source[128*i:128*(i+1)]) for i in range(8)]
    rows = []
    with tempfile.TemporaryDirectory() as tmp, EngineB(
            args.export, threads=args.threads, backend="avx512") as base:
        shared = Path(tmp) / "shared.bin"
        prepare(args.export, shared)
        cmd = [HERE / "replay_prefill", args.export / "p3b_packed_weights.bin",
               args.export / "p3b_scales.json", shared, str(args.threads)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            for label, data in cases:
                proc.stdin.write(f"{len(data)}\n".encode() + data)
                proc.stdin.flush()
                original = base.forward(data)
                output = proc.stdout.read(original.nbytes)
                if output != original.tobytes() or not np.isfinite(original).all():
                    raise RuntimeError(f"replay failed at {label} length {len(data)}")
                row = dict(case=label, length=len(data), dots=len(data)*12*9*768,
                           differences=0, max_abs_logit=0., sha256=hashlib.sha256(output).hexdigest())
                print(row, flush=True)
                rows.append(row)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("replay failed")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    report = dict(base=BASE, candidate=head, hashes=HASHES, paths=["scalar", "avx2", "avx512"],
                  dots_per_path=sum(r["dots"] for r in rows), cases=rows)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
