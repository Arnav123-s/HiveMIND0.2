#!/usr/bin/env python3
"""Clone, build and run the standalone BMMA benchmark on a Colab T4."""
import subprocess
import tempfile
from pathlib import Path

REPO = "https://github.com/Arnav123-s/HiveMIND0.2.git"
BRANCH = "codex/kernel-bench-gpu-round8"


def run(*args, cwd=None):
    print("+", " ".join(map(str, args)), flush=True)
    subprocess.run(args, cwd=cwd, check=True)


def main():
    run("nvidia-smi")
    models = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).strip()
    print(f"GPU model: {models}", flush=True)
    if "T4" not in models:
        raise SystemExit("Select a T4 GPU runtime before running this benchmark.")
    run("nvcc", "--version")
    with tempfile.TemporaryDirectory(prefix="hivemind-bmma-") as tmp:
        repo = Path(tmp) / "repo"
        run("git", "clone", "--depth", "1", "--branch", BRANCH, REPO, str(repo))
        run("git", "rev-parse", "HEAD", cwd=repo)
        bench = repo / "bench/gpu"
        run("bash", "build.sh", "NVCCFLAGS=-O3 -arch=sm_75 -std=c++17 -Xptxas=-v", cwd=bench)
        run("./bmma_bench", "--check-only", cwd=bench)
        run("./bmma_bench", "--m", "4096", "--n", "4096", "--k", "4096",
            "--warmup", "20", "--iterations", "100", cwd=bench)
    print(f"GPU model: {models}", flush=True)


if __name__ == "__main__":
    main()
