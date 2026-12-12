#!/usr/bin/env python3
"""Build and run the standalone Linux x86 CPU benchmark."""
from pathlib import Path
import subprocess
import sys

from benchmark_p3 import hardware


def main():
    if not sys.platform.startswith("linux"):
        raise SystemExit("The Colab CPU benchmark requires Linux")
    cpu = hardware()
    flags = cpu["flags"]
    print("CPU model:", cpu["model"], flush=True)
    print("AVX-512 flags:", " ".join(f for f in flags if f.startswith("avx512")),
          flush=True)
    print("VPOPCNTDQ:", "avx512_vpopcntdq" in flags, flush=True)
    here = Path(__file__).resolve().parent
    for cmd in (["make", "clean"], ["make"], ["./cpu_bench", "--check"],
                ["./cpu_bench", "--bench"]):
        print("+", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=here, check=True)


if __name__ == "__main__":
    main()
