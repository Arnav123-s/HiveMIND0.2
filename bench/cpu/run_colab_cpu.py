#!/usr/bin/env python3
"""Build and run the standalone Linux x86 CPU benchmark."""
from pathlib import Path
import subprocess


def main():
    cpu = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    fields = dict(line.split(":", 1) for line in cpu.splitlines() if ":" in line)
    fields = {key.strip(): value.strip() for key, value in fields.items()}
    flags = fields.get("flags", "").split()
    print("CPU model:", fields.get("model name", "unknown"), flush=True)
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
