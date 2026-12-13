"""Bootstrap the private laptop environment. Only setup needs package downloads."""
import argparse
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
import tempfile
import venv

from checkpoint_inputs import p3b_inputs, sha256_file

CPU = Path(__file__).resolve().parent
ROOT = CPU.parents[1]
ENV = ROOT / ".venv-laptop"
WINDOWS = sys.platform == "win32"
BIN = ENV / ("Scripts" if WINDOWS else "bin")
PYTHON = BIN / ("python.exe" if WINDOWS else "python")
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"


def call(*cmd):
    subprocess.run(cmd, check=True)


def build(verified, export=None):
    # Only the release archive ships prebuilt Windows files. Repository setups
    # build from source, even if stale DLLs exist from an earlier local build.
    files = {"bench/cpu/" + name for name in ("binary_engine.exe", "libengine_b.dll", "libhm_cpu.dll")}
    if WINDOWS and files <= verified:
        call(CPU / "binary_engine.exe", "--self-test")
        return
    call(PYTHON, "-m", "pip", "install", "cmake>=3.20,<5")
    cmake = BIN / ("cmake.exe" if WINDOWS else "cmake")
    ctest = BIN / ("ctest.exe" if WINDOWS else "ctest")
    with tempfile.TemporaryDirectory() as tmp:
        call(cmake, "-S", CPU, "-B", tmp, "-DCMAKE_BUILD_TYPE=Release",
             f"-DP3B={export or ROOT / 'p3b'}", f"-DPython3_EXECUTABLE={PYTHON}")
        call(cmake, "--build", tmp, "--config", "Release", "--parallel", "4")
        call(ctest, "--test-dir", tmp, "-C", "Release", "--output-on-failure")
        call(cmake, "--install", tmp, "--config", "Release", "--prefix", CPU)


def launch(args):
    cmd = [str(PYTHON), str(ROOT / "hivemind_standalone.py"), *args]
    if not WINDOWS:
        os.execv(cmd[0], cmd)
    # Console Ctrl-C reaches both processes. Let the child finish publishing
    # its checkpoint before the setup parent exits.
    child = subprocess.Popen(cmd)
    while True:
        try:
            return child.wait()
        except KeyboardInterrupt:
            continue


def main():
    if WINDOWS and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if sys.version_info[:2] not in ((3, 12), (3, 13)) or struct.calcsize("P") != 8:
        raise SystemExit("Use 64-bit Python 3.12 or 3.13. Set PYTHON to select the executable.")
    if sys.platform == "darwin" and platform.machine() != "arm64":
        raise SystemExit("PyTorch 2.15 on macOS requires Apple silicon and native arm64 Python.")
    if WINDOWS and platform.machine().lower() not in ("amd64", "x86_64"):
        raise SystemExit("Use a Windows x86-64 laptop.")
    manifest = ROOT / "SHA256SUMS.txt"
    verified = set()
    if manifest.is_file():
        for row in manifest.read_text(encoding="utf-8").splitlines():
            digest, name = row.split("  ", 1)
            if sha256_file(ROOT / name) != digest:
                raise SystemExit(f"Package checksum mismatch for {name}. Extract a fresh copy.")
            verified.add(name)
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--export", type=Path, default=os.environ.get("P3B", ROOT / "p3b"))
    args, _ = parser.parse_known_args()
    p3b_inputs(args.export)
    if not PYTHON.is_file():
        venv.create(ENV, with_pip=True)
    os.environ.update(PIP_DISABLE_PIP_VERSION_CHECK="1", PYTHONUTF8="1",
                      OMP_WAIT_POLICY="PASSIVE", OPENBLAS_NUM_THREADS="1")
    if WINDOWS:
        # PyTorch includes this venv path in its DLL search. A fresh Windows
        # installation may lack the VC++ threads runtime. Avoid a system install.
        dlls = ENV / "Library" / "bin"
        if not (dlls / "vcruntime140_threads.dll").is_file():
            call(PYTHON, "-m", "pip", "install", "--target", dlls, "--no-deps",
                 "msvc-runtime==14.51.36231")
    call(PYTHON, "-m", "pip", "install", "torch==2.15.0", "--index-url", TORCH_INDEX)
    call(PYTHON, "-m", "pip", "install", "numpy==2.3.5", "orjson==3.13.0", "psutil==7.2.2")
    build(verified, args.export.resolve())
    call(PYTHON, "-c", f"import sys; sys.path.insert(0, {str(CPU)!r}); "
         "import torch; from engine_b import _library; from p3_engine import NativeLibrary; _library(); NativeLibrary()")
    print(f'Local setup complete. Run "{PYTHON}" "{ROOT / "hivemind_standalone.py"}" chat', flush=True)
    if len(sys.argv) > 1:
        return launch(sys.argv[1:])


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Setup failed. {exc}")
