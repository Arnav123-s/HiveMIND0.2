"""Create a private laptop archive from an explicit source list and verified P3b data."""
import argparse
import hashlib
from pathlib import Path
import zipfile

from checkpoint_inputs import p3b_inputs

ROOT = Path(__file__).resolve().parents[2]
TOP = ("hivemind_standalone.py", "setup_windows.ps1", "setup_unix.sh", "LAPTOP.md", "README.md")
CPU = """
CMakeLists.txt check_hm_cpu.cpp device_plan.cpp device_plan.h laptop_plan.cpp embed_p3b.py dispatch.cpp engine.cpp engine.h
engine_abi.cpp engine_abi.h engine_math.h hm_api.h hm_cpu.cpp hm_cpu.h hm_dispatch.cpp hm_simd.cpp hm_simd.h
hm_update.cpp hm_update.h infer_main.cpp kernel.cpp kernel.h kernel_avx2.cpp kernel_neon.cpp
kernel_scalar.cpp msvc_cpu.h native_platform.h native_workspace.h pack_avx2.cpp
xnor16_avx2.cpp xnor_tiles.inc checkpoint_inputs.py cpu_steal.py engine_b.py p3_engine.py
p3_reference.py p3b_gate.py portable.py setup_laptop.py sr3-laptop.py standalone.py update_kernels.py
""".split()
TRAIN = "full48.py full48_snapshot.py ondevice.py store_io.py k26.py subspace_ns3.py train.py update_store.py".split()
P3B = "eval_slice.bin fp32_tensors.npz hashes.txt packed_weights.bin run.py scales.json summary.json".split()
WINDOWS = ("binary_engine.exe", "libengine_b.dll", "libhm_cpu.dll")


def package(export, output, windows=None):
    p3b_inputs(export)
    files = {name: ROOT / name for name in TOP}
    for directory, names in (("bench/cpu", CPU), ("training/experiments", TRAIN)):
        for name in names:
            files[f"{directory}/{name}"] = ROOT / directory / name
    for suffix in P3B:
        files["p3b/p3b_" + suffix] = export / ("p3b_" + suffix)
    if windows:
        for name in WINDOWS:
            files["bench/cpu/" + name] = windows / name
    with zipfile.ZipFile(output, "x", zipfile.ZIP_DEFLATED) as archive:
        checksums = []
        for name, source in sorted(files.items()):
            data = source.read_bytes()
            checksums.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
            entry = zipfile.ZipInfo("HiveMIND/" + name)
            entry.external_attr = (0o100700 if name == "setup_unix.sh" else 0o100600) << 16
            archive.writestr(entry, data, zipfile.ZIP_DEFLATED)
        archive.writestr(zipfile.ZipInfo("HiveMIND/SHA256SUMS.txt"), "".join(checksums))
    with zipfile.ZipFile(output) as archive:
        if archive.testzip():
            raise ValueError("archive integrity check failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--windows", type=Path, help="optional directory with tested x64 binaries")
    args = parser.parse_args()
    package(args.export, args.output, args.windows)
