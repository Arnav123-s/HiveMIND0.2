"""Materialize only the registered upstream files, outside the checkout."""
import hashlib
import os
from pathlib import Path
import subprocess
import urllib.request

HERE = Path(__file__).resolve().parent
TRAIN = "training/experiments/"
CPU = "bench/cpu/"
PINS = {
    "d2504bd18a9e3daea19390fd52615a4c3f104c80": (
        "codex/chassis-steps-mode", TRAIN, "train.py", "train"),
    "a892d0747f0e7b2d2aba0c06590d3c2b1a408e5b": (
        "core/k13-switch-retention", TRAIN,
        "k13/__init__.py k13/data.py k13/config.py k13/verdict.py core_k11_corpus_manifest.json", "train"),
    "0f5f17475dfc8895d1cd4d3c9e96122e31e3bfe2": (
        "codex/speed-w2-cpu-engine", CPU,
        "p3_engine.py p3_reference.py checkpoint_inputs.py hm_cpu.cpp hm_cpu.h kernel.h", "python"),
    "9b43f4ff4cad7a5b48da0eecd4fd5d6a661ce721": (
        "speed/w2b-cpu-engine", CPU, "engine.cpp engine.h kernel.cpp kernel.h kernel_scalar.cpp", "cpp"),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def inputs():
    """Use exact Git objects, including when branch tips advance."""
    git = ["git", "-C", str(HERE)]
    for commit, (branch, prefix, names, subdir) in PINS.items():
        if subprocess.run(git + ["cat-file", "-e", commit + "^{commit}"],
                          stderr=subprocess.DEVNULL).returncode:
            subprocess.run(git + ["fetch", "--no-tags", "origin", branch], check=True)
        for name in names.split():
            data = subprocess.check_output(git + ["show", commit + ":" + prefix + name])
            yield subdir + "/" + name, data


def code():
    for path in sorted(HERE.iterdir()):
        if path.suffix in (".py", ".h", ".cpp"):
            yield path.name, path.read_bytes()


def prepare(root):
    contents = dict(inputs())
    for rel, data in contents.items():
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    os.environ["PYTHONPATH"] = os.pathsep.join(str(root / d) for d in ("train", "python"))
    os.environ["K20_TEMP"] = str(root)
    from sys import path
    import importlib
    importlib.invalidate_caches()
    path.insert(0, str(root / "train"))
    from k13 import config
    os.environ.pop("K13_MANIFEST", None)
    if not os.getenv("K13_ARCHIVE"):
        archive = root / "gutenberg.zip"
        urllib.request.urlretrieve(config.ARCHIVE_URL, archive)
        os.environ["K13_ARCHIVE"] = str(archive)
    if sha(Path(os.environ["K13_ARCHIVE"]).read_bytes()) != config.ARCHIVE_SHA:
        raise ValueError("incorrect Gutenberg ZIP")
    return {name: sha(data) for name, data in [*contents.items(), *code()]}


def build(root):
    subprocess.run(["g++", "-std=c++17", "-O3", "-shared", "-fPIC",
                    HERE / "suffix.cpp", "-o", root / "suffix.so"], check=True)


def compile_engines(root):
    cpp = root / "cpp"
    cxx = ["g++", "-O3", "-std=c++17", "-fopenmp"]
    subprocess.run(cxx + ["-fPIC", "-shared", "hm_cpu.cpp", "-o", "libhm_cpu.so"],
                   cwd=root / "python", check=True)
    subprocess.run(cxx + ["-mavx512f", "-mavx512vpopcntdq", "-c", "kernel.cpp"],
                   cwd=cpp, check=True)
    subprocess.run(cxx + ["-I.", "engine.cpp", "kernel_scalar.cpp", "kernel.o",
                          HERE / "decode.cpp", "-o", root / "decode"], cwd=cpp, check=True)
