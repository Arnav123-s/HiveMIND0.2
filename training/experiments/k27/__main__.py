"""Local PREFLIGHT and one-seed PILOT only. Run from the repository root."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from xml.etree import ElementTree

from .data import ARCHIVE_SHA, load
from .decision import decide, require

EXPECTED = {"data": 6, "decision": 26, "fingerprint": 19, "pilot": 9, "replay": 9}


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def inventory(xml):
    cases = ElementTree.parse(xml).findall(".//testcase")
    require(all(len(case) == 0 for case in cases), "failed, skipped or incomplete test")
    names = {k: f"tests.test_k27_{k}" for k in EXPECTED}
    counts = {k: sum(t.get("classname") == name for t in cases) for k, name in names.items()}
    require(counts == EXPECTED and len(cases) == sum(EXPECTED.values()), "unexpected test count")
    return counts


def preflight(archive, out):
    tests = sorted(Path("tests").glob("test_k27*.py"))
    require(set(tests) == {Path(f"tests/test_k27_{k}.py") for k in EXPECTED}, "test inventory")
    here = Path("training/experiments/k27")
    sources = [*tests, *here.glob("*.py"), here.parent / "train.py", here.parent / "update_store.py",
               Path("requirements.txt")]
    hashes = {str(p): sha256(p.read_bytes()).hexdigest() for p in sources}
    xml = out / "tests.xml"
    with (out / "preflight.log").open("w") as log:
        subprocess.run([sys.executable, "-m", "pytest", "-v", "--tb=short", "-p", "no:cacheprovider",
                        f"--junitxml={xml}", *map(str, tests)], stdout=log, stderr=subprocess.STDOUT,
                       check=True, env=dict(os.environ, K27_ARCHIVE=str(archive),
                                            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTEST_ADDOPTS=""))
    counts = inventory(xml)
    report = dict(passed=sum(counts.values()), skipped=0, counts=counts, sources=hashes,
                  archive=ARCHIVE_SHA, python=platform.python_version())
    write(out / "preflight.json", report)
    print(f"K27 preflight {report['passed']}/{sum(EXPECTED.values())} passed, zero skips", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["PREFLIGHT", "PILOT"])
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first", type=Path, help="prior PREFLIGHT directory, required for PILOT")
    args = parser.parse_args()
    if args.mode == "PILOT" and not args.first:
        parser.error("PILOT needs --first")
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1")
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    args.out.mkdir(parents=True, exist_ok=False)
    check = preflight(args.archive.resolve(), args.out)
    if args.mode == "PREFLIGHT":
        return
    require(json.loads((args.first / "preflight.json").read_text()) == check
            and inventory(args.first / "tests.xml") == check["counts"], "preflight mismatch")

    from .pilot import run_pair, torch
    start = time.monotonic()
    sessions, panels = load(args.archive)
    pair = run_pair(sessions, panels)
    write(args.out / "arms.json", pair)
    result = decide(pair, sessions, panels)
    parent = resource.getrusage(resource.RUSAGE_SELF)
    result.update(wall_s=time.monotonic()-start, cpu=cpu, torch=str(torch.__version__),
                  parent_peak_bytes=parent.ru_maxrss * 1024, host=platform.platform())
    write(args.out / "pilot.json", result)
    print(json.dumps(result, indent=2))
    require("arms" in result, "malformed pilot receipts")


if __name__ == "__main__":
    main()
