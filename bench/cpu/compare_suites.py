"""Compare against the pinned W13c suites by test identity, including collection errors."""
from collections import Counter
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

BASE = "73a692ae007c14fb0b73bbde11adb60e51136fdc"


def results(folder):
    cases = {}
    for suite in ("bench", "pytest"):
        tests = ET.parse(folder / (suite + ".xml")).iter("testcase")
        for row in tests:
            name = "::".join((suite, row.get("classname", ""), row.attrib["name"]))
            if name in cases:
                raise ValueError(f"duplicate test {name}")
            cases[name] = next((k for k in ("failure", "error", "skipped") if row.find(k) is not None), "pass")
        if not any(k.startswith(suite + "::") for k in cases):
            raise ValueError(f"empty suite {suite}")
    return cases


def compare(base, final):
    def failed(cases):
        return {name for name, status in cases.items() if status in {"failure", "error"}}

    added = sorted(final.keys() - base.keys())
    return dict(base=dict(Counter(base.values())), final=dict(Counter(final.values())),
                new_tests=added, new_not_passed=[t for t in added if final[t] != "pass"],
                new_failures=sorted(failed(final) - failed(base)),
                missing=sorted(base.keys() - final.keys()),
                newly_skipped=sorted(t for t in base.keys() & final.keys()
                                     if final[t] == "skipped" and base[t] != "skipped"),
                resolved=sorted(t for t in failed(base) if final.get(t) == "pass"))


def summarize(root):
    base, final = root / "base", root / "final"
    if (base / "commit").read_text().strip() != BASE:
        raise ValueError("wrong suite base")
    cases = results(final)
    report = compare(results(base), cases)
    clock = "::test_uint64_clocks_exact_through_boundary_and_resume"
    report["uint64_exact"] = all(any(name.endswith(f"{clock}[{boundary}]") and status == "pass"
                                     for name, status in cases.items())
                                 for boundary in (2**24, 2**56))
    report.update(base_commit=BASE, revision=(final / "commit").read_text().strip())
    lean = []
    for folder in (base, final):
        output = (folder / "lean.log").read_text()
        if not re.search(r"\d+ passed", output) or "lean suite:" not in output:
            raise ValueError("incomplete lean suite")
        lean.append(sorted(re.findall(r"^(?:FAILED|ERROR) (\S+)", output, re.M)))
    report.update(lean_base=lean[0], lean_final=lean[1],
                  new_lean_failures=sorted(set(lean[1]) - set(lean[0])))
    status = dict(line.split() for line in (final / "status.txt").read_text().splitlines())
    report["native"] = {k: status[k] == "0" for k in ("build", "native", "subset")}
    return report


if __name__ == "__main__":
    root = Path(sys.argv[1])
    report = summarize(root)
    (root / "tests.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
