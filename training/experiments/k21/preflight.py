"""Require the entire test inventory, two live timing pairs and a full-size exercise."""
import ast
import json
import subprocess
import sys

import pairs
import protocol as p
from protocol import check
from sources import HERE
import width

LIVE = ["paired_timing_977", "paired_timing_983", "full_width_768"]


def validate(result, core):
    expected = sorted(n.name for file in ("checks.py", "test_decision.py", "test_protocol.py")
                      for n in ast.walk(ast.parse((HERE/file).read_text()))
                      if isinstance(n, ast.FunctionDef) and n.name.startswith("test_"))
    unit = result["unit"]
    check(len(expected) == len(set(expected)) == unit["passed"] == 29 and unit["tests"] == expected
          and result["skipped"] == unit["skipped"] == 0 and result["live"] == LIVE
          and result["passed"] == len(expected) + len(LIVE), "incomplete preflight")
    check(unit["on"]["bits"] != unit["off"]["bits"] and
          unit["on"]["state"] != unit["off"]["state"], "inactive update")
    check(result["projection"] == p.projection(result["pilots"], core), "projection drift")
    check(result["full"]["core"] == core, "full width CPU")
    width.validate(result["full"])
    return result


def run(core):
    unit = json.loads(subprocess.check_output(["taskset", "-c", str(core), sys.executable,
                                               HERE/"checks.py"], timeout=300))
    pilots = [pairs.run(seed, order, core, pilot=True) for seed, order in p.PILOT]
    projection = p.projection(pilots, core)
    print("training-only projection", projection, file=sys.stderr, flush=True)
    full = width.run(core)
    print("full width", full["ratios"], file=sys.stderr, flush=True)
    return validate(dict(unit=unit, pilots=pilots, projection=projection, full=full, live=LIVE,
                         passed=unit["passed"]+len(LIVE), skipped=unit["skipped"]), core)
