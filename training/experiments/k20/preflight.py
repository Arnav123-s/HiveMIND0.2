"""Require live training, exact oracles, measured costs and two-lane pilots."""
import ast
import json
import math
import subprocess
import sys

import protocol as p
import scale
from protocol import check
from sources import HERE


def validate(result, cores):
    unit = result["unit"]
    count = sum(isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
                for file in ("checks.py", "test_decision.py")
                for node in ast.walk(ast.parse((HERE/file).read_text())))
    check(count == unit["count"] and count >= 23 and unit["on_step30"] != unit["off_step30"],
          "missing tests or inactive mechanism")
    small = unit["small"]
    p.ceiling(small)
    for name in ("text", "forward"):
        a, b = small["seconds"][name]
        p.ratio(b, a, "small "+name)
    check(result["projection"] == p.projection(result["pilots"], cores), "projection mismatch")
    full = result["full"]
    p.memory(full["rows"])
    a, b = full["rows"]
    check(full["allocator_increment"] == b["allocator_sample_peak"]-a["allocator_sample_peak"]
          <= p.EXTRA, "allocator increment")
    for key in ("train_s", "forward_s"):
        for i, row in enumerate((a, b)):
            check(row["treatment"] is bool(i) and len(row[key]) == (6 if key == "train_s" else 34) and
                  all(map(p.positive, row[key])), "full-width steps")
        check(full[key] == p.ratio(sum(b[key][2:]), sum(a[key][2:]), key), "full-width ratio")
    check(result["b"]["packed_sha256"] == a["checkpoint_sha256"] and
          result["b"]["backend"] == "scalar" and result["b"]["invalidation"]
          and result["b"]["bitplanes"] == 24 and result["a"]["exact_dense"], "scalar export")
    cross = result["cross"]
    check(len(cross["common_sha256"]) == 64 and cross["changed"] > 0, "common-logit parity")
    for backend in ("a", "b"):
        engine = result[backend]
        p.memory(engine["memory"])
        check(engine["exact_cache"] and engine["causal"] and engine["reset"], "parity or causality")
        check(0 <= engine["max_error_L480"] <= (1e-5 if backend == "a" else 0.), "cache drift")
        for side in ("0", "1"):
            row = cross[backend+side]
            check(row["argmax_matches"] == 512 and 0 <= row["max_abs"] <= 1e-4,
                  f"native PyTorch comparison {backend}{side}: {row}")
        for name, tokens in (("prefill", 512), ("decode", 32)):
            cost = engine[name]
            check(cost["tokens_per_run"] == tokens and cost["rounds"] == (4 if backend=="a" else 2),
                  "unbalanced packed timing")
            for times, key in zip(cost["blocks_s"], ("control_s", "treatment_s"), strict=True):
                check(len(times) == cost["rounds"] and all(map(p.positive, times)) and
                      math.isclose(sum(times), cost[key]), "packed samples")
            check(math.isclose(cost["ratio"], p.ratio(cost["treatment_s"], cost["control_s"],
                                                      backend+" "+name)), "packed ratio")
    return result


def run(root, cores, pairs):
    def measure(script, cwd=HERE):
        return json.loads(subprocess.check_output(
            ["taskset", "-c", str(cores[0]), sys.executable, HERE/script], cwd=cwd))
    unit = measure("checks.py")
    print("unit", unit, file=sys.stderr, flush=True)
    pilots = pairs(cores)
    projection = p.projection(pilots, cores)
    print("pilots", pilots, "projection", projection, file=sys.stderr, flush=True)
    results = scale.run(root, cores[0])
    subprocess.run(["./decode", "common"], cwd=root, check=True)
    results.update(cross=measure("cross.py", root), unit=unit, pilots=pilots, projection=projection)
    print("cross", results["cross"], file=sys.stderr, flush=True)
    return validate(results, cores)
