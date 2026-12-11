"""Build-only verification: bytes, ASTs, frozen constants and notebook structure.

Does not import NumPy/PyTorch/fixture/worker, generate examples or call any
pilot, training, proposal or decision entry point.
"""
import ast
import json
from math import isclose, sqrt
from pathlib import Path
import subprocess
import sys

from . import protocol as p
from .build_notebook import NOTEBOOK, PACKAGE, ROOT, RUNTIME_MODULES, make_notebook


def function(tree, name):
    return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)


def literal_assignment(tree, name):
    return ast.literal_eval(next(n.value for n in tree.body if isinstance(n, ast.Assign)
                                 and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)))


def calls(tree, name):
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and
            ((isinstance(n.func, ast.Name) and n.func.id == name)
             or (isinstance(n.func, ast.Attribute) and n.func.attr == name))]


def main():
    p.assert_frozen()
    p.verify_base_hashes(ROOT)
    subprocess.run(["git", "-C", str(ROOT), "diff", "--exit-code", p.BASE_COMMIT, "--", p.BASE_DIR], check=True)
    print(f"PASS pinned base commit, {len(p.BASE_HASHES)} Git blob IDs and SHA-256s; original harness unchanged")

    module_paths = sorted((ROOT / PACKAGE).glob("*.py"))
    trees = {}
    for path in module_paths:
        source = path.read_text(encoding="utf-8")
        trees[path.name] = ast.parse(source, filename=str(path))
        compile(source, str(path), "exec")
    assert set(RUNTIME_MODULES) <= set(trees)
    print(f"PASS parsed and compiled {len(trees)} Python modules (without importing the trainer)")

    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4 and notebook["nbformat_minor"] == 5
    assert notebook == make_notebook(ROOT), "Notebook/source drift; rebuild before freezing"
    ids = [cell["id"] for cell in notebook["cells"]]
    assert len(set(ids)) == len(ids) and all(1 <= len(i) <= 64 for i in ids)
    cell_trees = {}
    for cell in notebook["cells"]:
        assert cell["cell_type"] in ("markdown", "code") and isinstance(cell["metadata"], dict)
        source = "".join(cell["source"])
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and cell["outputs"] == []
            cell_trees[cell["id"]] = ast.parse(source, filename=f"{NOTEBOOK.name}:{cell['id']}")
            compile(source, f"{NOTEBOOK.name}:{cell['id']}", "exec")
    assert ids[:2] == ["frozen-rules", "print-frozen-rules"]
    assert list(cell_trees) == ["print-frozen-rules", "pinned-source-bundle", "launch-disabled", "report-only"]
    assert p.FROZEN_TEXT in (ROOT / PACKAGE / "recalibration-note.md").read_text(encoding="utf-8")
    assert p.FROZEN_TEXT in "".join(notebook["cells"][0]["source"])
    first = cell_trees["print-frozen-rules"]
    assert literal_assignment(first, "FROZEN_TEXT") == p.FROZEN_TEXT
    assert literal_assignment(first, "PINNED_BASE_HASHES") == p.BASE_HASHES
    assert literal_assignment(first, "PINNED_BASE_COMMIT") == p.BASE_COMMIT
    assert literal_assignment(first, "PILOT_SEED") == p.PILOT_SEED
    assert literal_assignment(first, "SEEDS_6") == p.SEEDS_6 and literal_assignment(first, "SEEDS_8") == p.SEEDS_8
    assert ast.unparse(first.body[1]) == "print(FROZEN_TEXT)"
    assert ast.unparse(first.body[0].targets[0]) == "FROZEN_TEXT"
    assert p.PILOT_SEED == 181 and p.SEEDS_8 == (191, 193, 197, 199, 211, 223, 227, 229)
    assert {p.PILOT_SEED, *p.SEEDS_8}.isdisjoint({17, 83, 97, 109, 127, 149, 167, 173, 179})
    assert p.B_TRAIN_EXCEPTIONS == 160 and p.B_TRAIN_EXCEPTIONS % 4 == 0
    sample = function(trees["fixture.py"], "sample")
    thinning = next(n for n in sample.body if isinstance(n, ast.If) and "split_name" in ast.unparse(n.test))
    assert ast.unparse(thinning.test) == "phase == 'B' and split_name == 'train'"
    assert "B_TRAIN_EXCEPTIONS" in ast.unparse(thinning)
    assert not calls(thinning, "permutation") and not calls(thinning, "choice")
    print("PASS fresh disjoint grid and B training-only recalibration")
    assert literal_assignment(cell_trees["launch-disabled"], "RUN_R7") is False
    print(f"PASS notebook JSON v4.5, {len(notebook['cells'])} cells, {len(cell_trees)} compiled code cells, all outputs empty")
    print(f"PASS all {len(p.FROZEN_LINES)} frozen lines printed first; exact embedded source bundle and seed/hash pins; launch disabled")

    decision = function(trees["decision.py"], "decide")
    retention_loops = [node for node in ast.walk(decision) if isinstance(node, ast.For)
                       and isinstance(node.iter, ast.Name) and node.iter.id == "RETENTION_ENDPOINTS"]
    assert len(retention_loops) == 1
    retention = ast.unparse(retention_loops[0])
    assert "retention['lower_pp'] >= RETENTION_MARGIN_PP" in retention
    assert "retention['upper_pp'] < RETENTION_MARGIN_PP" in retention
    assert "mean_pp" not in retention
    print("PASS fix 1: all retention PASS checks are 95% LB >= -2 pp (no mean veto)")

    coordinator = function(trees["run.py"], "run")
    seed_calls = calls(coordinator, "run_seed")
    pilot_call = next(n for n in seed_calls if isinstance(n.args[0], ast.Name) and n.args[0].id == "PILOT_SEED")
    assert len(calls(coordinator, "choose_grid")) == len(calls(coordinator, "decide")) == 1
    assert pilot_call.lineno < calls(coordinator, "choose_grid")[0].lineno < calls(coordinator, "decide")[0].lineno
    gate = ast.unparse(function(trees["decision.py"], "choose_grid"))
    for name in ("PILOT_SECONDS", "PILOT_EIGHT_ARM_SECONDS", "TOTAL_SECONDS", "ANALYSIS_RESERVE_SECONDS", "SEEDS_6", "SEEDS_8"):
        assert name in gate
    assert p.PILOT_SECONDS == 288 and p.TOTAL_SECONDS == 3353 and p.ANALYSIS_RESERVE_SECONDS == 60
    assert p.TOTAL_SECONDS <= 0.932 * 3600 and p.TOTAL_SECONDS + 246.2 <= 3600
    assert "self.start + TOTAL_SECONDS" in ast.unparse(function(trees["run.py"], "__init__"))
    assert "CUDA_VISIBLE_DEVICES=''" in ast.unparse(function(trees["run.py"], "worker_env"))
    assert calls(coordinator, "pin_cpu") and calls(trees["run.py"], "setitimer")
    assert calls(coordinator, "print")[0].lineno < pilot_call.lineno
    print("PASS fix 2: excluded pilot before any main grid, CPU only, 288/3353 s caps and analysis reserve")
    factors = {n: p.T_CRITICAL_95[n] / sqrt(n) for n in (6, 8)}
    assert isclose(factors[6], 1.050, abs_tol=0.001) and isclose(factors[8], 0.836, abs_tol=0.001)
    assert p.PILOT_SEED not in p.SEEDS_8 and p.SEEDS_8[:6] == p.SEEDS_6
    interval = ast.unparse(function(trees["decision.py"], "paired_interval"))
    assert "T_CRITICAL_95[n] * sd / sqrt(n)" in interval and "'df': n - 1" in interval
    print(f"PASS fix 3: frozen 8/6 paired seeds; t-interval df=7/5, half-width factors {factors[8]:.6f}/{factors[6]:.6f}")

    proposal = function(trees["worker.py"], "proposals")
    assert [x.arg for x in proposal.args.args] == ["seed", "phase_i", "example_index", "widths"]
    phase_train = function(trees["worker.py"], "train_phase")
    assert len(calls(phase_train, "proposals")) == len(calls(phase_train, "choose")) == 1
    profiles = ast.unparse(function(trees["worker.py"], "width_profiles"))
    assert "RANDOM_PROFILE" in profiles and p.RANDOM_PROFILE == (4,)
    assert 'Counter(shuffled) == Counter(pyramid)' in profiles
    assert "Machine('random'," in ast.unparse(function(trees["worker.py"], "machine"))
    print("PASS fix 4: single variable-width proposal/chooser path; fixed R width and exact H profile shuffle")
    seedseq = calls(proposal, "SeedSequence")
    assert len(seedseq) == 1 and ast.unparse(seedseq[0].args[0]) == "[seed, PROPOSAL_SALT, phase_i, example_index, candidate_index]"
    assert "accepted_by_width" in ast.unparse(phase_train) and "proposed_by_width" in ast.unparse(phase_train)
    assert [sum(p.third_index(i) == k for i in range(p.TRAIN_ROWS)) for k in range(3)] == [334, 333, 333]
    print("PASS fix 5: paired candidate-index RNG; actual width 2/4/6 proposals and accepts by original block third")
    assert p.LEARNABILITY_REQUIRED == {6: 5, 8: 7}
    assert "6.3× distractor reduction (38 → 6)" in p.SCOPE
    print("PASS fix 6: tightened 7/8 or 5/6 random validity and distractor scope")
    assert "torch" not in sys.modules and "numpy" not in sys.modules
    assert "training.experiments.r7_org_bc.worker" not in sys.modules
    print("PASS no learner imports, fixture generation, pilot, grid or notebook execution")


if __name__ == "__main__":
    main()
