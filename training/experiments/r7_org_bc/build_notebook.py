"""Build the portable, unexecuted R7 notebook from the frozen source files.

This is a packaging command only: it imports no learner, generates no fixture,
and starts no worker. The notebook itself can be uploaded without a checkout.
"""
import hashlib
import json
from pathlib import Path
from pprint import pformat

from . import protocol as p

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = "training/experiments/r7_org_bc"
NOTEBOOK = ROOT / PACKAGE / "r7_org_bc.ipynb"
RUNTIME_MODULES = ("__init__.py", "protocol.py", "records.py", "fixture.py", "worker.py", "decision.py", "report.py", "run.py")


def bundle(root):
    paths = ["training/__init__.py", *[f"{p.BASE_DIR}/{name}" for name in p.BASE_HASHES],
             *[f"{PACKAGE}/{name}" for name in RUNTIME_MODULES]]
    return {path: (root / path).read_bytes().decode("utf-8") for path in paths}


def markdown(cell_id, source):
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": source.splitlines(keepends=True)}


def code(cell_id, source):
    return {"cell_type": "code", "id": cell_id, "metadata": {}, "execution_count": None,
            "outputs": [], "source": source.splitlines(keepends=True)}


def make_notebook(root):
    root = Path(root)
    sources = bundle(root)
    hashes = {path: hashlib.sha256(source.encode("utf-8")).hexdigest() for path, source in sources.items()}
    header = "# R7 — Scheduled placement during B/C (recalibrated CPU test)\n\n" \
             "## Frozen validity and decision lines (verbatim)\n\n" + p.FROZEN_TEXT + "\n\n## Scope\n\n" + p.SCOPE
    freeze_cell = f'''# Print the frozen lines before materializing sources or launching anything.
FROZEN_TEXT = {p.FROZEN_TEXT!r}
print(FROZEN_TEXT)

PINNED_BASE_COMMIT = {p.BASE_COMMIT!r}
PINNED_BASE_HASHES = {pformat(p.BASE_HASHES, width=108, sort_dicts=False)}
PILOT_SEED = {p.PILOT_SEED}
SEEDS_6 = {p.SEEDS_6!r}
SEEDS_8 = {p.SEEDS_8!r}
assert SEEDS_8[:6] == SEEDS_6 and len(set((PILOT_SEED, *SEEDS_8))) == 9
assert set((PILOT_SEED, *SEEDS_8)).isdisjoint((17, 83, 97, 109, 127, 149, 167, 173, 179))
print("Excluded pilot", PILOT_SEED, "main", SEEDS_8, "fallback", SEEDS_6)
assert PINNED_BASE_COMMIT == "0280e1adb7178a418d8508bb14fea0ec1e47cb54"
'''
    method = f'''## Fixed implementation and analysis

- Original pinned v3 `switch_org.machine.Machine`, CPU only, single thread, four classes and unweighted append-only integer votes. The 32-wire fixture preserves the original motifs and selector conditioning. Only B training prevalence changes, from 300 to {p.B_TRAIN_EXCEPTIONS} exceptions (40 per class), with 30 guard and 60 assessment exceptions as before. Train 1,000 / guard 100 / assessment 200 independent rows per phase; 128 candidates per mistaken row; 3,000 accepted votes maximum across A/B/C. Assessment labels are never in the learner's label tensor.
- Train A once per seed with width list `[4]`, then restore its exact switch/vote state for **R** (width list `[4]`), **P** (3:1:1, 1:3:1, 1:1:3 profiles for 2/4/6), and **H** (the same 1,000 complete row profiles shuffled within B and within C independently). Thirds use the pinned formula `min(2, 3*example_index//1000)` (334/333/333 rows). All use the same candidate function and guard/acceptance engine. Candidate seed key: `(paired seed, 911, phase index, example index, candidate index)`; shuffle key: `(paired seed, 1701, phase index)`. Every candidate draws a raw-wire permutation and a common width ticket regardless of width. Log actual proposals and accepts by width and third, including zeros.
- Primary per seed: mean of the four held-out B-exception accuracies at rows 250/500/750/1,000 and the four whole-C accuracies at the same rows, weighting B and C equally. Checkpoint 0 is the phase start for validity only. Report B and C separately, A after B, A after C, B after C, and first 90% crossings (at phase start and after every accepted vote; never-reached thresholds are censored). Paired two-sided 95% Student-t intervals have 7 df for eight seeds (`t=2.3646242515927844`) or 5 df for six (`t=2.570581835636314`). All chosen seeds, including the permitted one R learnability failure, enter complete-grid intervals. Retention uses the lower bound only, not a mean sign veto.
- The excluded pilot uses seed {p.PILOT_SEED} and arm order R/P/H. The first six main seeds use each permutation once; the extra two have frozen orders. Choose eight only if the longest pilot A-to-C charged arm wall time is ≤120 s and `elapsed + 8*3*max_pilot_wall + 60 ≤ {p.TOTAL_SECONDS}`; otherwise six requires `elapsed + 6*3*max_pilot_wall + 60 ≤ {p.TOTAL_SECONDS}` with a complete, valid pilot inside the 180 s / RSS caps. The 288 s pilot cap includes setup. The 60 s analysis reserve is inside the total budget. A failed pilot stops; no retries or parameter changes. Timing charges the common A prefix to each arm; training time includes proposal/guard work and width accounting, while assessment-only metrics and diagnostic writes are charged in full wall time. The coordinator pins all serial workers to one named logical CPU, monitors end-to-end wall/RSS (exact per-child Linux high-water RSS), and stops at the overall deadline. Only one main-grid look is allowed.

**Build-only notebook:** the sources below are embedded exactly as committed; there are no downloads, runtime provisioning, or GPU use. Only the explicit opt-in cell can launch the pilot. Python 3.10+, NumPy and PyTorch must already be available on a Linux CPU runtime. Do not change the frozen constants, source, seed sets, or gates after seeing results.'''
    source_cell = f'''# Self-contained source bundle. Materialization verifies bytes and does not train.
from pathlib import Path
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile

EMBEDDED_SOURCES = {pformat(sources, width=116, sort_dicts=False)}
EMBEDDED_SHA256 = {pformat(hashes, width=116, sort_dicts=False)}
assert set(EMBEDDED_SOURCES) == set(EMBEDDED_SHA256)
for rel, source in EMBEDDED_SOURCES.items():
    assert hashlib.sha256(source.encode("utf-8")).hexdigest() == EMBEDDED_SHA256[rel], rel
for name, (git_blob, sha256) in PINNED_BASE_HASHES.items():
    raw = EMBEDDED_SOURCES["training/experiments/switch_org/" + name].encode("utf-8")
    assert hashlib.sha1(f"blob {{len(raw)}}\\0".encode("ascii") + raw).hexdigest() == git_blob, name
    assert hashlib.sha256(raw).hexdigest() == sha256, name

# Private, fresh source tree; never overwrite the original checkout.
SOURCE = Path(tempfile.mkdtemp(prefix="r7-org-bc-source-"))
for rel, source in EMBEDDED_SOURCES.items():
    destination = SOURCE / rel
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(source.encode("utf-8"))
    assert hashlib.sha256(destination.read_bytes()).hexdigest() == EMBEDDED_SHA256[rel], rel

# Load only the stdlib protocol in this kernel, not the learner.
spec = importlib.util.spec_from_file_location("_r7_frozen_protocol", SOURCE / "training/experiments/r7_org_bc/protocol.py")
frozen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frozen)
assert frozen.FROZEN_TEXT == FROZEN_TEXT
assert frozen.PILOT_SEED == PILOT_SEED and frozen.SEEDS_6 == SEEDS_6 and frozen.SEEDS_8 == SEEDS_8
assert frozen.BASE_COMMIT == PINNED_BASE_COMMIT and frozen.BASE_HASHES == PINNED_BASE_HASHES
frozen.verify_base_hashes(SOURCE)
print("Pinned sources and frozen seed sets verified; no training has run.")
'''
    run_cell = '''# Deliberate opt-in. Leave False for a build/static review; change only when
# authorizing the single excluded pilot and its predeclared main grid.
RUN_R7 = False
WORK = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
OUTPUT = (WORK / "runs" / "r7_org_bc_recal").resolve()
if RUN_R7:
    assert not OUTPUT.exists(), "R7 requires a fresh output directory; no resume or repeat looks."
    subprocess.run([sys.executable, "-m", "training.experiments.r7_org_bc.run", "--execute",
                    "--output", str(OUTPUT)], cwd=SOURCE, check=True)
else:
    print("Build only: pilot and main grid have NOT been started.")
'''
    results = '''# Read-only reporting; does not start, resume or repeat training.
ledger_path = OUTPUT / "ledger.json"
if ledger_path.is_file():
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    if ledger.get("complete") and (OUTPUT / "timing.json").is_file():
        print((OUTPUT / "report.md").read_text(encoding="utf-8"))
        print("Total timing:", (OUTPUT / "timing.json").read_text(encoding="utf-8"))
    else:
        print("UNRESOLVED: no completed, within-budget frozen look. See ledger and per-seed records.")
        print(json.dumps(ledger, indent=2))
else:
    print("No experiment results; the build-only notebook is unexecuted.")
'''
    return {"cells": [markdown("frozen-rules", header), code("print-frozen-rules", freeze_cell),
                      markdown("method", method), code("pinned-source-bundle", source_cell),
                      markdown("explicit-run", "## One explicit run (disabled by default)\n\nThe next cell is the sole training entry point. Select a CPU runtime. Do not enable it until execution is authorized. The coordinator chooses the grid, not this notebook."),
                      code("launch-disabled", run_cell),
                      markdown("read-results", "## Observe the frozen result\n\nSave the entire output directory, including the pilot, all selected seeds or missing pairs, timing and partial worker logs. `ledger.json` is authoritative; an incomplete ledger never supports a performance verdict."),
                      code("report-only", results)],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python", "version": "3.10"}},
            "nbformat": 4, "nbformat_minor": 5}


def main():
    p.verify_base_hashes(ROOT)
    NOTEBOOK.write_text(json.dumps(make_notebook(ROOT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Built unexecuted notebook: {NOTEBOOK.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
