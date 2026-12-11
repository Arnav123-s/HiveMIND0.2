"""Rebuild the self-contained Colab CPU notebook using the exact local files."""
import base64
import io
import json
import zipfile

from sources import HERE, code, inputs, sha

output = HERE.parents[2] / "colab" / "HiveMIND_K15_C1_byte_shift.ipynb"
payload = io.BytesIO()
with zipfile.ZipFile(payload, "w") as z:
    for f in sorted((HERE / "sessions").glob("*.py")):
        z.writestr(zipfile.ZipInfo("sessions/"+f.name), f.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    for name, data in sorted([*code(), *(("upstream/"+n, b) for n, b in inputs())]):
        z.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
blob = payload.getvalue()
cells = []


def cell(text, kind="code", **metadata):
    c = dict(cell_type=kind, metadata=metadata, source=text.strip().splitlines(keepends=True))
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    cells.append(c)


cell("""
# K15 · C1 previous-byte shift

Choose **Runtime → Change runtime type → CPU**. Run all cells for pre-flight, independent
control calibration and lock verification. SCREEN stays off until you enable the last form.
The bundle contains the harness and the four pinned source snapshots needed here. No repository
credentials or Drive mount are required for a temporary trial. Only the checksum-verified
Gutenberg ZIP is downloaded. **For a long screen**, enable persistence in the first
cell on every visit. Use the same folder and only one notebook at a time. Existing
receipts will be verified and reused on a matching CPU model and software stack.
This revision uses a fresh results folder so the old timeout run cannot supply a stale
pre-flight receipt. Each worker now has 360 seconds. Plan for multiple sessions if
Colab measures a large spread.

The two full-width workers run five updates each on one core. Leave time for both packed CPU
engines, ten controls and five matched C1 diagnostic runs. Colab CPU speed varies. Use a fresh runtime and leave it
idle during measurements. Results go into a new temporary directory printed below.
""", "markdown")

cell("""
PERSIST = False #@param {type:"boolean"}
import base64, hashlib, importlib.util, io, json, os, pathlib, shutil, subprocess, sys, tempfile, zipfile
if os.environ.get("COLAB_GPU", "0") not in ("0", "") or pathlib.Path("/dev/nvidia0").exists():
    raise RuntimeError("Switch to a CPU runtime before running K15.")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for tool in ("g++", "patch", "taskset"):
    if not shutil.which(tool):
        raise RuntimeError("Missing Linux tool " + tool)
for package in ("numpy", "scipy", "torch"):
    if not importlib.util.find_spec(package):
        raise RuntimeError("Install the standard Colab CPU package " + package)
root = pathlib.Path(tempfile.mkdtemp(prefix="k15-c1-"))
out = root / "results"
if PERSIST:
    from google.colab import drive
    drive.mount("/content/drive")
    out = pathlib.Path("/content/drive/MyDrive/k15-c1-matched-results")
print(root, out)
""")
cell('''#@title Restore pinned source files
payload = base64.b64decode("''' + base64.b64encode(blob).decode() + '''")
if hashlib.sha256(payload).hexdigest() != "''' + sha(blob) + '''":
    raise RuntimeError("Bundle checksum mismatch")
with zipfile.ZipFile(io.BytesIO(payload)) as z:
    z.extractall(root)
def run(mode):
    subprocess.run([sys.executable, "-u", "run.py", mode, "--out", str(out)], cwd=root, check=True)
def receipt(name):
    return json.loads((out / (name + ".json")).read_text())
print("Bundle SHA-256", hashlib.sha256(payload).hexdigest())
print("Sources restored", root / "model.py")
''', cellView="form")

cell("""
## 1 · Verify causality, controls and cost

The delay covers the first quarter of block zero’s normalized QKV input.
Each row begins with its own current byte. The switch-off path must match stock through
30 updates and a checkpoint reload. The five-step checkpoint feeds the two packed engines.
A failed assertion stops the run. Caps apply to individual training phases, prefill and decode.
""", "markdown")
cell('''subprocess.run([sys.executable, "sessions/check_resume.py"], cwd=root, check=True, stdout=subprocess.DEVNULL)
if not (out / "preflight.json").exists():
    run("PREFLIGHT")
else:
    print("Existing pre-flight will be checked by VERIFY.")''')
cell("""
## 2 · CALIBRATE

Five independent control pairs share their training batches and the same held-out examples.
A third worker for each seed trains C1 from the alternate control’s exact starting state,
with identical training and evaluation data. Its paired spread estimates the number of
pairs needed under matched initialization. This five-pair pilot gives no SCREEN verdict.
The independent controls still lock the first eligible count reaching 80% joint detection power
for +0.030 bpb and +3 pp against zero. The confidence-bound PASS rule is stricter.
At true effects exactly on the bars, 80% PASS probability is impossible.
The component rule uses confidence limits and a loss tolerance of at least 3.162 pp.
""", "markdown")
cell('''if not (out / "calibration.json").exists():
    run("CALIBRATE")
run("VERIFY")
cal = receipt("calibration")
print("Seconds", cal["wall_s"], "Within five minutes", cal["within_5min_wall"])
result = cal["result"]
print("Accuracy (%) by seed, shown as copy / reverse / macro")
for row in result["per_seed"]:
    print(row["seed"], *(name + " " + "/".join(f"{row[name][k]:.2f}" for k in ("copy","reverse","macro"))
                         for name in ("control", "alternate_control", "matched_shift")))
print("Independent and matched macro SD (pp)", result["paired_sd"]["macro"], result["matched"]["paired_sd"]["macro"])
print("Matched pilot 80% estimate", result["matched"]["n"])
print("Unchanged A/A method, locked SCREEN pairs", result["lock"]["n"])''')
cell("""
## 3 · SCREEN once

Enable the checkbox and run this cell after calibration. Each block checkpoints two pairs
(or the last singleton). Set MAX_BLOCKS to 0 for the entire remaining plan. On reconnect,
reuse the original folder and run all cells again with persistence enabled. An interrupted
block repeats its original seeds. No interim verdict is issued. Completed results cannot
be overwritten. Inspect A and B after the task. A PASS still needs replication with replay.
""", "markdown")
cell('''RUN_SCREEN = False #@param {type:"boolean"}
MAX_BLOCKS = 0 #@param {type:"integer"}
if (out / "screen.json").exists():
    print(receipt("screen")["result"]["verdict"])
elif RUN_SCREEN:
    subprocess.run([sys.executable, "-u", "sessions/screen.py", "--out", str(out),
                    "--blocks", str(MAX_BLOCKS)], cwd=root, check=True)
else:
    print("SCREEN is off. Calibration is complete.")''')
cell('''#@title Save receipts
DOWNLOAD = False #@param {type:"boolean"}
archive = shutil.make_archive(str(root / "k15-receipts"), "zip", out)
print(archive)
if DOWNLOAD:
    from google.colab import files
    files.download(archive)''')
metadata = dict(kernelspec=dict(name="python3", display_name="Python 3"),
                colab=dict(name=output.name, provenance=[]))
output.write_text(json.dumps(dict(cells=cells, metadata=metadata, nbformat=4, nbformat_minor=4),
                             indent=1, ensure_ascii=False)+"\n")
