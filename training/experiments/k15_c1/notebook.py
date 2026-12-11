"""Rebuild the self-contained Colab CPU notebook using the exact local files."""
import base64
import io
import json
import zipfile

from sources import HERE, code, inputs, sha

output = HERE.parents[2] / "colab" / "HiveMIND_K15_C1_byte_shift.ipynb"
payload = io.BytesIO()
with zipfile.ZipFile(payload, "w") as z:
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
credentials or Drive mount are required. Only the checksum-verified Gutenberg ZIP is downloaded.

The two full-width workers run five updates each on one core. Leave time for both packed CPU
engines and ten full control runs. Colab CPU speed varies. Use a fresh runtime and leave it
idle during measurements. Results go into a new temporary directory printed below.
""", "markdown")

cell("""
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
print(root)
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
print("Sources restored", root / "model.py")
''', cellView="form")

cell("""
## 1 · Verify causality, controls and cost

The delay covers the first quarter of block zero’s normalized QKV input.
Each row begins with its own current byte. The switch-off path must match stock through
30 updates and a checkpoint reload. The five-step checkpoint feeds the two packed engines.
A failed assertion stops the run. Caps apply to individual training phases, prefill and decode.
""", "markdown")
cell('run("PREFLIGHT")')
cell("""
## 2 · CALIBRATE

Five independent control pairs share their training batches and the same held-out examples.
The receipt locks the first eligible seed count reaching at least 80% joint detection power
for +0.030 bpb and +3 pp against zero. The confidence-bound PASS rule is stricter.
At true effects exactly on the bars, 80% PASS probability is impossible.
The component rule uses confidence limits and a loss tolerance of at least 3.162 pp.
""", "markdown")
cell('''run("CALIBRATE")
run("VERIFY")
cal = receipt("calibration")
print("Seconds", cal["wall_s"], "Within five minutes", cal["within_5min_wall"])
print("Locked SCREEN pairs", cal["result"]["lock"]["n"])''')
cell("""
## 3 · SCREEN once

Enable the checkbox below and run this cell after calibration. A second launch into the
same folder is refused. Each seed runs two fresh processes. Inspect A and B after the
task even when the primary result is positive. A PASS still needs replication with replay.
""", "markdown")
cell('''RUN_SCREEN = False #@param {type:"boolean"}
if RUN_SCREEN:
    run("SCREEN")
    print(receipt("screen")["result"]["verdict"])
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
