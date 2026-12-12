"""Rebuild the self-contained Colab CPU notebook using the exact local files."""
import base64
import io
import json
import zipfile

from sources import HERE, code, inputs, sha

output = HERE.parents[2] / "colab" / "HiveMIND_K15_C1_byte_shift.ipynb"
payload = io.BytesIO()
with zipfile.ZipFile(payload, "w") as z:
    pilot = HERE.parents[2] / "results/k15-c1-byte-shift/calibration.json"
    z.writestr(zipfile.ZipInfo("pilot.json"), pilot.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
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

Choose **Runtime → Change runtime type → CPU**. Run all cells to check the nine
tests, full-width training and both packed decode engines, then verify the six-pair
text plan. To start SCREEN, enable **RUN_SCREEN** in section 3 and run that cell.
Leave the runtime idle during timings. Use the final cell to save the receipts.

This notebook includes the source snapshots and the checksummed pilot from
`33acf98`. It downloads the verified Gutenberg ZIP. It skips the 15-worker
calibration. No credentials are needed unless you choose **PERSIST** to save
progress to Drive. Use that option from the first visit if resuming, with one
writer and the same CPU model and software versions.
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
    out = pathlib.Path("/content/drive/MyDrive/k15-c1-text-results")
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
## 2 · Lock the matched text comparison

Only B compression after B determines the required pairs. The pilot gave an
independent-control paired SD of 0.02303 bpb and a matched C1 SD of 0.01323.
Use the larger for sizing. A one-sided paired t test at 5% detects a 0.030 bpb
reduction against zero with 77.08% power at five pairs and 86.02% at six.
At a true effect equal to the bar, the 95% lower bound clears it only 5% of the time.
Copy, reverse, macro accuracy and the worst seed are descriptive only.
""", "markdown")
cell('''if not (out / "sizing.json").exists():
    run("PLAN")
run("VERIFY")
plan = receipt("sizing")["result"]
lock = plan["lock"]
print("Matched seeds", lock["seeds"])
print("Sizing SD (bpb)", lock["sizing_sd_bpb"], "Power vs zero", lock["power_vs_zero"])
print("Worker CPU seconds reserved", lock["worker_cpu_reserve_s"])
print("Two-core wall seconds reserved", lock["two_core_wall_reserve_s"])''')
cell("""
## 3 · SCREEN once

PASS requires the 95% lower bound for control minus C1 on B to reach 0.030 bpb,
post-task A and B penalty upper bounds ≤0.020 bpb each, training ≤1.08×,
forward ≤1.05× and extra peak RAM ≤16 MiB. A confirmed miss or cost breach
kills the candidate. Overlapping bounds are inconclusive.

Use **MAX_BLOCKS = 0** for all three blocks of two pairs. Each arm has 360 s.
SCREEN has 5,400 CPU seconds and 4,200 wall seconds. Interrupted blocks count
at their full reservation. To resume, use the original persisted folder and
rerun the notebook. There is one verdict after all six pairs.
""", "markdown")
cell('''RUN_SCREEN = False #@param {type:"boolean"}
MAX_BLOCKS = 0 #@param {type:"integer"}
if RUN_SCREEN and not (out / "screen.json").exists():
    subprocess.run([sys.executable, "-u", "sessions/screen.py", "--out", str(out),
                    "--blocks", str(MAX_BLOCKS)], cwd=root, check=True)
if (out / "screen.json").exists():
    report = receipt("screen")
    result = report["result"]
    print("Verdict", result["verdict"])
    for metric in ("B_gain", "post_task_A_penalty", "post_task_B_penalty", "macro"):
        print(metric, result["bounds"][metric])
    print("Cost ratios", result["ratios"], "Peak extra bytes", max(result["ram_increments"]))
    print("CPU s", report["aggregate_cpu_s"], "Wall s", report["wall_s"])
    print("Descriptive task results", json.dumps(result["task_diagnostics"], indent=2))
elif not RUN_SCREEN:
    print("SCREEN is off. Enable RUN_SCREEN and run this cell when ready.")''')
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
