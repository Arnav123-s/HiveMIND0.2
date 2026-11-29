"""scripts/r3_gpu_probe.py, offline: the GPU command, the fail-closed verdicts, the trainer's own GPU log format,
the VRAM sampler, the saved-edit check, and that a missing GPU or a broken environment stops before any download."""
import json
import re
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import r2_probe as P  # noqa: E402
import r3_gpu_probe as G  # noqa: E402


def test_the_gpu_command_is_the_archived_child_less_only_int8_base():
    cpu = P.command("rows.jsonl", "p.safetensors", "t.safetensors", 40)
    gpu = G.command("rows.jsonl", "p.safetensors", "t.safetensors", 40)
    assert "--int8-base" in cpu and "--int8-base" not in gpu
    assert [a for a in cpu if a != "--int8-base"] == gpu
    for part in ("--pairs", "--layers", "last14", "--no-checkpoint", "--read", "40", "--judged", "10", "--name", "g82code",
                 "--parent-cell", "g80code", "--trunk", "t.safetensors", "--base", "t80"):
        assert part in gpu


def test_why_int8_base_goes_is_in_the_trainer_and_in_the_spec():
    src = (ROOT / "training" / "grow.py").read_text()
    assert "gpu = torch.cuda.is_available() and not int8_base" in src
    assert 'trained on the GPU", flush=True)' in src and 'on_gpu = f", on the GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if gpu' in src
    spec = (ROOT / "docs" / "specs" / "R3.md").read_text()
    assert "**Objective:**" in spec and "**Non-Goals:**" in spec and "**Fake-Success:**" in spec
    assert "not int8_base" in spec and "71f3b5baad9042e785bca254e0190cbebb7de60f" in spec


FAKE_GPU = textwrap.dedent('''
    print("this cell leans to code: 300 of its rows are that organ's", flush=True)
    print("this machine: NVIDIA L4 (22 GB), trained on the GPU", flush=True)
    t = 0
    for step in range(5, 65, 5):
        t += 25 if step <= 10 else 10
        print(f"step {step} ({step}% done, 9 subjects left) loss 0.{step:04d} {t}s, most memory 6.1 GB, on the GPU {16 + step / 100:.1f} GB", flush=True)
''')


def test_a_gpu_run_in_the_trainers_format_is_trained_and_read_right(tmp_path):
    pytest.importorskip("psutil")
    fake = tmp_path / "t.py"
    fake.write_text(FAKE_GPU)
    r = P.run([sys.executable, str(fake)], tmp_path / "log", timeout_s=60, sample_s=0.05)
    pr = G.parse_gpu(r)
    assert pr["gpu_ready_at_s"] is not None and len(pr["steps"]) == 12 and not pr["oom"]
    assert pr["trainer_gpu_peak_gb"] == 16.6
    assert G.verdict(r["exit"], pr) == ("trained", "12 step records on the GPU, exit 0")
    s = P.steady(pr["steps"])
    assert s["seconds_a_step"] == 2.0 and s["steps_an_hour"] == 1800.0


def _parsed(**kw):
    base = {"oom": False, "gpu_ready_at_s": 30.0, "steps": [{}] * 5}
    base.update(kw)
    return base


def test_the_verdict_fails_closed():
    assert G.verdict(0, _parsed())[0] == "trained"
    assert G.verdict(1, _parsed(oom=True))[0] == "OOM"
    assert G.verdict(0, _parsed(gpu_ready_at_s=None)) == ("blocked", "the trainer never said it trained on the GPU: no GPU speed exists")
    assert G.verdict(0, _parsed(steps=[{}, {}]))[0] == "blocked"
    assert G.verdict(-9, _parsed())[0] == "blocked"


def test_out_of_memory_is_recognised_in_the_log():
    r = {"lines": [(1.0, "this machine: Tesla T4 (15 GB), trained on the GPU"),
                   (9.0, "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 64.00 MiB")], "seconds": 10.0}
    pr = G.parse_gpu(r)
    assert pr["oom"] and G.verdict(1, pr)[0] == "OOM"


def test_gpus_and_vram_sampling():
    assert G.gpus(lambda: "NVIDIA L4, 23034, 550.54.15\n") == [{"name": "NVIDIA L4", "vram_gb": 22.5, "driver": "550.54.15"}]
    assert G.gpus(lambda: "") == []
    reads = iter(["1024\n", "8192\n", "16384\n"] + ["16384\n"] * 100)
    v = G.VramSampler(sample_s=0.01, read=lambda: next(reads)).start()
    import time
    time.sleep(0.1)
    assert v.stop() == 16.0


def test_the_saved_edit_check(tmp_path):
    from safetensors.numpy import save_file
    k = "base_model.model.model.layers.22.self_attn.q_proj.lora_A.weight"
    save_file({k: np.zeros((16, 64), np.float32)}, str(tmp_path / "parent.safetensors"))
    save_file({k: np.ones((16, 64), np.float32)}, str(tmp_path / "ok.safetensors"))
    save_file({k: np.ones((8, 64), np.float32)}, str(tmp_path / "shape.safetensors"))
    save_file({k: np.full((16, 64), np.nan, np.float32)}, str(tmp_path / "nan.safetensors"))
    ok = G.verify_edit(tmp_path / "ok.safetensors", tmp_path / "parent.safetensors")
    assert ok["ok"] and ok["changed_from_parent"] == 1 and ok["tensors"] == 1
    assert not G.verify_edit(tmp_path / "shape.safetensors", tmp_path / "parent.safetensors")["ok"]
    assert "non-finite" in G.verify_edit(tmp_path / "nan.safetensors", tmp_path / "parent.safetensors")["why"]


def test_no_gpu_or_broken_imports_stop_before_any_download(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(P, "token", lambda: called.append("token") or "t")
    monkeypatch.setattr(P, "fetch", lambda *a, **k: called.append("fetch"))
    monkeypatch.setattr(G, "gpus", lambda: [])
    assert G.main(["--work", str(tmp_path / "w"), "--out", str(tmp_path / "o")]) == 1
    res = json.loads((tmp_path / "o" / "results.json").read_text())
    assert res["verdict"] == "blocked" and "no GPU" in res["verdict_why"] and called == []
    monkeypatch.setattr(P, "IMPORT_CHAIN", "raise RuntimeError('operator torchvision::nms does not exist')")
    assert G.main(["--work", str(tmp_path / "w"), "--out", str(tmp_path / "o2")]) == 1
    res = json.loads((tmp_path / "o2" / "results.json").read_text())
    assert "import chain fails" in res["verdict_why"] and called == []


def test_a_dry_run_with_a_gpu_plans_without_downloading(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "gpus", lambda: [{"name": "NVIDIA A100-SXM4-40GB", "vram_gb": 39.4, "driver": "550"}])
    monkeypatch.setattr(P, "token", lambda: pytest.fail("a dry run reads no token"))
    assert G.main(["--dry-run", "--work", str(tmp_path / "w"), "--out", str(tmp_path / "o")]) == 0
    res = json.loads((tmp_path / "o" / "results.json").read_text())
    assert res["dry_run"] and "--int8-base" not in res["command"] and res["gpus"][0]["vram_gb"] == 39.4


def test_the_notebook_keeps_colabs_torch_checks_imports_first_and_holds_no_token():
    nb = json.loads((ROOT / "colab" / "r3_gpu_probe.ipynb").read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    install = next(i for i, c in enumerate(cells) if "requirements.txt" in c)
    assert "grep -viE '^(torch|torchvision|torchaudio" in cells[install] and "--import-check" in cells[install]
    assert install < next(i for i, c in enumerate(cells) if "--dry-run" in c)
    code = "\n".join(cells)
    assert 'userdata.get("HF_TOKEN")' in code and not re.search(r"hf_[A-Za-z0-9]{20,}", code)
    for c in cells:
        compile(c, "cell", "exec")


# --- phase-based speed (Part 3) and thread pin (Part 2) tests --------------------------------------------------

FAKE_PHASE_GPU = textwrap.dedent('''
    import sys, time, json
    print("this cell leans to code: 300 of its rows are that organ\'s", flush=True)
    print("this machine: NVIDIA L4 (22 GB), trained on the GPU", flush=True)
    print("memory guard: 20.0 GB available, a row skipped when it would leave less than 1.0 GB (a piece taken as 0.50 MB to start, then as measured)", flush=True)
    time.sleep(0.05)
    for step in range(5, 55, 5):
        t = step * 20
        print(f"step {step} ({step}% done, 5 subjects left) loss 0.0100 {t}s, most memory 6.1 GB, on the GPU 16.0 GB", flush=True)
    time.sleep(0.05)
    print("subject                      rows passes  first   last", flush=True)
    print("code       20     10  1.200  0.900", flush=True)
    print("lessons kept back (never trained on), by kind   rows before  after", flush=True)
    print("h_web      4  1.100  1.000", flush=True)
    print("frozen layers skipped on 0 of 10 passes (their output kept)", flush=True)
    time.sleep(0.05)
    summary = {"member": "t80+g82code", "seconds_a_row": 20.0, "passes": 10, "seconds": 0.1, "rows": 20, "used": 20,
               "steps": 10, "memory_gb": 6.5, "subjects": [], "kept_back": {}}
    print(json.dumps(summary, indent=1), flush=True)
''')


def test_the_r3_phase_based_speed_is_reported_when_phases_parse(tmp_path):
    """When P.phases() succeeds, report() must show the phase-based throughput, not just step records."""
    pytest.importorskip("psutil")
    fake = tmp_path / "t.py"
    fake.write_text(FAKE_PHASE_GPU)
    r = P.run([sys.executable, str(fake)], tmp_path / "log", timeout_s=60, sample_s=0.05)
    ph = P.phases(r)
    assert ph["blockers"] == [], f"phases() blockers: {ph['blockers']}"
    assert ph["throughput"]["passes"] == 10
    res = {"gpus": [{"name": "NVIDIA L4", "vram_gb": 22.5, "driver": "550"}], "machine": {}, "imports": {"ok": True, "torch": "2.0"},
           "verdict": "trained", "verdict_why": "10 step records on the GPU, exit 0", "train_threads": 2,
           "phases": {k: v for k, v in ph.items() if k != "blockers"},
           "steady": P.steady(P.parse(r)["steps"]), "peak_vram_gb": 16.0, "trainer_gpu_peak_gb": 16.0, "peak_ram_gb": 8.0,
           "blockers": [], "reload": {"ok": True, "why": "ok", "ready_s": 10.0}}
    rep = G.report(res)
    assert "Speed (phase-based):" in rep and "10 passes" in rep
    assert "Training threads: 2" in rep and "OMP_NUM_THREADS=2" in rep


def test_the_r3_train_thread_count_is_in_results(tmp_path, monkeypatch):
    """main() stores train_threads in results.json (Part 2: thread pin)."""
    monkeypatch.setattr(P, "import_check", lambda: {"ok": True, "torch": "2.0", "transformers": "4.0", "peft": "0.7",
                                                    "torchvision_installed": False, "seconds": 0.1})
    monkeypatch.setattr(G, "gpus", lambda: [{"name": "NVIDIA L4", "vram_gb": 22.5, "driver": "550"}])
    monkeypatch.setattr(P, "token", lambda: pytest.fail("dry run reads no token"))
    out = tmp_path / "out"
    assert G.main(["--dry-run", "--work", str(tmp_path / "w"), "--out", str(out)]) == 0
    res = json.loads((out / "results.json").read_text())
    assert "train_threads" in res and isinstance(res["train_threads"], int) and res["train_threads"] > 0
