"""scripts/r2_probe.py, offline: the command is the archived workflow's own, the log it reads is the trainer's own
format, the inputs are pinned and checked, the token never comes from a file, and the arithmetic of the answers."""
import json
import re
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import r2_probe as P  # noqa: E402


def test_the_command_is_the_archived_train_jobs_for_t80():
    """Every flag the workflow's train step passed for a t80 child in 'auto' (pairs on, last14, no checkpointing,
    int8 base, raw reading 40, judged 10) is in the probe's command, and nothing the workflow did not pass."""
    wf = (ROOT / "archive" / "workflows" / "grow.yml").read_text()
    line = next(ln for ln in wf.splitlines() if "python training/grow.py train" in ln)
    for flag in ("--read", "--judged", "--gen", "--rows", "--base", "--name", "--lean", "--epochs", "--minutes", "--pairs",
                 "--layers last14 --no-checkpoint", "--int8-base"):
        assert flag in line
    cmd = " ".join(P.command("rows.jsonl", "p.safetensors", "t.safetensors", 45))
    for part in ("--read 40", "--judged 10", "--gen g82", "--base t80", "--name g82code", "--lean code", "--epochs 2",
                 "--minutes 45", "--pairs", "--layers last14", "--no-checkpoint", "--int8-base", "--parent p.safetensors",
                 "--parent-cell g80code", "--trunk t.safetensors"):
        assert part in cmd, part
    assert "--shard" not in cmd  # one whole child: one Kaggle session grows one child


def test_the_child_is_the_one_the_lineage_plans():
    import subprocess
    plan = json.loads(subprocess.run([sys.executable, str(ROOT / "training" / "lineage.py"), "plan", "g82", "t80", ""],
                                     capture_output=True, text=True, check=True).stdout)
    child = next(c for c in plan if c["name"] == P.CHILD["name"])
    assert child["parent"] == P.CHILD["parent"] and child["organ"] == P.CHILD["organ"]
    assert json.loads((ROOT / "cells" / "body.json").read_text())["trunk"] == P.CHILD["trunk"]
    assert not any(c["name"] == P.RELOAD_NAME for c in plan)  # the restart run never overwrites a planned child
    assert re.fullmatch(r"g\d+(sources|code|data|words)\d{0,2}", P.RELOAD_NAME)


def test_the_formats_it_reads_are_the_trainers_own():
    src = (ROOT / "training" / "grow.py").read_text()
    for frag in ('log(f"step {step} ({p:.0%} done,', "loss {hist[-1]:.4f} ", '{time.time() - t0:.0f}s, most memory ',
                 'f", available {guard.available() / 2**30:.1f} GB, swap used {guard.swap() / 2**30:.1f} GB, a piece {guard.cost / 2**20:.2f} MB, "',
                 '{sum(guard.skips.values())} rows skipped', 'log(f"memory guard: {guard.available()', "if step % 5 == 0:",
                 "no quick 16-bit arithmetic", "one row has taken more than", "no row left fits in the memory"):
        assert frag in src, frag


FAKE = textwrap.dedent('''
    import sys, time
    print("this cell leans to code: 300 of its rows are that organ's", flush=True)
    print("this CPU has no quick 16-bit arithmetic (no AVX512-BF16, no AMX): the cell is trained in 32-bit numbers", flush=True)
    print("memory guard: 21.0 GB available, a row skipped when it would leave less than 1.0 GB (a piece taken as 0.50 MB to start, then as measured)", flush=True)
    t = 0
    for step in range(5, 105, 5):
        t += 300 if step <= 15 else 200   # warm-up: 60 s a step, then 40 s a step
        print(f"step {step} ({step}% done, 12 subjects left) loss 0.{step:04d} {t}s, most memory 17.{step % 9} GB, available 9.5 GB, swap used 0.0 GB, a piece 0.52 MB, 0 rows skipped", flush=True)
    time.sleep(0.2)
    print("memory: most 17.8 GB, least available 9.1 GB, most swap 0.0 GB", flush=True)
''')


def test_a_run_of_the_trainers_format_is_read_right(tmp_path):
    pytest.importorskip("psutil")
    fake = tmp_path / "fake_trainer.py"
    fake.write_text(FAKE)
    r = P.run([sys.executable, str(fake)], tmp_path / "log.txt", timeout_s=60, sample_s=0.05)
    assert r["exit"] == 0 and (tmp_path / "log.txt").read_text().count("step ") == 20
    pr = P.parse(r)
    assert pr["ready_at_s"] is not None and len(pr["steps"]) == 20
    assert pr["steps"][0] == {"at": pr["steps"][0]["at"], "step": 5, "done_pct": 5, "loss": 0.0005, "trainer_s": 300, "maxrss_gb": 17.5,
                              "available_gb": 9.5, "swap_gb": 0.0, "rows_skipped": 0}
    assert pr["surprises"] == {"fp32_fallback": 1}
    s = P.steady(pr["steps"])
    assert s["seconds_a_step"] == 40.0 and s["steps_an_hour"] == 90.0 and s["seconds_a_row"] == 10.0
    assert s["warmup_steps"] == 30 and s["by_third_seconds_a_step"][0] > s["by_third_seconds_a_step"][2]


def test_a_session_is_counted_with_every_overhead():
    e = P.extrapolate(download_s=600, ready_s=900, reload_ready_s=500, sec_a_step=40.0, save_s=300)
    usable = (12 - 0.5) * 3600
    assert e["first_session"]["overhead_s"] == 1800 and e["first_session"]["steps"] == int((usable - 1800) / 40)
    assert e["each_later_session"]["overhead_s"] == 1400 and e["each_later_session"]["steps"] == int((usable - 1400) / 40)
    assert e["first_session"]["rows"] == e["first_session"]["steps"] * 4
    assert e["actions_comparison"]["kaggle_vs_actions"] == [round(40 / 36, 2), round(40 / 72, 2)]
    assert P.extrapolate(600, 900, None, None, 300) is None


def test_the_inputs_are_fetched_at_the_pinned_revision_and_checked(tmp_path, monkeypatch):
    import hashlib
    body = {"parent": b"parent", "trunk": b"trunk", "rows": b"{}\n"}
    sums = {role: hashlib.sha256(b).hexdigest() for role, b in body.items()}
    paths = {"parent": "g80/t80.g80code.safetensors", "trunk": "g81/t80.g81trunk.safetensors", "rows": "shared/rows.jsonl"}
    assert {k: v[0] for k, v in P.wanted().items()} == paths  # the real manifest names these three
    monkeypatch.setattr(P, "wanted", lambda: {r: (paths[r], sums[r]) for r in paths})
    seen = []

    def download(repo_id, filename, repo_type, revision, token, local_dir):
        seen.append((repo_id, revision, token))
        role = next(r for r, p in paths.items() if p == filename)
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(body[role])
        return str(p)
    files, rec = P.fetch(tmp_path, "tok", download=download)
    assert set(files) == {"parent", "trunk", "rows"} and all(r["sha256_ok"] for r in rec.values())
    assert {s for s in seen} == {(P.STORE, P.STORE_REVISION, "tok")}
    body["trunk"] = b"something else"
    with pytest.raises(SystemExit, match="not the verified file"):
        P.fetch(tmp_path / "2", "tok", download=download)


def test_the_store_revision_is_the_verified_one():
    g82 = json.loads((ROOT / "manifests" / "g82.json").read_text())
    assert P.STORE_REVISION == g82["store"]["verification"]["final"]["revision"] and P.STORE == g82["store"]["repo"]


def test_the_token_comes_from_kaggle_secrets_then_the_environment(monkeypatch):
    import types
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setitem(sys.modules, "kaggle_secrets", None)  # not on Kaggle
    assert P.token() is None
    monkeypatch.setenv("HF_TOKEN", "from-env")
    assert P.token() == "from-env"

    class Client:
        def get_secret(self, name):
            assert name == "HF_TOKEN"
            return "from-kaggle"
    monkeypatch.setitem(sys.modules, "kaggle_secrets", types.SimpleNamespace(UserSecretsClient=Client))
    assert P.token() == "from-kaggle"
    src = (ROOT / "scripts" / "r2_probe.py").read_text()
    assert not re.search(r"hf_[A-Za-z0-9]{20,}", src)  # no token written into the script


def test_a_dry_run_writes_the_plan_and_a_report(tmp_path):
    out = tmp_path / "out"
    assert P.main(["--dry-run", "--work", str(tmp_path / "w"), "--out", str(out)]) == 0
    res = json.loads((out / "results.json").read_text())
    assert res["dry_run"] and res["store_revision"] == P.STORE_REVISION and "--int8-base" in res["command"]
    assert "# R2" in (out / "report.md").read_text()


def test_the_notebook_runs_the_probe_and_never_holds_a_token():
    nb = json.loads((ROOT / "kaggle" / "r2_probe.ipynb").read_text())
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "scripts/r2_probe.py" in code and "UserSecretsClient" in code
    assert not re.search(r"hf_[A-Za-z0-9]{20,}", code)
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            compile("".join(c["source"]).replace("!", "#!"), "cell", "exec")


# --- the pre-flight import check (R2 on Kaggle, 2026-11-28: torchvision::nms killed the trainer after the downloads) --

def test_the_import_check_runs_the_trainers_own_chain_here():
    r = P.import_check()
    assert r["ok"], r.get("error")
    assert r["torch"] and r["transformers"] and r["peft"] and "torchvision_installed" in r
    assert "from peft import LoraConfig, get_peft_model" in P.IMPORT_CHAIN  # the line the trainer died on (grow.py train)
    src = (ROOT / "training" / "grow.py").read_text()
    assert "from peft import LoraConfig, get_peft_model" in src


def test_a_broken_environment_stops_before_any_download(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "IMPORT_CHAIN", "raise RuntimeError('operator torchvision::nms does not exist')")
    called = []
    monkeypatch.setattr(P, "token", lambda: called.append("token") or "t")
    monkeypatch.setattr(P, "fetch", lambda *a, **k: called.append("fetch"))
    monkeypatch.setattr(P, "fetch_base", lambda *a, **k: called.append("fetch_base"))
    out = tmp_path / "out"
    assert P.main(["--work", str(tmp_path / "w"), "--out", str(out)]) == 1
    assert called == []  # no token read, nothing fetched
    res = json.loads((out / "results.json").read_text())
    assert not res["imports"]["ok"] and "torchvision::nms" in res["imports"]["error"]
    assert any("import chain fails" in b and "torchvision::nms" in b for b in res["blockers"])
    assert P.main(["--dry-run", "--work", str(tmp_path / "w"), "--out", str(tmp_path / "o2")]) == 1  # the dry run stops too


def test_import_check_mode_only_checks(tmp_path):
    out = tmp_path / "out"
    assert P.main(["--import-check", "--work", str(tmp_path / "w"), "--out", str(out)]) == 0
    res = json.loads((out / "results.json").read_text())
    assert res["imports"]["ok"] and "inputs" not in res and "threads" not in res


def test_the_notebook_drops_the_mismatched_vision_packages_and_checks_imports_before_downloading():
    nb = json.loads((ROOT / "kaggle" / "r2_probe.ipynb").read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    install = next(i for i, c in enumerate(cells) if "requirements.txt" in c)
    dry = next(i for i, c in enumerate(cells) if "--dry-run" in c)
    assert '"uninstall", "-y", "-q", "torchvision", "torchaudio"' in cells[install]
    assert "--import-check" in cells[install] and install < dry
