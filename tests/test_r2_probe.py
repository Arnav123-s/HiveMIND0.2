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
    e = P.extrapolate(download_s=600, pre_s=900, reload_pre_s=500, s_a_pass=40.0, remeasure_s=200, post_s=100, seconds_a_row=45.0)
    usable = (12 - 0.5) * 3600
    assert e["first_session"]["overhead_s"] == 1800 and e["first_session"]["passes"] == int((usable - 1800) / 40)
    assert e["each_later_session"]["overhead_s"] == 1400 and e["each_later_session"]["passes"] == int((usable - 1400) / 40)
    assert e["first_session"]["rows"] == e["first_session"]["passes"]  # one row a pass
    assert e["actions_comparison"]["kaggle_vs_actions"] == [5.0, 2.5]
    assert P.extrapolate(600, 900, None, None, 200, 100) is None


# The Kaggle R2 re-run of 2026-11-28 (train, save and reload all exit 0; "speed not measured" because it printed no step
# records). Its reference numbers: whole main run 2,913.5 s; the training window 1,847 s (the trainer's counter 1,852);
# 337 s of held-back re-measure inside the window; 9 passes; 36 rows; seconds_a_row 205.8; about 371 s after the window
# (the GGUF write); about 694 s before it. The lines below are the trainer's own formats (training/grow.py train), at
# stamps that give those numbers; the real train-main.log is not in this repo.
SUBJECTS = [{"subject": "code", "rows": 20, "passes": 5, "loss_first": 1.2, "loss_last": 0.9},
            {"subject": "read", "rows": 10, "passes": 2, "loss_first": 1.5, "loss_last": 1.4},
            {"subject": "judged", "rows": 6, "passes": 2, "loss_first": 0.8, "loss_last": 0.8}]
SUMMARY = {"member": "t80+g82code", "seconds_a_row": 205.8, "passes": 9, "seconds": 1852, "rows": 412, "used": 36, "steps": 2,
           "memory_gb": 18.4, "subjects": SUBJECTS, "kept_back": {"h_web": {"rows": 4, "before": 1.1, "after": 1.0}}}


def r2_run(summary=SUMMARY, drop=(), total=2913.5):
    lines = [
        (3.2, "this machine: Intel(R) Xeon(R) CPU @ 2.20GHz, 4 threads"),
        (120.4, "judged: 10 pairs of answers people voted on"),
        (301.7, "read: 40 of 120 raw pieces, 40 kept from the middle band"),
        (309.0, "LoRA rank 16 on layers 22-35 of prism-ml/Ternary-Bonsai-8B-unpacked"),
        (310.1, "this CPU has no quick 16-bit arithmetic (no AVX512-BF16, no AMX): the cell is trained in 32-bit numbers"),
        (312.0, "36 rows in 3 subjects; each pass picks a subject by its loss"),
        (689.5, "lessons kept back: 8, of 4 kinds, never trained on; 12 of their rows measured in 337 s"),
        (694.0, "memory guard: 21.0 GB available, a row skipped when it would leave less than 1.0 GB (a piece taken as 0.50 MB to start, then as measured)"),
        (2190.0, "memory: most 18.4 GB, least available 9.1 GB, most swap 0.0 GB, a piece 0.52 MB (the formula's 0.50)"),
        (2204.0, "subject rows passes  first   last"),
        (2204.0, "code      20      5  1.200  0.900"),
        (2204.0, "read      10      2  1.500  1.400"),
        (2204.0, "judged     6      2  0.800  0.800"),
        (2541.0, "lessons kept back (never trained on), by kind rows before  after"),
        (2541.0, "h_web      4  1.100  1.000"),
        (2541.0, "frozen layers skipped on 5 of 9 passes (their output kept from the first pass of each row, 2.10 GB on disk)"),
        (2912.0, json.dumps(summary) if isinstance(summary, dict) else summary),
    ]
    return {"exit": 0, "seconds": total, "lines": [x for x in lines if not any(d in x[1] for d in drop)], "memory": []}


def test_the_r2_rerun_is_measured_from_its_summary_and_phases():
    ph = P.phases(r2_run())
    assert ph["blockers"] == []
    w, t, pre = ph["window"], ph["throughput"], ph["pre"]
    assert w["seconds"] == 1847.0 and w["trainer_counter_s"] == 1852 and w["held_back_remeasure_s"] == 337.0
    assert w["passes_s"] == 1510.0 and w["rest_s"] == 0.0
    assert t["passes"] == 9 and t["rows"] == 36 and t["trainer_seconds_a_row"] == 205.8
    assert t["s_a_pass_window"] == round(1847 / 9, 1) == 205.2 and t["s_a_pass_pure"] == round(1510 / 9, 1)
    assert pre["seconds"] == 694.0 and pre["first_held_back_measure_s"] == 337 and pre["load_read_judged_s"] == 357.0
    assert ph["post"]["seconds"] == 371.0 and ph["exit_s"] == 1.5 and ph["total_s"] == 2913.5
    assert round(pre["seconds"] + w["seconds"] + ph["post"]["seconds"] + ph["exit_s"], 1) == 2913.5  # every second placed
    assert [x["rows"] for x in t["by_subject"]] == [20, 10, 6]
    assert ph["whole_run"] == {"seconds": 2913.5, "passes": 9, "rows": 36, "s_a_pass": round(2913.5 / 9, 1),
                               "passes_an_hour": round(3600 * 9 / 2913.5, 2)}
    mf = P.minutes_for(ph, 30)
    assert mf["seconds_needed"] == round(694 + 30 * t["s_a_pass_pure"] + 337) and mf["minutes"] == -(-mf["seconds_needed"] * 1.1 // 60)
    v, e = P.verdict({"setup": {"download_s": 108.0}, "checkpoint": {"reload_ready_s": 600.0}}, ph)
    assert v.startswith(f"whole run {round(2913.5 / 9, 1)} s a pass (9 passes, 36 rows in 2913.5 s); training window "
                        f"{t['s_a_pass_pure']} s a pass of pure training") and "205.2 s a pass across the training window" in v
    assert e["first_session"]["overhead_s"] == round(108 + 694 + 337 + 371)
    assert e["actions_comparison"]["kaggle_vs_actions"] == [round(205.8 / 9, 1), round(205.8 / 18, 1)]


@pytest.mark.parametrize("case,why", [
    ({"drop": ("{",)}, "no end-of-run summary"),
    ({"summary": "{not json"}, "no end-of-run summary"),
    ({"summary": {k: v for k, v in SUMMARY.items() if k != "seconds_a_row"}}, "no end-of-run summary"),
    ({"summary": {**SUMMARY, "passes": "nine"}}, "not numbers"),
    ({"summary": {**SUMMARY, "passes": 0}}, "nothing to divide"),
    ({"drop": ("memory guard:",)}, "no 'memory guard:' line"),
    ({"drop": ("subject rows passes",)}, "no subject table"),
    ({"total": None}, "the run's own length is unknown"),
])
def test_a_missing_or_broken_piece_keeps_speed_not_measured(case, why):
    ph = P.phases(r2_run(**case))
    assert any(why in b for b in ph["blockers"]), ph["blockers"]
    assert "throughput" not in ph
    v, e = P.verdict({}, ph)
    assert v.startswith("speed not measured") and why in v and e is None


def test_without_a_held_back_table_the_remeasure_is_zero():
    ph = P.phases(r2_run(drop=("by kind", "h_web ")))
    assert ph["blockers"] == [] and ph["window"]["held_back_remeasure_s"] == 0.0


def test_the_phase_markers_are_the_trainers_own():
    src = (ROOT / "training" / "grow.py").read_text()
    for frag in ('log(f"lessons kept back: {len(back)}, of {len(set(back.values()))} kinds, never trained on; {len(kept_items)} of their rows measured "',
                 'f"in {spare:.0f} s', 'log(f"judged: {judged_used} pairs of answers people voted on"', 'kept from the middle band"',
                 "{'subject':<{width}} rows passes  first   last\"",
                 "{'lessons kept back (never trained on), by kind':<{width}} rows before  after\"",
                 '"seconds_a_row": round((time.time() - t0) / max(1, i), 1)', '"passes": i,', '"seconds": round(time.time() - t0)',
                 'print(json.dumps(train('):
        assert frag in src, frag
    assert P.TABLE.match(f"{'subject':<12} rows passes  first   last")
    assert P.KEPT_TABLE.match(f"{'lessons kept back (never trained on), by kind':<50} rows before  after")


def test_the_report_states_window_and_overhead_apart():
    ph = P.phases(r2_run())
    res = {"phases": {k: v for k, v in ph.items() if k != "blockers"}, "checkpoint": {}, "blockers": []}
    res["verdict"], res["extrapolation"] = P.verdict(res, ph)
    rep = P.report(res)
    assert "Speed (training window):** 9 passes over 36 rows in a window of 1847.0 s" in rep
    assert "Phase overhead (outside the window):** before it 694.0 s" in rep and "after it 371.0 s" in rep
    assert "Whole run:** 9 passes over 36 rows in 2913.5 s" in rep and "--measure-minutes" in rep
    assert "speed not measured" not in rep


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


# --- real fixture tests (regression guard for the multi-line JSON parser) ------------------------------------

FIXTURE_DIR = ROOT / "tests" / "fixtures"


def load_log_fixture(path):
    """Read a stamped log file (format '{stamp:9.1f}  {line}') into the [(stamp, text), ...] list that run() produces.
    Returns {"lines": [...], "seconds": last_stamp + 0.1, "exit": 0, "killed_by_timeout": False, "memory": []}."""
    lines = []
    rx = re.compile(r"^\s*([\d.]+)  (.*)")
    for raw in Path(path).read_text().splitlines():
        m = rx.match(raw)
        if m:
            lines.append((float(m.group(1)), m.group(2)))
    total = (lines[-1][0] + 0.1) if lines else 0.0
    return {"lines": lines, "seconds": total, "exit": 0, "killed_by_timeout": False, "memory": []}


def test_the_original_r2_fixture_parses_fully():
    """Fixture 1: 2026-11-28 original run, 9 passes. The multi-line JSON parser must find the summary and phases."""
    r = load_log_fixture(FIXTURE_DIR / "r2-train-20261128-original.log")
    _k, summ = P.summary(r["lines"])
    assert summ is not None, "summary() returned None — multi-line JSON not assembled"
    assert summ["passes"] == 9 and summ["seconds"] == 1852 and abs(summ["seconds_a_row"] - 205.8) < 0.1
    ph = P.phases(r)
    assert ph["blockers"] == [], f"unexpected blockers: {ph['blockers']}"
    w = ph["window"]
    assert w["passes_s"] > 0 and w["held_back_remeasure_s"] > 0
    assert ph["throughput"]["passes"] == 9
    assert abs(w["seconds"] - summ["seconds"]) <= 2  # phase window ≈ trainer's counter


def test_the_r2_rerun_fixture_parses_fully():
    """Fixture 2: 2026-11-29 re-run, 24 passes. Had one step record but still must parse via summary JSON."""
    r = load_log_fixture(FIXTURE_DIR / "r2-train-20261129-rerun.log")
    _k, summ = P.summary(r["lines"])
    assert summ is not None, "summary() returned None — multi-line JSON not assembled"
    assert summ["passes"] == 24 and summ["seconds"] == 4779 and abs(summ["seconds_a_row"] - 199.1) < 0.1
    ph = P.phases(r)
    assert ph["blockers"] == [], f"unexpected blockers: {ph['blockers']}"
    w = ph["window"]
    assert w["passes_s"] > 0 and w["held_back_remeasure_s"] > 0
    assert ph["throughput"]["passes"] == 24
    assert abs(w["seconds"] - summ["seconds"]) <= 2


def test_the_summary_parser_handles_multiline_json_and_reports_unverified_partials():
    """Discriminating condition: grow.py prints json.dumps(..., indent=1) so the outer '{' / '}' are bare unindented
    lines; json.loads('{') raises ValueError. The old single-line path silently skips both and returns (None, None)."""
    # multi-line block: the form grow.py actually prints (indent=1, outer braces at column 0)
    multiline = [
        (1.0, "memory guard: 20.0 GB available"),
        (5.0, "{"),
        (5.0, ' "seconds": 500,'),
        (5.0, ' "passes": 5,'),
        (5.0, ' "seconds_a_row": 100.0'),
        (5.0, "}"),
    ]
    k, s = P.summary(multiline)
    assert s is not None and s["seconds"] == 500 and s["passes"] == 5 and k == 1
    # single-line compact JSON still works (backward compat; used by synthetic test fixtures)
    compact = [(1.0, json.dumps({"seconds": 500, "passes": 5, "seconds_a_row": 100.0}))]
    _k2, s2 = P.summary(compact)
    assert s2 is not None and s2["seconds"] == 500
    # when no JSON block exists, _partial_summary finds UNVERIFIED values in individual log lines
    no_summary = [
        (1.0, 'memory guard: ...'),
        (5.0, ' "seconds": 300,'),
        (5.0, ' "passes": 3,'),
    ]
    partials = P._partial_summary(no_summary)
    assert partials.get("seconds") == "300" and partials.get("passes") == "3"
    # phases() blocker message names the specific check and includes UNVERIFIED partials
    ph = P.phases({"lines": no_summary, "seconds": 10.0})
    assert ph["blockers"]
    b = ph["blockers"][0]
    assert "compact single-line" in b and "column 0" in b and "UNVERIFIED" in b
    assert "seconds=300" in b and "passes=3" in b


def test_the_train_thread_count_is_stored_in_results(tmp_path, monkeypatch):
    """main() must store train_threads in results.json (Part 2: thread pin to physical core count)."""
    monkeypatch.setattr(P, "import_check", lambda: {"ok": True, "torch": "2.0", "transformers": "4.0", "peft": "0.7",
                                                    "torchvision_installed": False, "seconds": 0.1})
    out = tmp_path / "out"
    assert P.main(["--dry-run", "--work", str(tmp_path / "w"), "--out", str(out)]) == 0
    res = json.loads((out / "results.json").read_text())
    assert "train_threads" in res and isinstance(res["train_threads"], int) and res["train_threads"] > 0
    rep = (out / "report.md").read_text()
    assert f"Training threads: {res['train_threads']}" in rep and "OMP_NUM_THREADS" in rep
