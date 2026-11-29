"""scripts/regen_rows.py, offline: fresh seeds only, practice only, the strict checker and quarantine required, rows
screened (held-out stops, dumps dropped), and a cut-off run goes on without redoing a shard."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import r4_measure as M  # noqa: E402
import regen_rows as R  # noqa: E402


def test_the_spec_is_frozen_with_its_intent_header():
    spec = (ROOT / "docs" / "specs" / "J4-row-regen.md").read_text()
    assert all(h in spec for h in ("**Objective:**", "**Non-Goals:**", "**Fake-Success:**"))


def test_seeds_are_fresh_and_never_an_exams():
    seeds = [R.seed(k) for k in range(1, R.SEED_MAX_K + 1)]
    assert min(seeds) == 18_810_001 and max(seeds) == 18_810_999
    for s in seeds:
        assert not (10_000_000 <= s < 10_100_000) and s < 20_000_000 and s != 19_990_001
    for k in (0, 1000):
        with pytest.raises(SystemExit):
            R.seed(k)
    # practice draws from 10M up by the generator's own rule (never an exam's seed range)
    assert "seeds from ten million up" in (ROOT / "training" / "grow.py").read_text()


def test_the_command_is_the_archived_practice_jobs_own():
    wf = (ROOT / "archive" / "workflows" / "grow.yml").read_text()
    assert 'grow.py practice --seed $((10000000 + ${{ github.run_number }} * 100 + ${{ matrix.shard }})) --tasks "${{ inputs.tasks || \'8\' }}" --minutes 210 --level "$LEVEL"' in wf
    assert 'HIVE_TASK_SECONDS: "600"' in wf and "LEVEL: ${{ inputs.practice_level || 'ladder' }}" in wf
    c = R.command(3, "rows_3.jsonl")
    assert c[1:] == ["training/grow.py", "practice", "--seed", "18810003", "--tasks", "8", "--minutes", "210", "--level", "ladder", "--out", "rows_3.jsonl"]
    assert R.PRACTICE_ENV["HIVE_TASK_SECONDS"] == "600"


def test_only_practice_and_the_runtime_can_run():
    R.check_command(R.command(1, "x"))
    R.check_command([sys.executable, "-m", "team.ternary", "install"])
    for bad in (["py", "training/grow.py", "train", "--rows", "x"], ["py", "training/grow.py", "dream"], ["py", "training/grow.py", "gather"],
                ["py", "training/exam.py", "sit"], ["py", "-m", "team.ternary", "ask", "t80", "hi"], ["py", "training/grow.py", "practice", "--int8-base"]):
        with pytest.raises(SystemExit, match="refused"):
            R.check_command(bad)


def test_the_strict_checker_and_the_quarantine_are_required(tmp_path, monkeypatch):
    ok, f = R.checker_state()
    assert ok and f["quarantine_keys"] == 14 and set(f["kinds"].values()) == {"eval_v2", "exact_file"}
    monkeypatch.setattr(R, "EXACT_FILE", set())
    ok, f = R.checker_state()
    assert not ok and f["unclassified_web_kinds"] == ["h_quotes", "h_table"]
    monkeypatch.setattr(R, "EXACT_FILE", {"h_quotes", "h_table"})
    from training import quarantine
    monkeypatch.setattr(quarantine, "FILE", tmp_path / "absent.jsonl")
    ok, f = R.checker_state()
    assert not ok and "missing" in f["quarantine_error"]


def _row(task, kind, member, typ, answer=None):
    ms = [{"role": "system", "content": "o"}, {"role": "user", "content": task}]
    if answer is not None:
        ms.append({"role": "user", "content": f"OUTPUT:\n{answer}\n\nMore?"})
    return {"task": task, "kind": kind, "seed": "s", "member": member, "type": typ, "messages": ms, "output": f"{task}{member}{typ}"}


def test_the_screen():
    held = M.held_kind_descriptions()
    web = {"a fact found on the open web": "h_web"}
    clean = [_row("sum", "a sum in words", 1, "first"), _row("sum", "a sum in words", 1, "done", "42")]
    dump = [_row("river", "a fact found on the open web", 2, "first"),
            _row("river", "a fact found on the open web", 2, "done", '{"entities": {"Q1": {"claims": {}}}}')]
    honest = [_row("river", "a fact found on the open web", 1, "done", "499 km")]
    kept, dropped = R.screen(clean + clean[:1] + dump + honest, held, web)
    assert len(kept) == 3 and dropped == {"dump_shaped_web_groups": 1, "rows_dropped": 2}  # the duplicate gone too
    with pytest.raises(SystemExit, match="held-out kind"):
        R.screen(clean + [_row("x", next(iter(held)), 1, "first")], held, web)


def test_a_run_makes_rows_and_a_cut_off_run_goes_on_without_redoing_a_shard(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "t")
    monkeypatch.setattr(M, "fetch_body", lambda *a, **k: {"g81trunk": {}})
    ran = []

    def run_logged(name, cmd, logs, env, timeout_s):
        ran.append(name)
        if name.startswith("practice-"):
            out = Path(cmd[cmd.index("--out") + 1])
            k = int(name.split("-")[1])
            out.write_text("".join(json.dumps(_row(f"t{k}-{i}", "a sum in words", 1, "first")) + "\n" for i in range(4)))
            (logs / f"{name}.log").write_text(json.dumps({"practice": R.seed(k), "tasks": 8, "right": 2, "rows": 4}) + "\n")
        return {"exit": 0, "seconds": 1, "log": f"logs/{name}.log"}
    monkeypatch.setattr(M, "run_logged", run_logged)
    out = tmp_path / "out"
    assert R.main(["--target", "8", "--max-shards", "5", "--work", str(tmp_path / "w"), "--out", str(out)]) == 0
    m = json.loads((out / "manifest.json").read_text())
    assert m["rows"] == 12 and m["shards_done"] == [1, 2, 3] and m["tasks_practised"] == 24 and m["tasks_confirmed"] == 6
    assert m["checker_version"]["eval"] == "v2" and re.fullmatch(r"[0-9a-f]{40}", m["checker_version"]["repo_commit"])
    assert m["seed_range"] == "18810001-18810003" and m["held_out_kinds_excluded"]
    assert len((out / "rows.jsonl").read_text().splitlines()) == 12
    ran.clear()
    assert R.main(["--target", "16", "--max-shards", "5", "--work", str(tmp_path / "w"), "--out", str(out)]) == 0
    assert [n for n in ran if n.startswith("practice-")] == ["practice-4", "practice-5"]  # 1-3 were done: not redone
    assert json.loads((out / "manifest.json").read_text())["rows"] == 20


def test_a_dry_run_plans_without_downloading(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "fetch_body", lambda *a, **k: pytest.fail("a dry run fetches nothing"))
    assert R.main(["--dry-run", "--max-shards", "3", "--work", str(tmp_path / "w"), "--out", str(tmp_path / "o")]) == 0
    res = json.loads((tmp_path / "o" / "results.json").read_text())
    assert res["checker_ok"] and res["dry_run"] and len(res["plan"]) == 3 and "--seed 18810001" in res["plan"][0]


def test_the_notebook_dry_runs_first_and_holds_no_token():
    nb = json.loads((ROOT / "colab" / "regen_rows.ipynb").read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert next(i for i, c in enumerate(cells) if "--dry-run" in c) < next(i for i, c in enumerate(cells) if '"--target"' in c)
    code = "\n".join(cells)
    assert 'userdata.get("HF_TOKEN")' in code and not re.search(r"hf_[A-Za-z0-9]{20,}", code)
    for c in cells:
        compile(c, "cell", "exec")
