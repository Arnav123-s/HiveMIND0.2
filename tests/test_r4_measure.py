"""scripts/r4_measure.py, offline: measurement only, held-out is held out, the body is pinned and checked, and no
verdict without its raw files."""
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import r4_measure as M  # noqa: E402


def test_the_spec_is_frozen_with_its_intent_header():
    spec = (ROOT / "docs" / "specs" / "R4.md").read_text()
    for h in ("**Objective:**", "**Non-Goals:**", "**Fake-Success:**"):
        assert h in spec


def test_integrity_holds_on_the_real_code_and_fails_on_a_practised_kind(monkeypatch):
    ok, facts = M.integrity()
    assert ok and facts["held_tasks"] == 30 and len(facts["held_out_kinds"]) == 10
    from training import exam
    real = exam.held_exam()

    class Check:
        maker = "m_born"  # a practised kind
    monkeypatch.setattr(exam, "held_exam", lambda per=3: real + [("x_m_born_0", "websites", "operate a website", "t", Check())])
    ok, facts = M.integrity()
    assert not ok and facts["tasks_not_of_a_held_out_kind"] == ["m_born"]


def test_only_sittings_can_be_issued():
    for bad in (["python", "training/grow.py", "train", "--rows", "r"], ["python", "training/grow.py", "practice"],
                ["python", "training/grow.py", "dream"], ["python", "training/grow.py", "gather"], ["x", "--int8-base"]):
        with pytest.raises(SystemExit, match="refused"):
            M.check_command(bad)
    cmds = M.plan()
    assert len(cmds) == 9 and all(not ({"train", "practice", "dream", "gather"} & set(map(str, c))) for _n, c in cmds)


def test_the_sitting_is_the_gates_own():
    wf = (ROOT / "archive" / "workflows" / "grow.yml").read_text()
    assert "training/exam.py held --seat ${{ matrix.seed }} --seats 8 --per 3 --seconds 900" in wf
    assert 'AGENT_TEAM_SOLO: "2"' in wf and 'AGENT_TEAM_SOLO_ALONE: "1"' in wf and 'HIVE_LIGHT: "1"' in wf
    held = [c for n, c in M.plan() if n.startswith("held-seat-")]
    assert [c[c.index("--seat") + 1] for c in held] == [str(k) for k in range(1, 9)]
    assert all(c[c.index("--seats") + 1] == "8" and c[c.index("--per") + 1] == "3" and c[c.index("--seconds") + 1] == "900" for c in held)
    assert M.SITTING_ENV == {"AGENT_TEAM_SOLO": "2", "AGENT_TEAM_SOLO_ALONE": "1", "HIVE_LIGHT": "1", "AGENT_TEAM_ENGINE": "gguf"}
    assert M.RUNS == __import__("training.exam", fromlist=["RUNS"]).RUNS


def test_the_body_is_fetched_at_the_verified_revision_and_checked(tmp_path, monkeypatch):
    body = {"g81trunk": b"trunk", "g39code": b"code"}
    want = {f"t80.{c}.gguf": (f"{c[:3]}/t80.{c}.gguf", hashlib.sha256(b).hexdigest()) for c, b in body.items()}
    monkeypatch.setattr(M, "expected", lambda: want)
    seen = []

    def download(repo_id, filename, repo_type, revision, token, local_dir):
        seen.append(revision)
        cell = filename.split(".")[1]
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(body[cell])
        return str(p)
    rec = M.fetch_body("t80+g81trunk,t80+g39code", tmp_path / "members", tmp_path, "tok", download=download)
    assert set(rec) == {"g81trunk", "g39code"} and (tmp_path / "members" / "t80+g39code.gguf").read_bytes() == b"code"
    assert set(seen) == {M.store()[1]} and M.store()[1] == "71f3b5baad9042e785bca254e0190cbebb7de60f"
    body["g39code"] = b"not it"
    with pytest.raises(SystemExit, match="not the verified file"):
        M.fetch_body("t80+g39code", tmp_path / "m2", tmp_path / "w2", "tok", download=download)
    with pytest.raises(SystemExit, match="in no verified record"):
        M.fetch_body("t80+g99code", tmp_path / "m3", tmp_path / "w3", "tok", download=download)


def test_every_roster_member_has_a_verified_gguf():
    want = M.expected()
    assert all(f"t80.{m.split('+', 1)[1]}.gguf" in want for m in M.roster().split(","))


def _held_file(d, seat, tasks):
    (d / f"held_{seat}.json").write_text(json.dumps({"summary": {}, "tasks": tasks}))


def test_held_scores_come_from_held_out_kinds_only_and_contamination_is_named(tmp_path):
    held, raw = tmp_path / "held", tmp_path / "raw"
    held.mkdir(); raw.mkdir()
    _held_file(held, 1, [{"id": "x_h_edit_0", "maker": "h_edit", "kind": "k", "ok": True},
                         {"id": "x_h_sim_0", "maker": "h_sim", "kind": "k", "ok": False},
                         {"id": "x_m_born_0", "maker": "m_born", "kind": "k", "ok": True}])  # a practised kind: never scored
    _held_file(held, 2, [{"id": "x_h_two_0", "maker": "h_two", "kind": "k", "ok": True}])
    r = M.read_held(held, raw, contaminated={"h_two": 3})
    assert r["rejected_not_held_out"] == ["x_m_born_0"]
    assert r["per_kind"]["h_edit"] == {"passed": 1, "sat": 1, "status": "measured"}
    assert r["per_kind"]["h_two"]["status"].startswith("CONTAMINATED")
    sc = r["held_out_score"]
    assert sc["passed"] == 1 and sc["sat"] == 2 and sc["kinds_measured"] == 2 and sc["kinds_not_measured"] == 0  # h_edit + h_sim; h_two left out
    assert (raw / "held_1.json").exists() and (raw / "held_2.json").exists()
    assert r["per_kind"]["h_quotes"]["status"] == "not sat"


def test_contamination_counts_training_rows_of_held_out_kinds(tmp_path):
    rows = tmp_path / "rows.jsonl"
    d = M.held_kind_descriptions()
    held_desc = next(iter(d))
    rows.write_text("".join(json.dumps({"kind": k}) + "\n" for k in (held_desc, held_desc, "a sum in words", "operate a website")))
    assert M.contamination(rows, d) == {d[held_desc]: 2}


def test_no_capability_verdict_without_its_raw_files(tmp_path):
    runs, raw = tmp_path / "runs", tmp_path / "raw"
    raw.mkdir()
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"verdict": "PASS", "hive": "5 of 5", "results": {"hive": [{"id": f"cap{i}", "ok": True} for i in range(5)]}}))
    assert M.read_capability(summary, runs, raw)["verdict"] is None
    for i in range(5):
        (runs / "hive" / f"cap{i}").mkdir(parents=True)
        (runs / "hive" / f"cap{i}" / "exam.json").write_text("{}")
    c = M.read_capability(summary, runs, raw)
    assert c["verdict"] == "PASS" and (raw / "capcheck-walk" / "hive" / "cap0" / "exam.json").exists()
    assert M.read_capability(tmp_path / "none.json", runs, raw)["verdict"] is None


def test_a_dry_run_checks_integrity_and_plans_without_downloading(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "fetch_body", lambda *a, **k: pytest.fail("a dry run fetches nothing"))
    monkeypatch.setattr(M, "verify_playwright", lambda: (True, None))
    assert M.main(["--dry-run", "--work", str(tmp_path / "w"), "--out", str(tmp_path / "o")]) == 0
    res = json.loads((tmp_path / "o" / "results.json").read_text())
    assert res["integrity_ok"] and res["dry_run"] and len(res["plan"]) == 9 and res["roster"].startswith("t80+g81trunk,")
    assert "# R4" in (tmp_path / "o" / "report.md").read_text()


def test_the_notebook_checks_integrity_before_running_and_holds_no_token():
    nb = json.loads((ROOT / "colab" / "r4_measure.ipynb").read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    dry = next(i for i, c in enumerate(cells) if "--dry-run" in c)
    run = next(i for i, c in enumerate(cells) if '"--seats", SEATS' in c)
    assert dry < run
    code = "\n".join(cells)
    assert 'userdata.get("HF_TOKEN")' in code and not re.search(r"hf_[A-Za-z0-9]{20,}", code)
    for c in cells:
        compile(c, "cell", "exec")


# --- new fail-closed tests ---

def test_infra_error_in_log_detects_modulenotfounderror(tmp_path):
    log = tmp_path / "task.log"
    log.write_text("starting task\nModuleNotFoundError: No module named 'playwright'\ntask exited 1\n")
    result = M.infra_error_in_log(log)
    assert result is not None and "playwright" in result


def test_infra_error_in_log_returns_none_for_clean_log(tmp_path):
    log = tmp_path / "task.log"
    log.write_text("task started\ntask passed\n")
    assert M.infra_error_in_log(log) is None


def test_held_read_with_infra_error_gives_not_measured_per_kind(tmp_path):
    held, raw = tmp_path / "held", tmp_path / "raw"
    held.mkdir(); raw.mkdir()
    # seat 1 is healthy — h_edit passes
    _held_file(held, 1, [{"id": "x_h_edit_0", "maker": "h_edit", "kind": "k", "ok": True}])
    # seat 2 has an infra error — its file exists but should be skipped
    _held_file(held, 2, [{"id": "x_h_sim_0", "maker": "h_sim", "kind": "k", "ok": False}])
    infra = {"held-seat-2": "ModuleNotFoundError: No module named 'playwright'"}
    r = M.read_held(held, raw, contaminated={}, infra_errors=infra)
    # h_edit from seat 1 is measured normally
    assert r["per_kind"]["h_edit"]["status"] == "measured"
    # h_sim from seat 2 was skipped; with infra errors present, unseen kinds get NOT_MEASURED
    assert r["per_kind"]["h_sim"]["status"].startswith(M.NOT_MEASURED)
    # infra-errored seat's file must NOT be in raw/
    assert not (raw / "held_2.json").exists()
    sc = r["held_out_score"]
    assert sc["kinds_not_measured"] > 0 and sc["kinds_measured"] >= 1


def test_a_run_level_summary_does_not_report_zero_as_score_when_all_infra_errors(tmp_path):
    held, raw = tmp_path / "held", tmp_path / "raw"
    held.mkdir(); raw.mkdir()
    # write seat files for all 8 seats but mark every seat as infra-errored
    for seat in range(1, 9):
        _held_file(held, seat, [{"id": f"x_h_edit_{seat}", "maker": "h_edit", "kind": "k", "ok": False}])
    infra = {f"held-seat-{s}": "ModuleNotFoundError: No module named 'playwright'" for s in range(1, 9)}
    r = M.read_held(held, raw, contaminated={}, infra_errors=infra)
    sc = r["held_out_score"]
    assert sc["sat"] == 0
    assert sc["kinds_measured"] == 0
    assert sc["kinds_not_measured"] > 0
    # every kind with 0 sat and infra errors must be NOT_MEASURED, never "not sat" or "measured"
    for k, v in r["per_kind"].items():
        assert v["status"].startswith(M.NOT_MEASURED), f"{k}: expected NOT_MEASURED, got {v['status']!r}"


def test_verify_playwright_fails_closed_in_dry_run(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "fetch_body", lambda *a, **k: pytest.fail("a dry run fetches nothing"))
    monkeypatch.setattr(M, "verify_playwright", lambda: (False, "playwright not installed"))
    rc = M.main(["--dry-run", "--work", str(tmp_path / "w"), "--out", str(tmp_path / "o")])
    assert rc == 1
    res = json.loads((tmp_path / "o" / "results.json").read_text())
    assert res.get("playwright_ok") is False
    assert any("playwright" in b for b in res.get("blockers", []))


def test_the_notebook_installs_playwright_and_verifies_before_running():
    nb = json.loads((ROOT / "colab" / "r4_measure.ipynb").read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    install_cell = next(c for c in cells if "grep -viE" in c)
    # playwright must NOT appear in the grep exclusion filter
    grep_line = next(line for line in install_cell.splitlines() if "grep -viE" in line)
    assert "playwright" not in grep_line, f"playwright still excluded from install: {grep_line!r}"
    # playwright install chromium must appear in the same cell
    assert "playwright" in install_cell and "install" in install_cell and "chromium" in install_cell


def test_verify_playwright_uses_context_manager_not_dunder_exit(monkeypatch):
    """Regression: the old code called p.__exit__(None,None,None) on the Playwright object returned
    by sync_playwright().__enter__(), which raises AttributeError because that object has no __exit__.
    The fix uses `with sync_playwright() as p:` so __exit__ is called on the context-manager wrapper.

    Two checks:
    1. STRUCTURAL: the snippet passed to subprocess must use `with sync_playwright()` and must NOT
       call __exit__ directly — this directly detects the bug pattern.
       OLD snippet: "p=sync_playwright().__enter__(); ...; p.__exit__(None,None,None)"
         → "with sync_playwright()" absent → assertion fails ✗  (test fails on old code)
       NEW snippet: "with sync_playwright() as p:\n    b = p.chromium.launch()..."
         → "with sync_playwright()" present, ".__exit__" absent → both pass ✓

    2. BEHAVIOURAL: exec the full snippet with sys.modules patched so the playwright import resolves
       to a fake whose Playwright object has NO __exit__ attribute (matches real API shape).
       OLD snippet body calls p.__exit__(...) → AttributeError → AssertionError ✗
       NEW snippet body uses `with`, __exit__ called only on the context-manager wrapper → no error ✓
    """
    import sys as _sys
    import types as _types

    captured = {}

    def fake_run(args, **kwargs):
        snippet = args[2] if len(args) > 2 else ""
        captured["snippet"] = snippet

        class _FakeResult:
            returncode = 0
            stdout = "ok\n"
            stderr = ""

        return _FakeResult()

    monkeypatch.setattr(M.subprocess, "run", fake_run)
    M.verify_playwright()
    snippet = captured.get("snippet", "")

    # 1. structural check
    assert "with sync_playwright()" in snippet, (
        f"snippet does not use context manager — old __enter__/__exit__ pattern still present: {snippet!r}"
    )
    assert ".__exit__" not in snippet, (
        f"snippet calls __exit__ directly on Playwright object — this is the bug: {snippet!r}"
    )

    # 2. behavioural check: inject a fake playwright module so the import in the snippet resolves,
    #    then exec the snippet; a fake Playwright object with NO __exit__ is returned by __enter__.
    class _FakeBrowser:
        def close(self): pass

    class _FakePlaywright:
        """Real Playwright object: has chromium, has NO __exit__."""
        @property
        def chromium(self):
            class _Ch:
                def launch(self_inner): return _FakeBrowser()
            return _Ch()

    class _FakeCtxManager:
        """sync_playwright() returns this; __enter__ returns _FakePlaywright (no __exit__ on it)."""
        def __enter__(self): return _FakePlaywright()
        def __exit__(self, *a): pass

    fake_pw_module = _types.ModuleType("playwright.sync_api")
    fake_pw_module.sync_playwright = _FakeCtxManager

    saved = {}
    for key in ("playwright", "playwright.sync_api"):
        saved[key] = _sys.modules.get(key)
        _sys.modules[key] = fake_pw_module

    try:
        exec(compile(snippet, "<verify_snippet>", "exec"), {"print": print})  # noqa: S102
    except AttributeError as exc:
        raise AssertionError(
            f"snippet raised AttributeError with real API shape (no __exit__ on Playwright object): {exc}\n"
            f"snippet was:\n{snippet}"
        ) from exc
    finally:
        for key, val in saved.items():
            if val is None:
                _sys.modules.pop(key, None)
            else:
                _sys.modules[key] = val
