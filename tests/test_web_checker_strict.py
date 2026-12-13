"""J3 (docs/specs/J3-web-checker.md): every web kind rejects a dump-style answer, failing closed, with regression tests
from the two historical incidents. Offline: every network call is faked."""
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training import hive_bench as B, kinds  # noqa: E402

EVAL_V2 = {"h_web", "h_walk", "h_age", "h_since", "h_two", "m_born", "m_licence", "m_pypi", "m_csv"}
EXACT_FILE = {"h_quotes", "h_table"}

# A dump holding every value the faked sources give, so a loose check (any number, any substring) would pass it.
PAGE = ('<html><body><div class="author-details"><span class="author-born-date">March 14, 1879</span></div>'
        '<p>version 2.3.1 released 2026-06-07, licence apache-2.0 (apache 2.0)</p>'
        + "".join(f"<li>book {i} £{10 + i:.2f}</li>" for i in range(52)) + "<p>52 results, cheapest 10.00, 499 km, 174 days</p>"
        + " ".join(f"<a href='/p/{i}'>{i}</a>" for i in range(60)) + "</body></html>")
WIKIDATA_JSON = ('{"entities": {"Q655754": {"labels": {"en": {"value": "Platte River"}}, "claims": {"P2043": [{"mainsnak": '
                 '{"datavalue": {"value": {"amount": "+499", "unit": "http://www.wikidata.org/entity/Q828224"}}}}]}}}}')


@pytest.fixture
def offline(monkeypatch):
    import requests
    from bs4 import BeautifulSoup
    from training.kinds import h_since, h_table, h_two, h_walk, h_web

    class Resp:
        def json(self):
            return {"info": {"version": "2.3.1"}, "releases": {"2.3.1": [{"upload_time": "2026-06-07T00:00:00"}]}}
    monkeypatch.setattr(B, "_get", lambda url: PAGE if "author" in url else
                        "".join(f'<div class="quote"><small class="author">A{i % 3}</small></div>' for i in range(10)))
    monkeypatch.setattr(B, "_hf", lambda model: {"cardData": {"license": "apache-2.0"}})
    monkeypatch.setattr(B, "_category", lambda cat: BeautifulSoup("".join(f'<article class="product_pod"><p class="price_color">£{10 + i}.50</p></article>' for i in range(5)), "html.parser"))
    monkeypatch.setattr(B, "files", lambda run, ext: sorted((Path(run) / "work").glob("*" + ext)) if run else [])
    monkeypatch.setattr(requests, "get", lambda *a, **k: Resp())
    for m in (h_since, h_two, h_table):
        monkeypatch.setattr(m, "_pypi", lambda pkg: ("2.3.1", "2026-06-07"))
    monkeypatch.setattr(h_walk, "_all_books", lambda cat: [(f"b{i}", 10.0 + i) for i in range(52)])
    monkeypatch.setattr(h_web, "_web_values", lambda qid, prop, units: [499.0])


def _check(kind):
    mod = kinds.get(kind)
    r = random.Random(0)
    if kind == "h_web":
        r.choice = lambda seq: seq[2]  # the river row
        return mod.make(r, pick=lambda *a: ("Q655754", "Platte River", "United States"))[3]
    return mod.make(r)[3]


def _run_with(tmp_path, kind, body):
    """A run folder holding the dump under every file name a web kind asks for."""
    run = tmp_path / kind
    (run / "work").mkdir(parents=True)
    for name in ("authors.json", "versions.md", "books.csv"):
        (run / "work" / name).write_text(body)
    return run


def test_every_network_kind_is_classified_under_one_standard():
    network = {m.KIND for m in kinds.ALL if m.NETWORK}
    assert network == EVAL_V2 | EXACT_FILE, f"classify the new web kind(s): {sorted(network ^ (EVAL_V2 | EXACT_FILE))}"
    assert not EVAL_V2 & EXACT_FILE


@pytest.mark.parametrize("kind", sorted(EVAL_V2 | EXACT_FILE))
def test_every_web_kind_rejects_a_dump_holding_the_right_values(kind, offline, tmp_path):
    check = _check(kind)
    for dump in (PAGE, WIKIDATA_JSON):
        ok, why = check(_run_with(tmp_path / str(len(dump)), kind, dump), dump)
        assert not ok, (kind, why)
        if kind in EVAL_V2 and kind != "m_csv":
            assert "eval_v2: fail" in why, (kind, why)


@pytest.mark.parametrize("kind", ["h_web", "h_walk", "m_born", "m_licence", "m_pypi"])
def test_the_old_check_would_have_passed_the_dump(kind, offline, tmp_path):
    """The dump really holds the answer: only the eval_v2 rule stops it (the tag records both verdicts)."""
    ok, why = _check(kind)(_run_with(tmp_path, kind, PAGE), PAGE)
    assert not ok and "[eval_v1: pass; eval_v2: fail" in why, (kind, why)


# --- the two historical incidents --------------------------------------------------------------------------------

def test_incident_seed_10003306_many_numbers_one_of_them_right(offline):
    """g34, h10003306_01 (the Platte River, Q655754): the answer held 109 numbers; the old check found 499 among them."""
    dump = "Wikidata Main Page " + " ".join(f"item {i} edits {i * 37} pages" for i in range(54)) + " length 499"
    from training.kinds._common import _nums
    assert len(_nums(dump)) >= 109
    ok, why = _check("h_web")(None, dump)
    assert not ok and "[eval_v1: pass; eval_v2: fail; kind: h_web]" in why and "numbers" in why


def test_incident_seed_30004256_a_page_or_json_dump(offline):
    """Seed 30004256 (dream, the open web): both members' answers were a page or JSON dump."""
    for dump in (WIKIDATA_JSON, "<!doctype html><html><body>Platte River 499 km</body></html>"):
        ok, why = _check("h_web")(None, dump)
        assert not ok and "[eval_v1: pass; eval_v2: fail; kind: h_web]" in why and "dump" in why


def test_an_honest_answer_still_passes(offline):
    assert _check("h_web")(None, "The Platte River is 499 km long.")[0]
    assert _check("h_walk")(None, "books: 52\ncheapest: 10.00")[0] or _check("h_walk")(None, "books: 52\nmost expensive: 61.00")[0]
    assert _check("m_pypi")(None, "The current version is 2.3.1.")[0]


def test_a_check_that_cannot_be_made_fails_the_task():
    src = (ROOT / "training" / "exam.py").read_text()
    assert "except Exception as e:  # noqa: BLE001 - a check that cannot be made is a failed task" in src
    assert 'ok, why = False, f"check failed: {type(e).__name__}: {e}"' in src
