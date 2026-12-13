"""Tiny protocol fixtures only. Nothing here is a training source."""
import bz2
from hashlib import sha1
from io import BytesIO, StringIO
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from xml.sax.saxutils import escape

from .common import Fetch
from . import wiki


def base36(raw):
    value = int(sha1(raw).hexdigest(), 16)
    out = ""
    while value:
        value, idx = divmod(value, 36)
        out = "0123456789abcdefghijklmnopqrstuvwxyz"[idx] + out
    return out.zfill(31)


def rev(text, number=1, stamp="2021-04-05T08:45:53Z", user="Sample", digest=None, parent=0):
    raw = text.encode()
    return (f"<revision><id>{number}</id><parentid>{parent}</parentid>"
            f"<timestamp>{stamp}</timestamp><contributor><username>{user}</username></contributor>"
            f'<text bytes="{len(raw)}">{escape(text)}</text><sha1>{digest or base36(raw)}</sha1></revision>')


def page(title, revisions, namespace=0, number=4):
    return (f"<page><title>{title}</title><ns>{namespace}</ns><id>{number}</id>"
            + "".join(revisions) + "</page>")


def stream(db, *pages):
    return ('<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.10/"><siteinfo>'
            f'<dbname>{db}</dbname></siteinfo>' + "".join(pages) + "</mediawiki>").encode()


def index(src, body, name="-pages-meta-history.xml.bz2"):
    return (f'<files><file name="{src["id"]}{name}" source="original">'
            f'<sha1>{sha1(body).hexdigest()}</sha1></file></files>').encode()


class WikiTest(unittest.TestCase):
    def setUp(self):
        self.src = wiki._pin("en", "wikinews")
        self.news = "{{date|April 5, 2021}}\n" + "of the and in on as by & <word> " * 30 + "\n[[Category:News]]"
        self.excluded = []

    def parse(self, src, *pages, db=None):
        stream_bytes = stream(db or src["lang"] + src["project"], *pages)
        return list(wiki._history(BytesIO(stream_bytes), src, src, self.excluded.append))

    def test_catalog(self):
        sources = json.loads(Path(wiki.__file__).with_name("wiki.json").read_bytes())
        self.assertEqual(len({s["id"] for s in sources}), 15)
        for src in sources:
            wiki.validate(src)
            with self.assertRaises(ValueError):
                wiki.validate(dict(src, revision="latest"))
        with self.assertRaises(ValueError):
            wiki._time("2021-10-10")
        with self.assertRaises(ValueError):
            wiki._time("2021-02-30T01:00:00Z")

    def test_xml_to_fetch_cache(self):
        src = self.src
        data = bz2.compress(stream("enwikinews", page("Report", [rev(self.news)])))
        listing = index(src, data, "-pages-meta-history1.xml-p1p230.bz2")
        calls = []
        def opener(req, timeout):
            calls.append(req.full_url)
            raw = BytesIO(listing if req.full_url.endswith("xml") else data)
            raw.geturl = lambda: req.full_url
            raw.headers = {}
            return raw
        with tempfile.TemporaryDirectory() as cache:
            log = StringIO()
            fetch = Fetch(Path(cache), log, opener=opener)
            rows = list(wiki.records(src, fetch, self.excluded.append))
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["share"], "reporting")
            proof = row["evidence"]
            self.assertEqual(row["raw"], self.news.encode()[proof["byte_start"]:proof["byte_end"]])
            self.assertNotIn(b"Category:", row["raw"])
            self.assertIn(b"& <word>", row["raw"])
            self.assertEqual(row["first_pub_date"], "2021-04-05T08:45:53Z")
            self.assertIn(row["collection_key"], row["family_keys"])
            self.assertEqual(len(log.getvalue().splitlines()), 2)
            self.assertEqual(len(calls), 2)
            self.assertTrue(calls[-1].endswith("history1.xml-p1p230.bz2"))
            replay = Fetch(Path(cache), StringIO(), offline=True)
            self.assertEqual(rows, list(wiki.records(src, replay, self.excluded.append)))

    def test_reject_history_forgery(self):
        with self.assertRaisesRegex(ValueError, "SHA1"):
            self.parse(self.src, page("Wrong", [rev(self.news, digest="f"*40)]))
        with self.assertRaisesRegex(ValueError, "database"):
            self.parse(self.src, page("Wrong", [rev(self.news)]), db="enwiki")
        for name in ("-pages-articles.xml.bz2", "-pages-meta-history3.xml.bz2",
                     "/../../evil-pages-meta-history.xml.bz2"):
            with self.assertRaises(ValueError):
                wiki._shards(self.src, BytesIO(index(self.src, b"bad", name)))

    def test_history_codec_choice(self):
        seven = index(self.src, b"alternate", "-pages-meta-history.xml.7z")
        selected, = wiki._shards(self.src, BytesIO(seven))
        self.assertEqual(selected["url"], self.src["single_history_7z_url"])
        both = seven.removesuffix(b"</files>") + index(self.src, b"ordinary").removeprefix(b"<files>")
        selected, = wiki._shards(self.src, BytesIO(both))
        self.assertEqual(selected["url"], self.src["single_history_url"])

    @unittest.skipUnless(shutil.which("7zz") or shutil.which("7z"), "optional 7z utility unavailable")
    def test_stream_real_7z(self):
        tool = shutil.which("7zz") or shutil.which("7z")
        content = stream("enwikinews", page("Report", [rev(self.news)]))
        member = "-pages-meta-history.xml.7z"
        with tempfile.TemporaryDirectory() as folder:
            name = self.src["id"] + member
            archive = Path(folder) / name
            manifest = Path(folder) / "list.xml"
            def fetch(src):
                return archive if src["url"].endswith(".7z") else manifest
            for suffix in ["", "unexpected.xml"]:
                # The first invocation reproduces the WMF stdin convention.
                # Appending another member must fail even if the XML is valid.
                subprocess.run([tool, "a", "-mx=1", "-si" + suffix, name], cwd=folder,
                               input=content, capture_output=True, check=True)
                manifest.write_bytes(index(self.src, archive.read_bytes(), member))
                if not suffix:
                    row, = wiki.records(self.src, fetch, self.excluded.append)
                    self.assertEqual(row["share"], "reporting")
                else:
                    with self.assertRaisesRegex(ValueError, "unexpected 7z"):
                        list(wiki.records(self.src, fetch, self.excluded.append))
                self.assertEqual(sorted(p.name for p in Path(folder).iterdir()), [name, "list.xml"])

    def test_reject_unverifiable(self):
        for message in (rev(self.news, stamp="2022-05-02T00:00:00Z"),
                        rev(self.news, user="TransitBot"), rev(self.news, parent=9),
                        rev(self.news, stamp="2005-09-01T00:00:00Z"),
                        rev(self.news + " machine-generated "), rev(self.news, user="")):
            self.assertFalse(self.parse(self.src, page("Early", [message])))
        self.assertTrue(self.excluded)

    def test_earliest_body_across_header_only_edits(self):
        original = self.news.partition("}}")[2]
        updated = rev(self.news, 2, "2021-04-08T09:00:00Z", parent=1)
        item, = self.parse(self.src, page("Article", [rev(original), updated]))
        self.assertEqual(item["first_pub_date"], "2021-04-05T08:45:53Z")
        self.assertEqual(item["evidence"]["revision_id"], "2")
        self.assertEqual(item["evidence"]["first_section_revision"], "1")
        # A later human metadata edit cannot relabel a bot's output.
        self.assertFalse(self.parse(self.src, page("Bot", [
            rev(original, user="ArchiveBot"), updated])))

    def test_unrelated_discussions_are_not_merged_by_generic_board_name(self):
        def discussion(first, second):
            return ("the and in on as by of for " * 14 + f"[[User:{first}]] 01:01 (UTC)\n"
                    + "the and in on as by of for " * 13 + f"[[User:{second}]] 01:02 (UTC)\n")
        text = discussion("One", "Two") + "== Second ==\n" + discussion("Three", "Four")
        revisions = [rev(who, i, user=who, parent=i-1)
                     for i, who in enumerate(["One", "Two", "Three"], 1)]
        revisions.append(rev(text, 4, user="Four", parent=3))
        x, y = self.parse(self.src, page("Board", revisions, 4))
        self.assertTrue(set(x["family_keys"]).isdisjoint(y["family_keys"]))

    def test_instruction_template(self):
        first = list(wiki._task_keys("Please review [[one]] before applying 4 changes."))
        again = list(wiki._task_keys("Please review [[two]] before applying 8 changes."))
        self.assertTrue(first)
        self.assertEqual(first, again)

    def test_section_dates_and_roles(self):
        msg = "the and in on as by of for " * 9
        a, b = "[[User:First]] 03:01, 5 April 2021 (UTC)\n", "[[User:Last]] 09:00, 5 April 2021 (UTC)\n"
        thread = "== First ==\nPlease " + msg + a + msg + b + msg + a
        both = thread + "== Other ==\n" + msg + b + msg + a
        self.assertFalse(self.parse(self.src, page("Copied", [rev(both)], 1)))
        rows = self.parse(self.src, page("Talk:First", [
            rev(msg + a, 1, user="First"), rev(thread, 2, user="Last", parent=1),
            rev(both, 3, "2021-04-08T09:00:00Z", "First", parent=2)], 1))
        self.assertEqual([r["share"] for r in rows], ["dialogues", "forums"])
        self.assertEqual(rows[0]["raw"], thread.encode())
        self.assertEqual(rows[0]["evidence"]["first_section_revision"], "2")
        self.assertEqual(len(rows[0]["evidence"]["speaker_edits"]), 2)
        self.assertEqual(rows[1]["first_pub_date"], "2021-04-08T09:00:00Z")
        self.assertNotEqual(rows[0]["collection_key"], rows[1]["collection_key"])
        self.assertIn(wiki._author("First"), rows[0]["family_keys"])

    def test_work_link_and_genre(self):
        src = wiki._pin("es", "wikisource")
        root = "{{header|autor=Nombre}}\n{{PD-old}}\n[[Categoría:Novelas]]\n[[en:Same Work]]"
        prose = "el y con una de para que las la los " * 30
        rows = self.parse(src, page("Obra", [rev(root)]),
                          page("Obra/1", [rev(prose, 2)], number=5),
                          page("Obra/2", [rev(prose + ".", 3)], number=6))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["share"], "fiction")
        self.assertEqual(rows[0]["raw"], prose.encode())
        self.assertIn("work:same work", rows[0]["family_keys"])
        self.assertIn("author:nombre", rows[0]["family_keys"])
        self.assertEqual(rows[0]["evidence"]["parent_work"]["revision_id"], "1")
        self.assertEqual(rows[0]["collection_key"], rows[1]["collection_key"])
        self.assertFalse(self.parse(src, page("Novela", [rev(prose)])))

    def test_zh_and_technical(self):
        src = wiki._pin("zh", "wikisource")
        prose = "示例文字。" * 60
        rows = self.parse(src, page("散文", [rev("{{PD-old}}\n" + prose)]))
        self.assertEqual(rows[0]["share"], "essays")
        self.assertEqual(rows[0]["raw"], ("\n" + prose).encode())
        for project, expected in (("wikibooks", "technical"), ("wikivoyage", "reference")):
            src = wiki._pin("zh", project)
            row, = self.parse(src, page("計算機", [rev(prose)]))
            self.assertEqual(row["share"], expected)
            self.assertFalse(self.parse(src, page("計算機", [rev(self.news)])))
