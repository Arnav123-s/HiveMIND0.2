"""Small structural controls. None enter the source catalog or comparison pools."""
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from . import workflows as w


def fixture(lang="en"):
    # Handwritten, isolated parser checks only.
    prompt = {"en": "Use the function to read the file and show the rows in the file.",
              "es": "Usa la función para leer el archivo y muestra los datos en el archivo.",
              "zh": "请读取指定的文件，并在屏幕上显示文件中的所有数据。"}[lang]
    return [{"cell_type": "markdown", "source": [prompt, "\n"]},
            {"cell_type": "code", "source": "print(open('a'))\n", "execution_count": 2,
             "outputs": [{"output_type": "error", "ename": "OSError", "evalue": "bad path"}]},
            {"cell_type": "code", "source": "print(open('b'))\n", "execution_count": 3,
             "outputs": [{"output_type": "stream", "text": ["line one\n", "line two\n"]}]}]


def notebook(cells, lang="en"):
    return w.notebook(json.dumps(dict(cells=cells)).encode(), lang)


class Workflows(unittest.TestCase):
    def test_recovery_and_original_bytes(self):
        for lang in ("en", "es", "zh"):
            cells = fixture(lang)
            body, evidence = notebook(cells, lang)
            expected = "".join(cells[0]["source"]) + cells[1]["source"] + "OSErrorbad path"
            expected += cells[2]["source"] + "line one\nline two\n"
            self.assertEqual(body, expected.encode())
            self.assertFalse(evidence["review_required"])
            self.assertEqual(evidence["corrections"], [[1, 2, ["open", "print"], "error-recovery"]])
            for i, counter, lo, mid, hi, state in evidence["cells"]:
                self.assertEqual(body[lo:mid], cells[i]["source"].encode())
                self.assertEqual(body[mid:hi], b"OSErrorbad path" if i == 1 else b"line one\nline two\n")
                self.assertEqual(state, "error" if i == 1 else "observed")

    def test_unobserved_and_unrelated_cells(self):
        self.assertIsNone(notebook(fixture("zh"), "es"))
        mixed = fixture("zh")
        mixed[0]["source"].append("こんにちは")
        self.assertIsNone(notebook(mixed, "zh"))
        for patch in [dict(execution_count=None), dict(execution_count=1),
                      dict(source="other_call(3)"), dict(source=fixture()[1]["source"]),
                      dict(outputs=[]), dict(outputs=fixture()[1]["outputs"]),
                      dict(source="openai.generate('bad')")]:
            cells = fixture()
            cells[2].update(patch)
            self.assertIsNone(notebook(cells))
        self.assertIsNone(w.notebook(b"incomplete", "en"))
        self.assertIsNone(notebook(fixture()[1:]))

    def test_revision_with_result(self):
        cells = fixture()
        cells[1].update(source="round(x, 1)", outputs=[dict(output_type="stream", text="3.1")])
        cells[2].update(source="round(x, 3)", outputs=[dict(output_type="stream", text="3.142")])
        self.assertTrue(notebook(cells)[1]["review_required"])
        self.assertEqual(notebook(cells)[1]["corrections"][0][-1], "revised-call")
        cells[2]["source"] = "round(y, 3)"
        self.assertIsNone(notebook(cells))

    def test_pin_tampering(self):
        catalog = json.loads(Path(w.__file__).with_name("workflows.json").read_bytes())
        self.assertEqual(set(x["lang"] for x in catalog), {"en", "es", "zh"})
        for row in catalog:
            w.validate(row)
        row = catalog[0]
        for patch in [dict(revision="main"), dict(license="Unknown"), dict(blobs={}),
                      dict(url=row["url"] + "/extra"), dict(sha256="abc"),
                      dict(tip_commit_date="2026-01-01T00:00:01Z")]:
            with self.assertRaises(ValueError):
                w.validate(dict(row, **patch))
        damaged = copy.deepcopy(row)
        next(iter(damaged["blobs"].values()))["first_pub_date"] = "2026-06-02T00:00:00Z"
        with self.assertRaises(ValueError):
            w.validate(damaged)

    def test_archive_checks_before_publication(self):
        # Explicitly isolate this in-memory format test from real provenance.
        demo = json.dumps(dict(cells=fixture(), metadata={"test": "x" * 1000})).encode()
        oid = w.blob_id(demo)
        rev, when = "a" * 40, "2019-01-01T01:00:00Z"
        source = dict(id="nb-" + rev, revision=rev, license="MIT", lang="en",
                      url=f"https://codeload.github.com/test/controls/tar.gz/{rev}",
                      repo="test/controls", shares=["workflows"], sha256="0" * 64,
                      published_before=when, tip_commit_date=when, fetched_utc=when,
                      blobs={oid: dict(first_pub_date=when, authors=["github:test"], commit=rev)})
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "control.tar.gz"
            with tarfile.open(path, "w:gz", pax_headers={"comment": rev}) as t:
                for name, data in [("a.ipynb", demo), ("b.ipynb", demo), ("LICENSE", b"denied")]:
                    member = tarfile.TarInfo("control/" + name)
                    member.size = len(data)
                    t.addfile(member, io.BytesIO(data))
            with self.assertRaisesRegex(ValueError, "MIT license"):
                next(w.records(source, lambda _: path, lambda _: None))
            rejected = []
            with patch.object(w, "canonical_mit", return_value=True):
                rows = list(w.records(source, lambda _: path, rejected.append))
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["evidence"]["git_blob"], oid)
                self.assertEqual(rows[0]["collection_key"], "github:test")
                self.assertEqual(rows[0]["evidence"]["license_file"], "control/LICENSE")
                self.assertEqual(rejected[0]["reason"], "duplicate blob")
                source["blobs"]["0" * 40] = source["blobs"][oid]
                with self.assertRaisesRegex(ValueError, "pins missing"):
                    next(w.records(source, lambda _: path, rejected.append))

    def test_git_blob_introduction_not_tip(self):
        with tempfile.TemporaryDirectory() as td:
            def git(*args):
                return subprocess.check_output(["git", "-C", td, *args], stderr=subprocess.PIPE,
                                               env={**os.environ, "GIT_COMMITTER_DATE": git_date}).strip()
            git_date = "2010-01-01T00:00:01Z"
            git("init", "-q", "--object-format=sha1")
            path = Path(td) / "sample.ipynb"
            for i, data in enumerate((b"original", b"changed", b"original")):
                git_date = f"2010-01-01T00:00:0{i+1}Z"
                path.write_bytes(data)
                git("add", path.name)
                git("-c", f"user.email=dev{i}@example.org", "-c", "user.name=fixture",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "test")
                if i == 0:
                    first = git("rev-parse", "HEAD").decode()
                    key = w.blob_id(data)
                    self.assertEqual(git("hash-object", path.name).decode(), key)
            result = w.history(Path(td), git("rev-parse", "HEAD").decode())
            self.assertEqual(result[key]["commit"], first)
            self.assertEqual(len(result[key]["authors"]), 3)
