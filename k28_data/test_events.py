"""Offline public-push adapter controls. All payloads are test-only."""
import copy
import gzip
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from . import events
from .common import check_source

# Public MIT boilerplate, with a local test copyright line.
MIT = b"""MIT License

Copyright (c) 2019 Local fixture

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


class EventTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.source = events._entry(events._HOURS[0])
        self.ev = {
            "id": "1142", "type": "PushEvent", "public": True,
            "repo": {"name": "test-owner/test-notebook"},
            "created_at": "2019-10-17T12:39:00Z",
            "payload": {"size": 1, "distinct_size": 1, "ref": "refs/heads/branch",
                        "head": "a"*40, "before": "b"*40,
                        "commits": [{"sha": "a"*40, "message": "Fix notebook", "distinct": True}]},
        }
        self.data = self.root / "sample.gz"
        self.grant = self.root / "LICENSE"
        self.grant.write_bytes(MIT)
        self.archive = self.root / "sample.tar.gz"

    def write(self, events_list):
        with gzip.open(self.data, "wb") as f:
            for ev in events_list:
                f.write(json.dumps(ev).encode() + b"\n")

    def test_fixed_catalog(self):
        entries = json.loads(Path(events.__file__).with_suffix(".json").read_bytes())
        self.assertEqual([s["revision"] for s in entries], list(events._HOURS))
        midnight = events._entry("2020-01-01-00")
        self.assertEqual(midnight["published_before"], "2020-01-01T00:59:59Z")
        self.assertTrue(midnight["url"].endswith("/2020-01-01-0.json.gz"))
        for item in entries:
            check_source(item)
            events.validate(item)
            with self.assertRaises(ValueError):
                events.validate(dict(item, url="https://data.gharchive.org/latest.json.gz"))

    def test_no_bot_private_tag_mixed_or_misdirected_fetches(self):
        bad = [dict(self.ev, public=False),
               dict(self.ev, actor={"login": "test[bot]"}),
               dict(self.ev, created_at="2022-11-30T12:00:00Z"),
               dict(self.ev, repo={"name": "example/../../other"}),
               dict(self.ev, repo={"name": "example/repo?path"}),
               dict(self.ev, payload=dict(self.ev["payload"], head="HEAD")),
               dict(self.ev, payload=dict(self.ev["payload"], ref="refs/tags/v1")),
               dict(self.ev, payload=dict(self.ev["payload"], distinct_size=0))]
        self.write(bad)
        calls = []
        self.assertEqual(list(events.records(
            self.source, lambda item: calls.append(item) or self.data, self.fail)), [])
        self.assertEqual(calls, [self.source])

    def test_discovery_budget_replay_and_duplicate(self):
        rows = []
        for n in range(events._LIMIT + 7):
            row = copy.deepcopy(self.ev)
            row["repo"]["name"] = f"example/repo-{n}"
            row["id"] = str(n)
            rows.append(row)
        self.write(rows + [rows[0]])
        rejects = []
        first = events._discovery(self.data, self.source, lambda *r: rejects.append(r))
        self.assertEqual(len(first), events._LIMIT)
        self.assertEqual(len(rejects), 8)
        self.write(list(reversed(rows)))
        self.assertEqual(events._discovery(self.data, self.source, lambda *r: None), first)

    def test_full_legal_grant_required(self):
        self.assertEqual(events._license(MIT), "MIT")
        self.assertIsNone(events._license(b"Research use only\n"+MIT))
        self.assertIsNone(events._license(MIT+b"DO NOT REDISTRIBUTE"))
        self.assertIsNone(events._license(MIT[:500]))
        self.write([self.ev])

        def missing(item):
            if item == self.source:
                return self.data
            raise HTTPError(item["url"], 404, "", None, None)
        drops = []
        self.assertEqual(list(events.records(self.source, missing, drops.append)), [])
        self.assertIn("404", drops[0]["reason"])
        replay = []
        only_parent = lambda item: self.data if item == self.source else self.fail("re-fetched 404")
        self.assertEqual(list(events.records(self.source, only_parent, replay.append)), [])
        self.assertEqual(replay, drops)

    def test_pinned_push_roundtrip(self):
        # The only mocked operation is the Git server transport. No network,
        # credentials, repository checkout or notebook execution are needed.
        repo = self.root / "test-repository"
        env = {**os.environ, "GIT_AUTHOR_DATE": "2019-10-17T12:38:00Z",
               "GIT_COMMITTER_DATE": "2019-10-17T12:38:00Z"}
        run = subprocess.check_output
        run(["git", "init", "-q", "--object-format=sha1", str(repo)])
        script = {
            "cells": [{"cell_type": "markdown", "source": "Use the output of this function to find the error."},
                      {"cell_type": "code", "execution_count": 1, "source": "print(1/0)",
                       "outputs": [{"output_type": "error", "ename": "ZeroDivisionError", "evalue": "/0"}]},
                      {"cell_type": "code", "execution_count": 2, "source": "print(1/2)",
                       "outputs": [{"output_type": "stream", "text": "0.5"}]}],
        }
        notebook = json.dumps(script).encode()

        def local_commit(name, raw):
            (repo / name).write_bytes(raw)
            run(["git", "-C", str(repo), "add", name])
            run(["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                 "-c", "commit.gpgsign=false", "commit", "-q", "-m", "test"], env=env)
            return run(["git", "-C", str(repo), "rev-parse", "HEAD"]).decode().strip()

        self.ev["payload"]["before"] = local_commit("LICENSE", MIT)
        sha = local_commit("n.ipynb", notebook)
        self.ev["payload"]["head"] = self.ev["payload"]["commits"][0]["sha"] = sha
        self.write([self.ev])
        with tarfile.open(self.archive, "w:gz", pax_headers={"comment": sha}) as t:
            entry = tarfile.TarInfo("root/n.ipynb")
            entry.size = len(notebook)
            t.addfile(entry, io.BytesIO(notebook))

        def local_git(args, **kwargs):
            if args[0] == "git" and "fetch" in args:
                self.assertIn(sha + ":refs/heads/pinned", args)
                self.assertIn("https://github.com/test-owner/test-notebook.git", args)
                args = [repo.as_uri() if str(x).startswith("https://") else x for x in args]
                kwargs["env"]["GIT_ALLOW_PROTOCOL"] = "file"
            return run(args, **kwargs)

        def local_fetch(item):
            check_source(item)
            if item == self.source:
                return self.data
            self.assertIn(sha, item["url"])
            if item["url"].endswith("/LICENSE"):
                return self.grant
            self.assertEqual(item["license"], "MIT")
            return self.archive

        with patch.object(subprocess, "check_output", local_git):
            docs = list(events.records(self.source, local_fetch, self.fail))
        self.assertEqual(len(docs), 1)
        doc = docs[0]
        self.assertEqual(doc["first_pub_date"], self.ev["created_at"])
        self.assertEqual(doc["evidence"]["git_commit"], sha)
        self.assertEqual(doc["evidence"]["git_blob"], events._blob(notebook))
        self.assertIn("github:test-owner", doc["family_keys"])
        self.assertIn(b"print(1/2)0.5", doc["raw"])
        self.assertNotIn(b"Fix notebook", doc["raw"])
        self.assertEqual(doc["evidence"]["parent_id"], self.source["id"])
        self.assertIn(doc["collection_key"], doc["family_keys"])

        local_fetch.offline = True
        with patch.object(subprocess, "check_output", side_effect=AssertionError("offline git")):
            self.assertEqual(docs, list(events.records(self.source, local_fetch, self.fail)))
            cached = self.root / ("history-" + sha)
            (cached / "projection.json").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "history cache mismatch"):
                list(events.records(self.source, local_fetch, self.fail))
