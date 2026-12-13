"""Supplemental, bounded discovery of human workflows in historical public pushes.

Only explicit public pushes to existing branches are eligible. The hourly event
files are metadata, never training text. Each selected commit is dereferenced
by full SHA only. License and notebook bytes must match the Git tree, and the
exact notebook blob must first occur at the commit in that push. Dates describe
the public Git version. They do not date an author's private work.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import subprocess
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError

from . import workflows
from .common import file_hash, now, read, require, save, stamp

_HOURS = ("2019-10-17-12", "2020-04-22-20", "2020-10-26-13",
          "2021-05-13-21", "2021-12-03-12", "2022-09-22-19")
_METADATA = "GitHub public event metadata only (https://docs.github.com/en/site-policy/github-terms/github-terms-of-service). No event text licensed for inclusion."
_ALLOWED = {
    # Exact whitespace/case-folded bodies. MIT excludes the variable copyright.
    "56959050891f7b737ac4e803051170c7197f02df73d80bd9a78d968e305bf558": "MIT",
    "948703bcf1cb4a2dafd21676dd01e40a58fe21bd9b425c000b9070eccb441092": "Apache-2.0",
    "3de3b5118df8d74984d5d56a03ca27484aae85fac8339e6c9faa8b5c4e69460c": "CC0-1.0",
}
_LIMIT = 40
_MAX_ARCHIVE = 48 * 1024**2
_MAX_BLOB = 12 * 1024**2


def _entry(hour):
    instant = datetime.strptime(hour, "%Y-%m-%d-%H")
    hour = f"{instant:%Y-%m-%d}-{instant.hour}"
    return {
        "id": f"gh-{hour}", "revision": hour,
        "url": f"https://data.gharchive.org/{hour}.json.gz",
        "published_before": f"{instant:%Y-%m-%dT%H}:59:59Z",
        "license": _METADATA, "lang": "multi", "shares": ["workflows"],
        "eligible_licenses": sorted(_ALLOWED.values()),
        "max_bytes": 512 * 1024**2, "max_repositories": _LIMIT,
    }


def validate(source):
    hour = source.get("revision")
    if hour not in _HOURS or source != _entry(hour):
        raise ValueError("expected pinned GH Archive metadata hour")


def _license(blob):
    text = " ".join(blob.decode("utf-8-sig", errors="replace").lower().split())
    index = text.find("permission is hereby granted, free of charge")
    if index != -1:
        # Accept only canonical MIT headers. Do not discard restatements or
        # supplemental clauses ahead of the grant.
        header = blob.decode("utf-8-sig", errors="replace").lower().split(
            "permission is hereby granted, free of charge", 1)[0]
        lines = [s.strip() for s in header.splitlines() if s.strip()]
        if any(not re.fullmatch(r"(?:the )?mit license(?: \(mit\))?|copyright (?:\(c\) |© )?\d{4}.{0,160}", s)
               for s in lines):
            return None
        text = text[index:]
    return _ALLOWED.get(hashlib.sha256(text.encode()).hexdigest())


def _candidate(ev, hour):
    if ev.get("type") != "PushEvent" or ev.get("public") is not True:
        return None
    p = ev.get("payload") or {}
    commits = p.get("commits") or []
    if not (p.get("size") == p.get("distinct_size") == len(commits) == 1
            and p.get("ref", "").startswith("refs/heads/")
            and re.fullmatch(r"[0-9a-f]{40}", p.get("before", "")) and p["before"] != "0"*40):
        return None
    commit = commits[0]
    msg = commit.get("message", "")
    if not re.search(r"\.ipynb\b|jupyter|notebooks?|colab|cuaderno|笔记本", msg, re.I):
        return None
    repo = ev["repo"]["name"]
    sha = p["head"]
    event_id = str(ev["id"])
    date = ev["created_at"]
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_][\w.-]{0,99}", repo, re.ASCII)
            or not re.fullmatch("[0-9a-f]{40}", sha) or sha != commit["sha"]
            or commit.get("distinct") is not True or not re.fullmatch("[0-9]{1,24}", event_id)
            or set(re.split(r"[/.:]", repo.lower())) & {"main", "master", "latest", "head", "current", "trunk"}
            or ev.get("actor", {}).get("login", "").endswith("[bot]")
            or re.search(r"(?i)\b(?:delete|rename|bot|generated|autoupdate|synthetic)\b", msg)):
        return None
    dt = datetime.strptime(date, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    if dt.strftime("%Y-%m-%d-%H") != hour:
        return None
    hint = (msg + " " + repo).lower()
    # Prioritise non-English candidates within the budget. The notebook
    # classifier, never a commit message, determines the document language.
    priority = 0 if re.search(r"[\u4e00-\u9fffáéíóúñ¿]|tarea|curso|analis|ejercicio|datos|practica", hint) else 1
    return {"repo": repo, "sha": sha, "event": event_id, "date": date,
            "before": p["before"], "priority": priority}


def _discovery(path, source, reject):
    by_repo = {}
    with gzip.open(path, "rb") as stream:
        for raw in stream:
            if b"PushEvent" not in raw:
                continue
            event = json.loads(raw)
            candidate = _candidate(event, source["revision"])
            if not candidate:
                continue
            name = candidate["repo"].casefold()
            if name in by_repo:
                reject(candidate["event"], "additional push for same repository")
                continue
            candidate["line_sha256"] = hashlib.sha256(raw).hexdigest()
            by_repo[name] = candidate
    ranked = sorted(by_repo.values(), key=lambda c: (c["priority"], c["line_sha256"]))
    for c in ranked[_LIMIT:]:
        reject(c["event"], "outside fixed discovery budget")
    return ranked[:_LIMIT]


def _child(source, candidate, kind, license_name):
    repo, sha = candidate["repo"], candidate["sha"]
    is_tar = kind == "tar"
    return {
        **{k: source[k] for k in ("shares", "lang")},
        "id": f"{source['id']}-{candidate['event']}-{kind}",
        "url": (f"https://codeload.github.com/{repo}/tar.gz/{sha}" if is_tar else
                f"https://raw.githubusercontent.com/{repo}/{sha}/LICENSE"),
        "revision": sha, "published_before": candidate["date"],
        "license": license_name, "max_bytes": _MAX_ARCHIVE if is_tar else 65536,
    }


def _history(candidate, folder):
    sha, repo = candidate["sha"], candidate["repo"]

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(folder), *args], stderr=subprocess.PIPE, timeout=150,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ALLOW_PROTOCOL": "https"})

    git("init", "-q", "--bare", "--object-format=sha1")
    git("-c", "fetch.unpackLimit=1", "-c", "gc.auto=0", "fetch", "-q", "--no-tags",
        "--filter=blob:none", "--no-write-fetch-head",
        f"https://github.com/{repo}.git", sha + ":refs/heads/pinned")
    if git("show", "-s", "--format=%P", sha).decode().strip() != candidate["before"]:
        return {}, {}
    if int(git("rev-list", "--count", sha)) > 5000:
        return {}, {}
    tree = {}
    for entry in git("ls-tree", "-r", "-z", sha).split(b"\0"):
        if not entry:
            continue
        meta, path = entry.split(b"\t", 1)
        mode, _, blob = meta.split()
        if mode in (b"100644", b"100755") and (path.endswith(b".ipynb") or re.fullmatch(
                rb"(?:license|copying)(?:[._-].*)?", path.rsplit(b"/", 1)[-1], re.I)):
            tree[path.decode("utf-8")] = blob.decode("ascii")
    hist = workflows.history(folder, sha)
    return tree, {key: hist[key] for key in sorted(set(tree.values())) if key in hist}


def _lineage(candidate, archive, source, offline):
    """Cache the raw partial Git pack and a checked, narrow lineage projection.

    Never consult a remote on replay. The authority is the full public push
    SHA. Git's transfer packing and the fetch instant can vary across hosts.
    """
    sha, repo = candidate["sha"], candidate["repo"]
    cache = archive.parent / ("history-" + sha)
    fields = dict(url=f"https://github.com/{repo}.git", revision=sha,
                  license=source["license"], source_id=source["id"])
    if not cache.is_dir():
        require(not offline, "missing cached commit history")
        with tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
            folder = Path(tmp) / "git"
            folder.mkdir()
            tree, history = _history(candidate, folder)
            stage = Path(tmp) / "stage"
            stage.mkdir()
            packs = sorted((folder / "objects" / "pack").glob("*.pack"))
            require(len(packs) == 1, "expected one filtered Git history pack")
            pack = stage / "history.pack"
            packs[0].rename(pack)
            save(stage / "projection.json", [tree, history])
            save(stage / "receipt.json", {
                **fields, "fetched_utc": now(), "raw_sha256": file_hash(pack),
                "bytes": pack.stat().st_size, "projection_sha256": file_hash(stage / "projection.json")})
            stage.rename(cache)
    receipt = read(cache / "receipt.json")
    stamp(receipt["fetched_utc"])
    require(all(receipt.get(k) == v for k, v in fields.items()) and
            receipt["raw_sha256"] == file_hash(cache / "history.pack") and
            receipt["projection_sha256"] == file_hash(cache / "projection.json"),
            "commit history cache mismatch")
    tree, history = read(cache / "projection.json")
    return tree, history, receipt


def _blob(data):
    return workflows.blob_id(data)


def _extract(candidate, archive, grant, source, exclude, offline):
    tree, history, receipt = _lineage(candidate, archive, source, offline)

    def reject(native_id, reason):
        exclude({"source_id": source["id"], "native_id": native_id, "reason": reason,
                 "history": receipt})
    eid, repo, sha = candidate["event"], candidate["repo"], candidate["sha"]
    if not tree:
        reject(eid, "nonlinear push, no eligible tree or history above 5,000 commits")
        return
    if tree.get("LICENSE") != _blob(grant):
        raise ValueError("LICENSE does not match pinned tree")
    if any(re.fullmatch(r"(?:license|copying)(?:[._-].*)?", p.split("/")[-1], re.I)
           for p in tree if p != "LICENSE"):
        reject(eid, "supplementary licenses require review")
        return
    with tarfile.open(archive, "r:gz") as t:
        if t.pax_headers.get("comment") != sha:
            raise ValueError("archive revision mismatch")
        found = False
        seen = set()
        for entry in t:
            if not entry.isfile() or not entry.name.endswith(".ipynb"):
                continue
            found = True
            name = entry.name.partition("/")[2]
            key = f"{eid}/{name}"
            if entry.size > _MAX_BLOB or ".ipynb_checkpoints" in name:
                reject(key, "oversize notebook or checkpoint")
                continue
            data = t.extractfile(entry).read()
            blob = _blob(data)
            if tree.get(name) != blob:
                raise ValueError("notebook bytes differ from pinned tree")
            if blob in seen:
                reject(key, "duplicate blob")
                continue
            seen.add(blob)
            hist = history.get(blob)
            if (not hist or hist["commit"] != sha or not hist["authors"]
                    or hist["first_pub_date"] > candidate["date"]):
                reject(key, "not first public commit of this notebook blob")
                continue
            accepted = [(lang, result) for lang in ("en", "es", "zh")
                        if (result := workflows.notebook(data, lang))]
            if len(accepted) != 1:
                reject(key, "ambiguous language or incomplete executed workflow")
                continue
            lang, (raw, evidence) = accepted[0]
            owner = "github:" + repo.split("/")[0].casefold()
            yield {
                "source_id": source["id"], "native_id": f"{repo}@{sha}/{name}",
                "share": "workflows", "lang": lang, "raw": raw,
                "first_pub_date": candidate["date"],
                "family_keys": sorted(set(hist["authors"]) |
                                      {owner, "template:" + evidence["template"], "blob:" + blob}),
                "collection_key": owner,
                "evidence": {**evidence, "history": receipt, "parent_id": candidate["parent_id"],
                             "event_id": eid, "event_line_sha256": candidate["line_sha256"],
                             "event_time": candidate["date"], "previous_commit": candidate["before"],
                             "git_time": hist["first_pub_date"], "git_commit": sha, "git_blob": blob,
                             "license": source["license"], "license_blob": tree["LICENSE"],
                             "url": source["url"], "publication_basis": "public single-commit push of new blob"},
            }
        if not found:
            reject(eid, "archive has no notebooks")


def _fetch(item, fetch, directory):
    # Preserve terminal candidate exclusions for deterministic cache-only replay.
    marker = directory / (item["id"] + ".rejected.json")
    if marker.exists():
        reason = read(marker)
        require(reason["url"] == item["url"], "incorrect exclusion cache")
        if reason["status"] == "size":
            raise OverflowError
        require(reason["status"] in (404, 410), "invalid rejection status")
        raise HTTPError(item["url"], reason["status"], "", None, None)
    try:
        return fetch(item)
    except (OverflowError, HTTPError) as error:
        if isinstance(error, HTTPError) and error.code not in (404, 410):
            raise
        save(marker, {"url": item["url"], "status": getattr(error, "code", "size")})
        raise


def records(source, fetch, exclude):
    validate(source)

    def reject(native_id, reason):
        exclude({"source_id": source["id"], "native_id": native_id, "reason": reason})

    dump = fetch(source)
    for candidate in _discovery(dump, source, reject):
        candidate["parent_id"] = source["id"]
        event = candidate["event"]
        try:
            license_source = _child(source, candidate, "grant", "License notice only. Verify before use.")
            grant = _fetch(license_source, fetch, dump.parent).read_bytes()
            license_name = _license(grant)
            if not license_name:
                reject(event, "unrecognised or restricted license")
                continue
            item = _child(source, candidate, "tar", license_name)
            archive = _fetch(item, fetch, dump.parent)
        except HTTPError as err:
            if err.code not in (404, 410):
                raise
            reject(event, f"public grant or snapshot unavailable (HTTP {err.code})")
            continue
        except OverflowError:
            reject(event, "resource exceeds fixed size cap")
            continue
        yield from _extract(candidate, archive, grant, item, exclude, getattr(fetch, "offline", False))
