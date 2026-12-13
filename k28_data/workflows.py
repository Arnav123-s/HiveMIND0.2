"""Executed notebook evidence from SHA-pinned, MIT-licensed GitHub archives.

Only the original UTF-8 field values enter the stream. Cell boundaries, execution
counters, status, outputs and attribution are side information. Never evaluate
source, display HTML, deserialize pickled data or extract paths from the tar.

A changed same-object call with changed output is a revision candidate. The
review_required flag distinguishes it from a recorded error and retry. Neither
a successful program outcome nor intent to correct an error can be inferred
from an execution counter alone. Keep candidates out of positive replay until
verified. Publication requires the independent public-event join.

"""
import datetime as dt
import hashlib
import json
import re
import subprocess
import tarfile
from collections import defaultdict


def digest(data):
    return hashlib.sha256(data).hexdigest()


def blob_id(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def history(repo_path, rev):
    """Map each git blob to earliest introducing commit across reachable history.

    Used to create the static pins. The complete (non-shallow) commit/tree history
    is sufficient, blobs themselves are unnecessary. Combine authors across every
    revision of a given path and every path of a given blob.
    """
    if not re.fullmatch("[0-9a-f]{40}", rev):
        raise ValueError("non-immutable history")
    cmd = ["git", "-C", str(repo_path)]
    if subprocess.check_output(cmd + ["rev-parse", "--is-shallow-repository"]).strip() != b"false":
        raise ValueError("shallow history")
    log = subprocess.check_output(cmd + [
        "log", "--format=!%H %ct %ae", "--full-history", "--no-abbrev",
        "--no-renames", "--raw", "--no-ext-diff", "-m", rev])
    paths = defaultdict(set)
    authors = defaultdict(set)
    first = {}
    for line in log.splitlines():
        if line.startswith(b"!"):
            commit, stamp, address = line[1:].split(b" ", 2)
            instant = dt.datetime.fromtimestamp(int(stamp), dt.timezone.utc)
            date = instant.strftime("%Y-%m-%dT%H:%M:%SZ")
            keys = set()
            if address:
                keys.add("git-author:" + digest(address.lower()))
                user = re.fullmatch(rb"(?:\d+\+)?([a-z0-9-]+)@users\.noreply\.github\.com", address.lower())
                if user:
                    keys.add("github:" + user.group(1).decode("ascii"))
        elif line.startswith(b":"):
            meta, path = line.split(b"\t", 1)
            blob = meta.split()[3].decode("ascii")
            if blob == "0" * 40:
                continue
            first[blob] = min(first.get(blob, (date, commit)), (date, commit))
            paths[blob].add(path)
            authors[path].update(keys)
    return {key: {"first_pub_date": date, "commit": commit.decode("ascii"),
                  "authors": sorted(set().union(*(authors[p] for p in paths[key])))}
            for key, (date, commit) in first.items()}


def _text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(s, str) for s in value):
        return "".join(value)
    raise ValueError("not a notebook text field")


def _language(prose):
    if len(re.findall(r"[\u3400-\u9fff]", prose)) >= max(12, len(prose) / 15):
        if len(re.findall(r"[\u3040-\u30ff\uac00-\ud7af]", prose)) >= 3:
            return None
        return "zh"
    words = re.findall(r"\w+", prose.casefold())

    def count(terms):
        vocab = set(terms.split())
        return sum(w in vocab for w in words)

    en = count("the we an and this are from is for if how you that with of these into which our to")
    es = count("el los las esto una un en por que es esta para realizar se con del hacer donde nuestro datos")
    pt = count("os uma um em para que este não uma com pode por dados pelo dos na das")
    if en >= 5 and en > max(es, pt):
        return "en"
    if es >= 5 and es > max(en, pt):
        return "es"
    return None


def _calls(source):
    # The complete cell is retained. Call names are only used for matching.
    return re.findall(r"(?<![.\w])([a-zA-Z_]\w*(?:\.\w+)*)\s*\(", source)


def _operand(call, source):
    match = re.search(re.escape(call) + r"\s*\(\s*([\w.]+)", source)
    return match.group(1) if match else None


def _parse(cells, lang):
    chunks, spans, attempts, instructions = [], [], [], []
    offset = 0
    for i, cell in enumerate(cells):
        code = _text(cell["source"])
        if not code.strip():
            continue
        if cell["cell_type"] == "markdown":
            instructions.append(code)
            chunks.append(code)
            offset += len(code.encode())
            continue
        counter = cell.get("execution_count")
        if cell["cell_type"] != "code" or type(counter) is not int or counter <= 0:
            continue
        out = []
        error = False
        for item in cell["outputs"]:
            typ = item["output_type"]
            if typ == "error":
                error = True
                out.extend((_text(item["ename"]), _text(item["evalue"])))
            elif typ == "stream":
                out.append(_text(item["text"]))
            elif typ in ("display_data", "execute_result"):
                out.append(_text(item["data"].get("text/plain", "")))
        result = "".join(out)
        end = offset + len(code.encode())
        chunks.extend((code, result))
        status = "error" if error else "observed" if result.strip() else "no-text-result"
        spans.append([i, counter, offset, end, end + len(result.encode()), status])
        offset = spans[-1][4]
        if result.strip() and instructions:
            attempts.append((i, counter, code, _calls(code), result, error))

    prose = " ".join(instructions)
    if len(attempts) < 2 or _language(prose) != lang:
        return None
    raw = "".join(chunks).encode()
    if re.search(rb"(?i)chatgpt|openai\.|text[-_]generation|gpt[-_]?[23]|copilot|\.generate\s*\(", raw):
        return None
    retries = []
    for pos, (i, count, code, calls, result, failed) in enumerate(attempts):
        for j, count2, code2, calls2, result2, failed2 in attempts[pos+1:pos+6]:
            common = sorted(set(calls).intersection(calls2))
            if (not common or count2 <= count or failed2 or code.strip() == code2.strip()
                    or result.strip() == result2.strip()):
                continue
            # Require an observed recovery or an actual revision of the call
            # on the same object. An arbitrary unrelated next cell is not a retry.
            if not failed and not any(
                    (arg := _operand(c, code)) and arg == _operand(c, code2)
                    for c in common):
                continue
            retries.append([i, j, common, "error-recovery" if failed else "revised-call"])
            break
    if not retries:
        return None
    # Group normalized programs across languages without comments/literals.
    program = "\n".join(a[2] for a in attempts)
    skeleton = re.sub(r"(?m)#.*$|\s+|\d+|'[^'\n]*'|\"[^\"\n]*\"", "", program)
    return raw, {"cells": spans, "corrections": retries, "template": digest(skeleton.encode()),
                 "review_required": not any(r[-1] == "error-recovery" for r in retries)}


def notebook(blob, lang):
    """Return original bytes and side information, or None for ineligible input."""
    try:
        return _parse(json.loads(blob)["cells"], lang)
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError):
        return None


MIT_TEXT_SHA256 = "56959050891f7b737ac4e803051170c7197f02df73d80bd9a78d968e305bf558"


def canonical_mit(data):
    text = " ".join(data.decode("utf8", errors="replace").lower().split())
    start = text.find("permission is hereby granted, free of charge")
    return start >= 0 and digest(text[start:].encode()) == MIT_TEXT_SHA256


def validate(source):
    from .common import check_source, require, stamp
    check_source(source)
    rev = source["revision"]
    repo = source["repo"]
    require(re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo)
            and all(x not in (".", "..") for x in repo.split("/"))
            and re.fullmatch("[a-f0-9]{40}", rev)
            and source["id"] == "nb-" + rev
            and source["url"] == f"https://codeload.github.com/{repo}/tar.gz/{rev}"
            and source["license"] == "MIT"
            and source["lang"] in ("en", "es", "zh")
            and source["shares"] == ["workflows"]
            and stamp(source["tip_commit_date"]) <= stamp(source["published_before"])
            and source.get("sha256") and source["blobs"], "bad notebook pin")
    require(stamp(source["fetched_utc"]) >= stamp(source["published_before"]), "bad fetch time")
    for oid, row in source["blobs"].items():
        require(re.fullmatch("[a-f0-9]{40}", oid)
                and re.fullmatch("[a-f0-9]{40}", row["commit"])
                and row["authors"] and all(re.fullmatch(
                    r"(?:git-author:[0-9a-f]{64}|github:[a-z0-9-]+)", x)
                    for x in row["authors"])
                and stamp(row["first_pub_date"]) <= stamp(source["tip_commit_date"]),
                "bad notebook origin")


def records(source, fetch, exclude):
    """Verify each archive again, then bind raw field values to precise git blobs."""
    validate(source)
    archive = fetch(source)
    seen = set()
    repo = source["repo"]
    owner = "github:" + repo.split("/")[0].casefold()
    with tarfile.open(archive, "r:gz") as t:
        if t.pax_headers.get("comment") != source["revision"]:
            raise ValueError("archive commit mismatch")
        license_file, rows = None, []
        for member in t:
            if not member.isfile():
                continue
            if (member.size < 100000 and
                    re.fullmatch(r"[^/]+/license[^/]*", member.name.casefold()) and
                    canonical_mit(t.extractfile(member).read())):
                license_file = member.name
            if not member.name.endswith(".ipynb"):
                continue
            name = member.name.split("/", 1)[-1]
            ref = {"source_id": source["id"], "native_id": name}
            if ".ipynb_checkpoints/" in name or not 1000 <= member.size <= 12 * 1024**2:
                exclude(dict(ref, reason="checkpoint or outside notebook size bounds"))
                continue
            data = t.extractfile(member).read()
            key = blob_id(data)
            pin = source["blobs"].get(key)
            if not pin or key in seen:
                exclude(dict(ref, reason="duplicate blob" if pin else
                             "outside frozen language/execution/history eligibility set"))
                continue
            result = notebook(data, source["lang"])
            if result is None:
                raise ValueError("pinned execution evidence no longer reproducible")
            raw, ev = result
            seen.add(key)
            ev.update(repo=repo, git_blob=key, commit=pin["commit"],
                      clock="first commit introducing this exact blob in pinned git ancestry",
                      source_sha256=digest(data))
            rows.append(dict(
                ref, lang=source["lang"], share="workflows", raw=raw,
                family_keys=sorted({owner, "blob:" + key, "template:" + ev["template"],
                                    *pin["authors"]}),
                collection_key=owner, first_pub_date=pin["first_pub_date"], evidence=ev))
    if not license_file:
        raise ValueError("no canonical MIT license")
    if seen != set(source["blobs"]):
        raise ValueError("notebook pins missing from archive")
    for row in rows:
        row["evidence"]["license_file"] = license_file
        yield row
