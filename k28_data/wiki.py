"""Pre-ChatGPT Wikimedia editions. Consume only dated database dump members.

IA's item file list transports shard names and checksums. It is never a
database of documents or evidence of publication. Each selected edition is
reconstructed from MediaWiki's original, byte-counted <text> value. Its
publication clock is the first *public revision with that content* in the
page history, not a crawl, upload or file mtime. Historical works may be
older than this digital edition. Retain the locator, edition hash, creator,
source text byte interval and page creation date for independent review.

This is a conservative candidate extractor. Language, authorship, original
work rights and equivalence links still require review before a Watch seal.
Never execute, render, resolve templates or follow links in dump content.
"""
from __future__ import annotations

import bz2
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from hashlib import sha1, sha256
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata
from xml.etree import ElementTree as ET

DUMP = "20220501"
LATEST = "2022-04-30T23:59:59Z"  # omit any edits while the dump ran
CC = "CC-BY-SA-3.0"
WMF = "https://github.com/wikimedia/operations-mediawiki-config/blob/9805e61f7006edf45199a3e22494945bffaaeb4d"
LICENSES = {
    "wikinews": "CC-BY-2.5 (post-2005-09-25 original contributions)",
    "wikisource": "Public domain (explicit work declaration required); editorial contributions CC-BY-SA-3.0",
    "wikibooks": CC,
    "wikiversity": CC,
    "wikivoyage": CC,
}
KINDS = {
    "wikinews": ["reporting"],
    "wikisource": ["fiction", "essays"],
    "wikibooks": ["technical"],
    "wikiversity": ["technical"],
    "wikivoyage": ["reference"],
}


def _pin(lang, project):
    item = f"{lang}{project}-{DUMP}"
    return dict(id=item, revision=item, lang=lang, project=project,
                url=f"https://archive.org/download/{item}/{item}_files.xml",
                published_before=LATEST, license=LICENSES[project],
                project_registry=WMF + "/dblists/all.dblist",
                license_basis=WMF + "/wmf-config/InitialiseSettings.php#L26096-L26104",
                discussion_license=LICENSES[project] if project == 'wikinews' else CC,
                shares=KINDS[project] + ["forums", "dialogues"],
                publication_evidence="MediaWiki revision UTC timestamp, page creation and matching text SHA1",
                single_history_url=f"https://archive.org/download/{item}/{item}-pages-meta-history.xml.bz2",
                single_history_7z_url=f"https://archive.org/download/{item}/{item}-pages-meta-history.xml.7z",
                shard_policy="Use original full history bz2, or 7z if bz2 absent. If split, take every numbered history shard in order, verifying SHA1.")


def validate(source):
    lang, project = source.get("lang"), source.get("project")
    if lang not in ("en", "es", "zh") or project not in KINDS or source != _pin(lang, project):
        raise ValueError("unapproved Wikimedia dump pin or licensing metadata")


def _shards(source, index):
    """Reject arbitrary index URLs, missing sequence numbers, bad hashes or mixed dumps."""
    item = source["id"]
    listing = ET.parse(index).findall("file")
    stem = re.escape(item) + r"-pages-meta-history(\d*)\.xml(?:-p(\d+)p(\d+))?\."
    pattern = re.compile(stem + "bz2")
    if not any(m.get("source") == "original" and pattern.fullmatch(m.get("name", "")) for m in listing):
        pattern = re.compile(stem + "7z")
    members = {}
    for member in listing:
        name = member.get("name", "")
        match = pattern.fullmatch(name)
        if not match or member.get("source") != "original":
            continue
        sha = member.findtext("sha1", "").strip().lower()
        if not re.fullmatch("[a-f0-9]{40}", sha):
            raise ValueError(f"no archive checksum for {name}")
        number, lo, hi = (int(p or 0) for p in match.groups())
        key = number, lo
        if key in members or lo > hi:
            raise ValueError(f"ambiguous history shard {name}")
        members[key] = dict(source, id=f"{item}-history-{number}-{lo}",
                            url=f"https://archive.org/download/{item}/{name}", sha1=sha)
    if not members:
        raise ValueError(f"{item}: no dated full history bz2 or 7z archive")
    if (0, 0) in members:
        return [members[0, 0]]
    numbers = sorted({n for n, _ in members})
    if numbers[0] not in (0, 1) or any(b != a+1 for a, b in zip(numbers, numbers[1:])):
        raise ValueError(f"{item}: missing history shards")
    return [members[key] for key in sorted(members)]


@contextmanager
def _stream(archive, shard):
    """Stream a single approved history file to the XML parser, never to disk.

    WMF writes 7z from stdin (-si), yielding the archive name minus .7z.
    Reject extra members, unexpected names, directories and encrypted files.
    Do not run any command derived from the listing or the source XML.
    """
    if shard["url"].endswith(".bz2"):
        with bz2.open(archive, "rb") as stream:
            yield stream
        return
    program = shutil.which("7zz") or shutil.which("7z")
    if not program:
        raise RuntimeError("this history requires 7zz or 7z (Debian package 7zip)")
    expected = Path(shard["url"]).stem
    path = str(archive.resolve())
    listing = subprocess.run([program, "l", "-ba", "-slt", "-t7z", "--", path],
                             stdin=subprocess.DEVNULL, capture_output=True, check=True,
                             text=True, timeout=120).stdout
    if (re.findall(r"(?m)^Path = (.*)$", listing) != [expected]
            or "Encrypted = -" not in listing
            or re.search(r"(?m)^(?:Folder = \+|Attributes = D|Symbolic Link = |Hard Link = )", listing)):
        raise ValueError("unexpected 7z history member")
    with subprocess.Popen([program, "x", "-so", "-t7z", "-spd", "--", path, expected],
                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE) as child:
        try:
            yield child.stdout
            if child.wait(timeout=120):
                raise ValueError("7z history extraction or CRC failed")
        finally:
            if child.poll() is None:
                child.kill()


def _time(value):
    if not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", value):
        raise ValueError("missing UTC revision time")
    datetime.fromisoformat(value)
    return value


def _identity(value):
    return " ".join(unicodedata.normalize("NFKC", value.replace("_", " ")).casefold().split())


def _author(user):
    return "wikimedia-editor:" + sha256(_identity(user).encode()).hexdigest()


def _key(title):
    name = _identity(title)
    return "work:" + (name.split("/", 1)[0].split(" (", 1)[0].strip() or name)


# Reject bot edits and declared generated prose even before the public release
# of general-purpose chat services. No public-corpus heuristic proves origin.
MACHINE = re.compile(
    r"(?:\bbot\b|bot\d*$|機器人|机器人|automated edit|machine[- ]translated|"
    r"machine[- ]generated|generated by|traducido automáticamente|机器翻译|機器翻譯)", re.I)
REDIRECT = re.compile(r"^\s*#(?:redirect|redirecci[oó]n|重定向|重新導向)", re.I)
PD = re.compile(r"\{\{\s*(?:pd(?:[ -][^|}\n]+)?|dominio p[úu]blico|公有領域|公有领域)\s*[|}]", re.I)
FICTION = re.compile(r"(?:\b(?:novels?|fiction|short stories|novelas?|cuentos?|ficción|relatos?)\b|小說|小说|志怪|章回)", re.I)
ESSAY = re.compile(r"(?:\b(?:essays?|ensayos?|dissertations?|disertaciones?)\b|散文|隨筆|随笔|雜文|杂文|論說|论说)", re.I)
TECHNICAL = re.compile(
    r"programming|programaci[oó]n|algorithm|algoritm|science|ciencia|computer|computaci[oó]n|"
    r"matem[áa]tica|mathematic|ingenier[ií]a|engineering|physics|f[ií]sica|python|linux|"
    r"化學|化学|物理|数學|数学|數學|電腦|电脑|程式|編程|编程|计算机|計算機|工程|算法", re.I)
INSTRUCTION = re.compile(
    r"\b(?:please|could you|would you|can you|remember to|make sure|you should|"
    r"por favor|puedes|podrías|debes|necesitas|asegúrate|tienes que)\b|"
    r"請|请|麻煩|麻烦|能否|可否|能不能|應該|应该|務必|务必", re.I)
SPEAKER = re.compile(
    r"\[\[\s*(?:user|usuario|usuaria|用戶|用户|使用者)\s*:\s*([^\]|/#\n]+)(?:\|[^\]\n]*)?\]\]"
    r"[^\n]{0,350}?\d\d?:\d\d[^\n]{0,80}?\(UTC\)", re.I)
SECTION = re.compile(r"(?m)^==(?!=).*?(?<![=])==[ \t]*$")
AUTHOR = re.compile(r"\|\s*(?:author|autor|autora|作者|translator|traductor|譯者|译者)\s*=\s*([^|}\n]{1,200})", re.I)
LANG_LINK = re.compile(r"\[\[:?(?:en|es|zh|fr|de|it|pt|ru|ja):([^\]|#\n]+)", re.I)
EXTERNAL = re.compile(r"https?://(?:www\.)?([^/\s\]}|]+/[^?\s\]}|#<>]{6,})", re.I)
METADATA = re.compile(r"(?im)^[ \t]*(?:\[\[(?:category|categoría|分類|分类|en|es|zh):|"
                      r"==+\s*(?:references|sources|fuentes|referencias|參考|参考|來源|来源)\s*==+|"
                      r"\{\{(?:reflist|sources|referencias|pd[-|}]))")
INTRO = re.compile(r"\s*(?:\{\{(?:[^{}]|\{\{[^{}]*\}\})*\}\}|\[\[(?:File|Image|Archivo|檔案|文件):[^\n]+\]\]|<!--.*?-->)", re.I | re.S)


def _prose(text):
    """Trim contiguous front/back matter only. Keep middle markup and whitespace."""
    a = 0
    while match := INTRO.match(text, a):
        a = match.end()
    match = METADATA.search(text, a)
    return a, match.start() if match else len(text)


def _main(source, title, text):
    project = source["project"]
    # Classify by publication setting and explicit subject/genre metadata.
    if project == "wikisource":
        marker = PD.search(text)
        if not marker:
            return None
        labels = title + "\n" + "\n".join(re.findall(
            r"(?im)^[ \t]*(?:\[\[(?:category|categoría|分類|分类):|\|\s*(?:genre|g[eé]nero|類型|类型)\s*=).*", text))
        if bool(FICTION.search(labels)) == bool(ESSAY.search(labels)):
            return None
        return ("fiction" if FICTION.search(labels) else "essays"), marker.group()
    if project in ("wikibooks", "wikiversity") and not TECHNICAL.search(title + "\n" + text[:1024]):
        return None
    if project == "wikinews" and not re.search(
            r"\{\{\s*(?:date|fecha|日期|publish|publicado|發佈|发布|發表|发表|archive|archivado)", text, re.I):
        return None
    return KINDS[project][0], project


def _segments(source, ns, title, text, authors, parent=None):
    if ns == 0:
        label = _main(source, title, text)
        if not label and parent:
            label = parent["genre"], parent["rights"]
        if label:
            a, b = _prose(text)
            yield label[0], a, b, authors, label[1]
        return
    # Independent sections only. A timestamp alone is not a turn. Demand
    # signed users, multiple distinct people and a directed instruction
    # before a further reply. No created role tags or added separators.
    edges = [0] + [m.start() for m in SECTION.finditer(text) if m.start()] + [len(text)]
    for start, end in zip(edges, edges[1:]):
        body = text[start:end]
        turns = list(SPEAKER.finditer(body))
        users = [_author(m[1]) for m in turns]
        if len(set(users)) < 2 or any(MACHINE.search(m[1]) for m in turns):
            continue
        alternating = sum(a != b for a, b in zip(users, users[1:]))
        directed = alternating >= 2 and INSTRUCTION.search(body[:turns[-2].end()])
        share = "dialogues" if directed else "forums"
        yield share, start, end, set(users), f"{len(turns)} UTC signatures, {alternating} speaker changes"


def _families(title, body, authors):
    keys = set(authors)
    if title:
        keys.add(_key(title))
    keys.update(_key(t) for t in LANG_LINK.findall(body))
    keys.update("author:" + _identity(re.sub(r"\[\[(?:[^:|\]]+:)?|\]\]", "", name))
                for name in AUTHOR.findall(body) if name.strip())
    keys.update("article:" + _identity(url) for url in EXTERNAL.findall(body))
    keys.update("wikidata:" + qid for qid in re.findall(r"\bQ\d{2,}\b", body))
    return sorted(k for k in keys if k.partition(":")[2].strip())


def _task_keys(content):
    """Group reused instructions even if users, linked pages and numbers change."""
    for name in re.findall(r"\{\{\s*(?:subst:)?([^|}\n]{2,100})", content, re.I):
        template = _identity(name)
        if re.search(r"request|instruct|petición|solicitud|aviso|請求|请求|申請|申请", template):
            yield "wiki-template:" + template
    for sentence in re.split(r"[.!?。！？\n]", content):
        if not INSTRUCTION.search(sentence):
            continue
        skeleton = re.sub(r"\[\[[^\]\n]+\]\]|\{\{[^}\n]+\}\}|https?://\S+|\d+", " # ", sentence)
        skeleton = _identity(skeleton)
        if len(skeleton.encode()) >= 32:
            yield "wiki-instruction:" + sha256(skeleton.encode()).hexdigest()


def _language(text, lang):
    # The project subdomain is not sufficient evidence for turns in another
    # language. Reject mixed or uninformative material conservatively.
    han = len(re.findall(r"[\u3400-\u9fff]", text))
    if lang == "zh":
        return han >= max(16, len(text) // 8)
    words = Counter(re.findall(r"\b[^\W\d_]+\b", text.casefold()))
    def count(vocabulary):
        return sum(words[w] for w in vocabulary.split())
    en = count("a an and are as by can for from in is of on or that the this to was we were with you")
    es = count("al como de del el en es esta la las los para por que se su una un y con ha fue")
    return han < len(text) // 8 and max(en, es) >= 6 and (en > es if lang == "en" else es > en)


def _candidate(source, member, page, best, created, exclude, parent=None):
    ns, title, ident = page
    stamp, rev_id, digest, text, authors = best
    native = f"{ident}:{rev_id}"
    raw = text.encode()
    for share, a, b, people, basis in _segments(source, ns, title, text, authors, parent):
        content = text[a:b]
        data = content.encode()
        if (len(data) < 512 or not people or sum(c.isalpha() for c in content) < len(content) * 0.35
                or not _language(content, source["lang"])):
            exclude(dict(source_id=source["id"], native_id=f"{native}:{a}",
                         reason="short, unattributed, markup-dominated or language uncertain"))
            continue
        offset = len(text[:a].encode())
        evidence = dict(shard=member["id"], page_id=ident, namespace=ns, title=title,
                        page_created_utc=created, revision_id=rev_id, revision_utc=stamp,
                        revision_sha1=digest, revision_sha256=sha256(raw).hexdigest(),
                        revision_url=f"https://{source['lang']}.{source['project']}.org/w/index.php?oldid={rev_id}",
                        byte_start=offset, byte_end=offset+len(data), share_basis=basis,
                        license=source["license"] if not ns else source["discussion_license"])
        # A project-wide forum title is not a single person or work.
        # Every signed participant remains a global transitive family link.
        links = set(_families(title if not ns else None, text if not ns else content, people))
        if parent:
            evidence["parent_work"] = parent
            links.update(parent["work_keys"])
        # Real collections only. Join chapters under one work, sections on
        # one board by one initiator, or reports with the same byline.
        if ns:
            initiator = _author(SPEAKER.search(content)[1])
            evidence["initiator"] = initiator
            collection = f"board:{source['id']}:{ident}:{initiator}"
            links.update(_task_keys(content))
        elif source["project"] == "wikisource":
            collection = _key(title)
        else:
            collection = "contributors:" + sha256("\n".join(sorted(people)).encode()).hexdigest()
        links.add(collection)
        yield dict(source_id=source["id"], native_id=f"{native}:{offset}", share=share,
                   lang=source["lang"], first_pub_date=stamp, evidence=evidence,
                   family_keys=sorted(links), collection_key=collection, raw=data)


def _check(digest, data):
    if re.fullmatch("[0-9a-f]{40}", digest):
        return digest == sha1(data).hexdigest()
    return (bool(re.fullmatch("[0-9a-z]{31}", digest))
            and int(digest, 36) == int(sha1(data).hexdigest(), 16))


def _history(stream, source, member, exclude, works=None):
    """Bound memory to one page's history metadata plus selected revision text.

    No assumption that the latest editor wrote the page. Prefer a substantial
    edition from the creator before later changes. Keep all contributing
    identities up to the retained revision. Discussion attribution comes from
    the signatures on the exact section. Never retain an unknown creator.
    """
    db = source["lang"] + source["project"]
    works = {} if works is None else works
    root = None
    checked = False
    for event, node in ET.iterparse(stream, events=("start", "end")):
        tag = node.tag = node.tag.rsplit("}", 1)[-1]
        if event == "start":
            if root is None:
                root = node
                if tag != "mediawiki":
                    raise ValueError("not MediaWiki XML")
            if tag == "page":
                if not checked:
                    raise ValueError("missing or wrong MediaWiki database")
                page = node
                info = best = score = parent = None
                authors, seen, first_edits = set(), set(), {}
                created, previous, previous_id = None, None, None
                reject = None
                sections = {}
            continue
        if tag == "dbname":
            if node.text != db:
                raise ValueError("wrong MediaWiki database")
            checked = True
        elif tag == "revision":
            page.remove(node)
            if info is None:
                ns = int(page.findtext("ns", "-1"))
                title, ident = page.findtext("title"), page.findtext("id")
                if not ident or not ident.isdigit() or not title:
                    raise ValueError("missing page identity")
                info = ns, title, ident
                if ns == 0 and "/" in title and source["project"] == "wikisource":
                    parent = works.get(_identity(title.split("/", 1)[0]))
            if ns not in (0, 1, 4, 5) or reject:
                continue
            stamp = _time(node.findtext("timestamp", ""))
            rev = node.findtext("id")
            if not rev or not rev.isdigit():
                reject = "missing revision id"
                continue
            if previous and (stamp < previous or node.findtext("parentid") != previous_id):
                reject = "unordered or incomplete revision history"
                continue
            previous, previous_id = stamp, rev
            if created is None:
                created = stamp
                if node.findtext("parentid", "0") != "0":
                    reject = "incomplete history"
                    continue
            if stamp > LATEST:
                continue
            if source["project"] == "wikinews" and created < "2005-09-26T00:00:00Z":
                reject = "before Wikinews CC-BY-2.5"
                continue
            field = node.find("text")
            if field is None or field.get("deleted") or node.findtext("model", "wikitext") != "wikitext":
                reject = "missing public wikitext history"
                continue
            text = field.text or ""
            who = node.findtext("contributor/username") or node.findtext("contributor/ip")
            if not who:
                reject = "suppressed author"
                continue
            bot = MACHINE.search(who) or MACHINE.search(node.findtext("comment", "") or "")
            if not bot:
                key = _author(who)
                authors.add(key)
                first_edits.setdefault(key, (stamp, rev))
            digest = node.findtext("sha1") or field.get("sha1", "")
            if not digest:
                reject = "missing revision hash"
                continue
            if digest in seen or REDIRECT.match(text):
                continue
            seen.add(digest)
            size = int(field.get("bytes", "-1"))
            if size < 0:
                reject = "missing revision byte count"
                continue
            if size < 512 and source["project"] != "wikisource":
                continue
            data = text.encode()
            if len(data) != size or not _check(digest, data):
                raise ValueError(f"{member['id']}/{rev}: revision bytes or SHA1 mismatch")
            generated = bool(bot or MACHINE.search(text))
            if ns != 0:
                if "(UTC)" not in text:
                    continue
                # Bind each exact discussion section to its *first* appearance,
                # even when a later revision changes the rest of the page.
                for _, a, b, _, _ in _segments(source, ns, title, text, authors):
                    sections.setdefault(sha256(text[a:b].encode()).digest(), (stamp, rev, generated, digest))
            else:
                a, b = _prose(text)
                sections.setdefault(sha256(text[a:b].encode()).digest(), (stamp, rev, generated, digest))
                if not parent and not _main(source, title, text):
                    continue
            if generated:
                continue
            # Prefer long, early, low-author-count prose. For discussions use
            # the most recent eligible revision to avoid preserving vandalism.
            priority = (stamp, int(rev)) if ns else (
                size > 32768, size >= 4096, -len(authors), size)
            if score is not None and priority <= score:
                continue
            score, best = priority, (stamp, rev, digest, text, authors.copy())
        elif tag == "page":
            if reject:
                exclude(dict(source_id=source["id"], native_id=info[2], reason=reject))
            elif best:
                if ns == 0 and source["project"] == "wikisource" and "/" not in title:
                    when, rev, digest, text, _ = best
                    genre, rights = _main(source, title, text)
                    works[_identity(title)] = dict(title=title, genre=genre, rights=rights,
                                                  work_keys=_families(title, text, ()),
                                                  revision_id=rev, sha1=digest, utc=when)
                for doc in _candidate(source, member, info, best, created, exclude, parent):
                    first, oldid, generated, digest = sections[sha256(doc["raw"]).digest()]
                    if generated:
                        exclude(dict(source_id=source["id"], native_id=doc["native_id"],
                                     reason="earliest occurrence flagged as automated"))
                        continue
                    if ns:
                        # Signatures can be copied with an archived thread.
                        # Require independent edits by its initiator and a
                        # second signed speaker by the first complete version.
                        edits = {k: first_edits[k] for k in doc["family_keys"] if k in first_edits
                                 and first_edits[k][0] <= first and int(first_edits[k][1]) <= int(oldid)}
                        if len(edits) < 2 or doc["evidence"]["initiator"] not in edits:
                            exclude(dict(source_id=source["id"], native_id=doc["native_id"],
                                         reason="insufficient independent speaker edit history"))
                            continue
                        doc["evidence"]["speaker_edits"] = edits
                    doc["first_pub_date"] = first
                    doc["evidence"]["first_section_revision"] = oldid
                    doc["evidence"]["first_revision_sha1"] = digest
                    yield doc
            root.remove(node)
    if not checked:
        raise ValueError("missing MediaWiki database identity")


def records(source: dict, fetch, exclude):
    """Stream deterministic candidates with per-source size strata."""
    validate(source)
    index = Path(fetch(source))
    budget = Counter()
    works = {}
    for shard in _shards(source, index):
        archive = Path(fetch(shard))  # fetch verifies supplied SHA1 and logs raw SHA256
        with _stream(archive, shard) as stream:
            for row in _history(stream, source, shard, exclude, works):
                size = len(row["raw"])
                key = row["share"], size > 32768
                limit = (14 if key[1] else 16) * 1024**2
                if budget[key] + size > limit:
                    exclude(dict(source_id=source["id"], native_id=row["native_id"],
                                 reason="source stratum byte budget", share=key[0]))
                    continue
                budget[key] += size
                yield row
