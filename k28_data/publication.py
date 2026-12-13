"""Require a contemporaneous public GitHub push for each pinned notebook.

A Git clock only selects an archive hour. The edition is dated by the earliest
public PushEvent in that hour identifying the exact introducing commit in the
same repository. If publication was deferred into another hour, or GH Archive
omitted the event, exclude the notebook. Neither the archive download time nor
the tip commit time is a substitute. Never copy an event body into the corpus.
"""
from collections import defaultdict
import gzip
import json
import re
from urllib.error import HTTPError

from . import events, workflows
from .common import CUTOFF, check_source, digest, require, stamp


def _hour(value):
    instant = stamp(value)
    require(stamp('2015-01-01T00:00:00Z') <= instant <= stamp(CUTOFF),
            'outside supported public event period')
    return instant.replace(minute=0, second=0, microsecond=0)


def _source(hour):
    # GH Archive uses an unpadded hour in filenames, ISO UTC uses two digits.
    source = events._entry(f'{hour.date()}-{hour.hour}')
    check_source(source)
    return source


def publication_catalog(sources):
    """Derive every metadata-only archive pin from the frozen notebook pins."""
    hours = set()
    for source in sources:
        workflows.validate(source)
        hours.update(_hour(p['first_pub_date']) for p in source['blobs'].values())
    return [_source(h) for h in sorted(hours)]


def _commits(payload):
    head = payload.get('head')
    if isinstance(head, str):
        yield head, 'head'
    for item in payload.get('commits') or []:
        if (isinstance(item, dict) and item.get('distinct') is True
                and isinstance(item.get('sha'), str) and item['sha'] != head):
            yield item['sha'], 'distinct'


def _witnesses(path, hour, targets):
    """Read to the gzip trailer, even after a hit. File order is not time order."""
    tokens = {sha.encode('ascii') for repo, sha in targets}
    earliest = {}
    with gzip.open(path, 'rb') as stream:
        for line, raw in enumerate(stream, start=1):
            # Avoid JSON-decoding many GB of unrelated public events. Never
            # treat a substring hit (e.g. SHA in the commit message) as proof.
            if b'PushEvent' not in raw or not any(token in raw for token in tokens):
                continue
            event = json.loads(raw)
            if event.get('type') != 'PushEvent' or event.get('public') is not True:
                continue
            repo = (event.get('repo') or {}).get('name')
            eid = str(event.get('id'))
            if not isinstance(repo, str) or not re.fullmatch(r'[0-9]{1,24}', eid):
                continue
            try:
                date = event['created_at']
                if _hour(date) != hour:
                    continue
            except (KeyError, ValueError):
                continue
            for commit, kind in _commits(event.get('payload') or {}):
                key = repo, commit
                if key not in targets:
                    continue
                candidate = (stamp(date), int(eid), line, kind, date, digest(raw))
                earliest[key] = min(candidate, earliest.get(key, candidate))
    return earliest


def public_records(rows, fetch, exclude):
    """Process *all* workflows.records outputs together, scanning each hour once."""
    pending = defaultdict(list)
    for row in rows:
        evidence = row['evidence']
        repo, commit = evidence['repo'], evidence['commit']
        require(re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repo)
                and re.fullmatch('[a-f0-9]{40}', commit), 'invalid publication target')
        pending[_hour(row['first_pub_date'])].append(row)
    for hour in sorted(pending):
        source = _source(hour)
        group = pending.pop(hour)
        wanted = {(r['evidence']['repo'], r['evidence']['commit']) for r in group}
        why = 'no matching public PushEvent in the introducing commit hour'
        try:
            matches = _witnesses(fetch(source), hour, wanted)
        except HTTPError as e:
            if e.code not in (404, 410):
                raise
            why = f'public event hour unavailable (HTTP {e.code})'
            matches = {}
        for row in group:
            ev, git_time = row['evidence'], row['first_pub_date']
            key = ev['repo'], ev['commit']
            match = matches.get(key)
            if not match or match[0] < stamp(git_time):
                exclude(dict(source_id=row['source_id'], native_id=row['native_id'],
                             event_archive=source['id'], repo=key[0], commit=key[1],
                             git_time=git_time, reason=why if not match else
                             'public push predates the introducing commit clock'))
                continue
            _, event_id, line, kind, date, line_hash = match
            proof = dict(ev, git_time=git_time, git_clock=ev.get('clock'),
                         clock='earliest matching public PushEvent in introducing commit hour',
                         event_archive=source['id'], event_url=source['url'],
                         event_id=str(event_id), event_time=date, event_line=line,
                         event_line_sha256=line_hash, event_match=kind)
            yield dict(row, first_pub_date=date, evidence=proof)
