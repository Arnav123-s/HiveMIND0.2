"""K28-DATA-BUILD. No user-supplied data path, scoring, or panel operations."""
import argparse
from collections import Counter
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import unicodedata

from .common import (BASE, CELLS, CUTOFF, Fetch, HERE, canonical, check_source, digest,
                     file_hash, read, require, save, stamp)
from . import events, packet, preflight, publication, semantic, wiki, workflows
from .assembly import LOCK, summarize, units


def catalog():
    pins = {}
    ids, coverage = set(), set()
    for adapter in (wiki, workflows, events):
        key = adapter.__name__.split('.')[-1]
        pins[key] = read(HERE/(key+'.json'))
        require(pins[key], 'empty pin list')
        for src in pins[key]:
            adapter.validate(src)
            check_source(src)
            require(src['id'] not in ids, 'duplicate source identifier')
            ids.add(src['id'])
            coverage.update((s, src['lang']) for s in src['shares'] if src['lang'] != 'multi')
    require(coverage == set(CELLS), 'missing source coordinate')
    pins['publication'] = publication.publication_catalog(pins['workflows'])
    pins['encoder'] = semantic.PIN
    for src in pins['workflows']:
        require(stamp(src['tip_commit_date']) <= stamp(CUTOFF), 'late archive')
    require(all(key in pins for key in ('publication','wiki','workflows','events')),
            'catalog incomplete')
    return pins


def git_info():
    def git(*args):
        return subprocess.check_output(['git', '-C', HERE.parent, *args], text=True).strip()
    require(not git('status', '--porcelain', '--untracked-files=all', '--', 'k28_data'),
            'commit or restore the recipe before issuing evidence')
    sha = git('log', '-1', '--format=%H', '--', 'k28_data')
    return dict(builder_git_sha=sha, scanner_git_sha=sha, base_git_sha=BASE,
                tree=git('rev-parse', 'HEAD:k28_data'), python=platform.python_version(),
                unicode=unicodedata.unidata_version, cpu=platform.machine(), gpu=0, kaggle_cpu=0)


def all_notebooks(pins, fetch, exclude):
    for src in pins['workflows']:
        yield from workflows.records(src, fetch, exclude)


def source_rows(pins, fetch, exclude):
    for src in pins['wiki']:
        yield from wiki.records(src, fetch, exclude)
    # A committer clock is not evidence of a public release. Only rows
    # corroborated by the historical public event feed may leave this step.
    yield from publication.public_records(all_notebooks(pins, fetch, exclude), fetch, exclude)
    for src in pins['events']:
        yield from events.records(src, fetch, exclude)


def audit_notebooks(pins, cache):
    """Replay accessible raw archives. Do not issue a split or certify first publication."""
    with TemporaryDirectory() as tmp, (Path(tmp)/'sources').open('w', encoding='utf8') as log:
        fetch = Fetch(cache, log, offline=True)
        reasons = Counter()
        def reject(row):
            reasons[row['reason']] += 1
        raw = list(all_notebooks(pins, fetch, reject))
        require(len(raw) == sum(len(s['blobs']) for s in pins['workflows']), 'incomplete replay')
        by_evidence = Counter('error_then_retry' if any(c[-1]=='error-recovery'
                             for c in r['evidence']['corrections']) else 'revised_call_only'
                             for r in raw)
        workflows_by_lang = Counter(r['lang'] for r in raw)
        docs, _ = units(raw, read(HERE/'policy.json'), fetch.seen, reject)
        return dict(scope='archive replay only, not publication-verified or split',
                    catalog_sha256=digest(canonical(pins['workflows']).encode()),
                    fetched_archives=len(fetch.seen), archive_bytes=sum(r['bytes'] for r in fetch.seen.values()),
                    archives_sha256=file_hash(Path(tmp)/'sources'), git_blobs=workflows_by_lang,
                    raw_bytes=sum(len(d['raw']) for d in raw),
                    extraction_sha256=digest(canonical(sorted((r['source_id'], r['native_id'],
                                                               digest(r['raw'])) for r in raw)).encode()),
                    candidate_upper_bounds=[c for c in summarize(docs) if c['share']=='workflows'],
                    exclusions=reasons, correction_evidence=by_evidence, publication_verified=False)


def build(dest, cache, pins, provenance, encoder, offline):
    require(not dest.exists(), 'use a new destination, existing output is never replaced')
    staging = dest.with_name(dest.name+'.incomplete')
    staging.mkdir(parents=True, exist_ok=False)
    policy = read(HERE/'policy.json')
    try:
        save(staging/'catalog.json', pins)
        save(staging/'policy.json', policy)
        save(staging/'canary.json', packet.canary(encoder))
        save(staging/'model.json', encoder.metadata)
        with (staging/'sources.jsonl').open('w', encoding='utf8') as log, (
                staging/'exclusions.jsonl').open('w', encoding='utf8') as exclusions:
            fetch = Fetch(cache/'archives', log, offline=offline)
            def reject(obj):
                exclusions.write(canonical(obj))
            packet.assemble(staging, source_rows(pins, fetch, reject), fetch.seen,
                            policy, encoder, reject)
        require(git_info() == provenance, 'recipe changed during build')
        packet.finalize(staging, dict(provenance, mode='candidate',
            status='UNSIGNED • Watch review required', gates=vars(LOCK)))
        staging.rename(dest)
    except Exception as exc:
        save(staging/'STOP.json', dict(mode='incomplete', error=type(exc).__name__,
                                      reason=str(exc), sealed=False, **provenance))
        raise
    return dict(status='UNSIGNED, ready for independent review', path=str(dest),
                root_sha256=file_hash(dest/'SHA256.json'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('preflight', 'build', 'replay', 'verify', 'pins', 'audit-notebooks'))
    p.add_argument('path', type=Path, help='output file, packet directory or notebook cache')
    p.add_argument('--cache', type=Path, help='private persistent download cache')
    args = p.parse_args()
    path = args.path.absolute()
    require(sys.version_info[:2] == (3, 12) and sys.byteorder == 'little',
            'requires little-endian CPython 3.12')
    if args.action == 'verify':
        packet.verify(path)
        print('Manifest, split and coverage checks passed. No signature implied.')
        return
    pins = catalog()
    if args.action == 'pins':
        require(not path.exists(), 'existing destination')
        save(path, pins)
        return
    if args.action == 'audit-notebooks':
        print(canonical(audit_notebooks(pins, path)), end='')
        return
    provenance = git_info()
    if args.action == 'preflight':
        require(not path.exists(), 'existing destination')
        encoder = semantic.offline_model()
        report = preflight.run(encoder, provenance, digest(canonical(pins).encode()))
        save(path, report)
        print(canonical(dict(preflight='PASS', misses=report['canary']['misses'],
                             scope=report['scope'], sha256=file_hash(path))), end='')
        return
    require(args.cache, 'specify --cache outside the packet')
    cache = args.cache.resolve()
    require(not cache.is_relative_to(path.resolve()), 'cache inside packet')
    cache.mkdir(parents=True, exist_ok=True)
    offline = args.action == 'replay'
    os.environ['K28_MODEL_CACHE'] = str(cache/'model')
    encoder = semantic.offline_model() if offline else semantic.model(cache/'model')
    print(canonical(build(path, cache, pins, provenance, encoder, offline)), end='')


if __name__ == '__main__':
    main()
