"""CPU-only comparison pools and pre-seal evidence. No panel input surface."""
from itertools import chain
import json
from pathlib import Path
import tempfile

from . import lexical, semantic
from .assembly import LOCK, select, summarize, units, validate_split
from .common import (AUX, CUTOFF, stamp, canonical, digest, file_hash, manifest, read,
                     require, save)

KINDS = ('raw32', 'fold32', 'raw128', 'fold128', 'jaccard', 'cosine')
TREES = ('D_train', 'D_dev', 'pool_lexical', 'pool_semantic')


def canary(encoder):
    """Require each specific detector on its own plant. No credit for incidental hits."""
    text = (b'At daybreak the surveyors unpacked a compass and two maps near the old '
            b'stone bridge. They followed the eastern bank to a bend in the river, '
            b'noting the willows, the mill and a row of red boats by the landing.')
    edited = bytearray(text)
    for i in range(19, len(edited), 24):
        edited[i] = ord('q') if edited[i] != ord('q') else ord('x')
    reference = {'river': text, 'cat': b'The cat is sleeping on the sofa.'}
    planted = {'copy': text, 'edit': bytes(edited),
               'translation_es': 'El gato está durmiendo en el sofá.'.encode(),
               'translation_zh': '猫正在沙发上睡觉。'.encode()}
    expected = [('copy', 'river', k) for k in KINDS[:4]] + [
        ('edit', 'river', 'jaccard'), ('translation_es', 'cat', 'cosine'),
        ('translation_zh', 'cat', 'cosine')]
    with tempfile.TemporaryDirectory() as tmp:
        lex, sem = Path(tmp)/'lexical', Path(tmp)/'semantic'
        lexical.build(lex, reference)
        semantic.build(sem, reference, encoder)
        hits = list(chain(lexical.scan(lex, planted), semantic.scan(sem, planted, encoder)))
    found = {(h['query'], h['target'], h['kind']) for h in hits}
    missing = sorted(set(expected) - found)
    require(not missing, f'missed canaries: {missing}')
    require(not any(q == 'edit' and k.endswith('32') for q, _, k in found),
            'edit must not rely on an exact match')
    require(not any(q.startswith('translation') and k != 'cosine' for q, _, k in found),
            'translation control is not isolated')
    return dict(scope='isolated controls only', encoder=encoder.metadata, required=expected,
                misses=len(missing), hits=hits,
                controls={k: v.decode() for k, v in (reference | planted).items()})


def data(rows):
    return {d['doc_id']: d['raw'] for d in rows}


def write_split(folder, rows):
    folder.mkdir()
    with (folder/'documents.jsonl').open('w', encoding='utf8') as out:
        for doc in rows:
            name = doc['doc_id'] + '.utf8'
            (folder/name).write_bytes(doc['raw'])
            out.write(canonical({k: v for k, v in doc.items() if k != 'raw'}))


def allocate(root, candidates, aux, encoder, exclude, limits):
    """Keep training fixed. Quarantine an entire dev component on any positive."""
    train = select(candidates, limits)
    training = {d['source_family'] for d in train + aux}
    available = [d for d in candidates if d['source_family'] not in training]
    targets = data(train + aux)
    rounds = 0
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        base = Path(tmp)
        tl, ts = base/'lex', base/'sem'
        dev = select(available, limits)
        lexical.build(tl, targets)
        while True:
            rounds += 1
            queries = data(dev)
            require(not queries.keys() & targets.keys(), 'split collision')
            hits = list(lexical.scan(tl, queries))
            # A lexical witness already excludes the whole family. Never infer on
            # known-rejected bytes. Both scans are compulsory on the final sets.
            if not hits:
                if not ts.exists():
                    semantic.build(ts, targets, encoder)
                with tempfile.TemporaryDirectory(dir=base) as current:
                    ds = Path(current)
                    semantic.build(ds, queries, encoder)
                    hits = list(semantic.scan_index(ts, ds))
                    if not hits:
                        semantic.select(root/'pool_semantic', [ts, ds], targets.keys() | queries.keys())
                        break
            mapping = {d['doc_id']: d['source_family'] for d in dev}
            quarantine = {mapping[h['query']] for h in hits}
            for h in hits:
                exclude(dict(reason='pre-seal overlap', round=rounds, witness=h,
                             excluded_dev_family=mapping[h['query']]))
            for d in available:
                if d['source_family'] in quarantine:
                    exclude(dict(reason='quarantined component', round=rounds,
                                 doc_id=d['doc_id'], family=d['source_family']))
            available = [d for d in available if d['source_family'] not in quarantine]
            dev = select(available, limits)
    retained = queries.keys() | targets.keys()
    for d in candidates:
        if d['doc_id'] not in retained:
            exclude(dict(doc_id=d['doc_id'], family=d['source_family'],
                         reason='not retained after family split and exact byte allocation',
                         refs=[[x['source_id'], x['native_id']] for x in d['members']]))
    train_families = {d['source_family'] for d in train}
    dev_families = {d['source_family'] for d in dev}
    require(not (training & dev_families), 'source family leakage')
    lexical.build(root/'pool_lexical', targets | queries)
    save(root/'overlap.json', dict(
        scope='D_dev x (D_train + declared auxiliary inputs)', attempts=rounds,
        train_documents=len(train), train_families=len(train_families), dev_documents=len(dev),
        dev_families=len(dev_families), auxiliary_documents=len(aux), common_families=0,
        query_ids_sha256=digest(canonical(sorted(queries)).encode()),
        target_ids_sha256=digest(canonical(sorted(targets)).encode()),
        hits={k: sum(h['kind'] == k for h in hits) for k in KINDS},
        unresolved_cosine=0, policy='exclude entire development family on any hit, no overrides',
        forms=['raw UTF-8', 'NFKC, casefold, NFKC, whitespace fold'], exact_bytes=[32,128],
        jaccard=dict(window_bytes=512, stride_bytes=64, char_grams=5, threshold=0.50),
        cosine=dict(threshold=0.85, comparison='all whole-document and passage rows')))
    return train, dev


def assemble(root, rows, sources, policy, encoder, exclude, limits=LOCK):
    docs, aux = units(rows, policy, sources, exclude, limits)
    save(root/'candidate_counts.json', summarize(docs))
    train, dev = allocate(root, docs, aux, encoder, exclude, limits)
    groups = {'D_train': train, 'D_dev': dev}
    for name, records in groups.items():
        write_split(root/name, records)
    if aux:
        write_split(root/'auxiliary', aux)
    counts = {name: validate_split(records, limits) for name, records in groups.items()}
    save(root/'counts.json', counts)
    # These are cues for independent provenance review, never automatic
    # attestations of intent, rights, human origin or task success.
    with (root/'review.jsonl').open('w', encoding='utf8') as review:
        for d in train + dev + aux:
            for m in d['members']:
                ev = m['evidence']
                checks = ['human origin', 'original rights', 'language and share',
                          'author / work / translation / template linkage']
                if ev.get('review_required'):
                    checks.append('verify that the revised call corrects the prior result')
                elif d['share'] == 'workflows':
                    checks.append('confirm recorded execution and recovery')
                review.write(canonical(dict(doc_id=d['doc_id'], source_id=m['source_id'],
                    native_id=m['native_id'], sha256=m['sha256'], checks=checks)))
    roles = {k: [r['doc_id'] for r in aux if k in r['auxiliary']] for k in AUX}
    save(root/'coverage.json', dict(
        auxiliary=roles, explanation=policy['explanation'],
        comparison_documents=len(aux)+len(train)+len(dev),
        membership={k: [d['doc_id'] for d in v] for k, v in groups.items()}))
    return counts


def finalize(root, provenance):
    manifests = {}
    for name in TREES:
        path = root/(name + '.sha256.json')
        save(path, manifest(root/name))
        manifests[name] = file_hash(path)
    save(root/'return.json', dict(provenance, T_cutoff=CUTOFF,
        manifest_sha256=manifests, receipts={name: file_hash(root/name) for name in
            ('sources.jsonl', 'exclusions.jsonl', 'review.jsonl', 'coverage.json', 'counts.json',
             'canary.json', 'overlap.json', 'policy.json', 'catalog.json')},
        signed=False))
    save(root/'SHA256.json', manifest(root))
    verify(root, LOCK if provenance['mode'] == 'candidate' else None)


def lines(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)


def verify(root, limits=LOCK):
    expected = read(root/'SHA256.json')
    require([r for r in manifest(root) if r['path'] != 'SHA256.json'] == expected,
            'artifact manifest does not match')
    result = read(root/'return.json')
    require(result['T_cutoff'] == CUTOFF and not result['signed'], 'wrong packet status')
    for name, expected_hash in result['receipts'].items():
        require(Path(name).name == name and file_hash(root/name) == expected_hash,
                'receipt mismatch')
    for name in TREES:
        path = root/(name + '.sha256.json')
        require(read(path) == manifest(root/name) and
                result['manifest_sha256'][name] == file_hash(path), f'bad manifest for {name}')
    overlap = read(root/'overlap.json')
    require(overlap['hits'] == dict.fromkeys(KINDS, 0) and not overlap['common_families']
            and not overlap['unresolved_cosine'] and read(root/'canary.json')['misses'] == 0,
            'scanner gates not met')
    ids, family_sets = {}, {}
    sources = {}
    if result['mode'] == 'candidate':
        for entry in lines(root/'sources.jsonl'):
            require(entry['id'] not in sources, 'duplicate archive')
            sources[entry['id']] = entry
        require(sources, 'missing archive log')
    coverage = read(root/'coverage.json')
    counts = read(root/'counts.json')
    for name in ('D_train', 'D_dev', 'auxiliary'):
        folder = root/name
        if name == 'auxiliary' and not folder.is_dir():
            require(not any(coverage['auxiliary'].values()), 'missing auxiliary')
            continue
        docs = list(lines(folder/'documents.jsonl'))
        for d in docs:
            did = d['doc_id']
            require(did not in ids and did == digest(canonical(d['members']).encode()),
                    'invalid document id')
            require(stamp(d['first_pub_date']) <= stamp(CUTOFF) and
                    d['first_pub_date'] == d['members'][-1]['first_pub_date'], 'unverified date')
            raw = (folder/(did+'.utf8')).read_bytes()
            require(digest(raw) == d['doc_sha256'] and len(raw) == d['byte_len'], 'corrupt bytes')
            ids[did] = digest(raw)
            d['raw'] = raw
            begin = 0
            for m in d['members']:
                if sources:
                    src = sources[m['source_id']]
                    require(stamp(m['first_pub_date']) <= stamp(src['published_before']) <= stamp(CUTOFF),
                            'date outside archive bounds')
                    ev = m['evidence']
                    if d['share'] == 'workflows':
                        require(ev['event_time'] == m['first_pub_date'] and
                                (ev.get('event_archive') or ev.get('parent_id')) in sources,
                                'missing public event receipt')
                    else:
                        require(ev['shard'] in sources and ev['first_section_revision'],
                                'missing wiki revision receipt')
                require(m['begin'] == begin and digest(raw[begin:m['end']]) == m['sha256'],
                        'bad constituent evidence')
                begin = m['end']
            require(begin == len(raw), 'unaccounted source bytes')
        family_sets[name] = {d['source_family'] for d in docs}
        if name != 'auxiliary':
            require([d['doc_id'] for d in docs] == coverage['membership'][name], 'membership')
            if limits:
                require(validate_split(docs, limits) == counts[name], 'wrong counts')
    require(not family_sets['D_dev'] & (family_sets['D_train'] | family_sets.get('auxiliary', set())),
            'family collision')
    for side, ids_ in [('query', coverage['membership']['D_dev']),
                       ('target', set(ids)-set(coverage['membership']['D_dev']))]:
        require(overlap[side+'_ids_sha256'] == digest(canonical(sorted(ids_)).encode()),
                'scan coverage mismatch')
    for inventory in (lines(root/'pool_lexical'/'documents.jsonl'),
                      read(root/'pool_semantic'/'index.json')['documents']):
        require({r['doc_id']: r['doc_sha256'] for r in inventory} == ids,
                'pool coverage mismatch')
    require(len(ids) == coverage['comparison_documents'], 'missing comparison documents')
