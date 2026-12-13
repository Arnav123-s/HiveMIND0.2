"""Build documentary units, close family links globally, then balance original bytes."""
from collections import defaultdict
from dataclasses import dataclass

from .common import AUX, CELLS, CUTOFF, WEIGHTS, canonical, digest, require, stamp
from .lexical import fold


@dataclass(frozen=True)
class Limits:
    families: int = 30
    min_document: int = 32769     # a target *after* the longest context
    min_quarter: int = 262144     # 4 quarters per share

    def __post_init__(self):
        require(min(vars(self).values()) > 0, 'invalid floors')


LOCK = Limits()


class Closure:
    """Transitive union over works, authors, editions, aliases and templates."""
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, keys):
        roots = {self.find(k) for k in keys}
        root = min(roots)
        for other in roots:
            self.parent[other] = root


def key(value):
    require(isinstance(value, str) and ':' in value and value.partition(':')[2].strip(),
            'missing family evidence')
    return fold(value)


def units(records, policy, sources, exclude, limits=LOCK):
    require(policy['cutoff'] == CUTOFF and set(policy['auxiliary']) == set(AUX),
            'incomplete comparison inventory')
    aux = defaultdict(list)
    for name, refs in policy['auxiliary'].items():
        for ref in refs:
            aux[tuple(ref)].append(name)
    tree, by_ref = Closure(), {}
    for link in policy['family_links']:
        require(len(link) >= 2, 'a link must have at least two keys')
        tree.join(map(key, link))
    for row in records:
        sid, nid = row['source_id'], row['native_id']
        ref = sid, nid
        require(ref not in by_ref and sid in sources and nid, f'unbound or duplicate {ref}')
        source = sources[sid]
        when = stamp(row['first_pub_date'])
        require(when <= stamp(source['published_before']) <= stamp(CUTOFF),
                f'publication after bound: {ref}')
        require(isinstance(row['evidence'], dict) and row['evidence'], f'no evidence: {ref}')
        cell = row['share'], row['lang']
        require(cell in CELLS, 'undeclared language/share')
        raw = row['raw']
        require(type(raw) is bytes and raw and raw.decode().strip(), f'invalid bytes: {ref}')
        require(not any(row.get(k) or row['evidence'].get(k) for k in
                        ('synthetic', 'generated', 'external_ai')), f'generated source: {ref}')
        links = {key(k) for k in row['family_keys']}
        require(links, f'no family keys for {ref}')
        if row.get('collection_key'):
            require(key(row['collection_key']) in links, 'unbound collection key')
        links.update(('raw:' + digest(raw), 'fold:' + digest(fold(raw.decode()).encode())))
        tree.join(links)
        by_ref[ref] = dict(row, family_keys=sorted(links))

    missing = set(aux) - by_ref.keys()
    require(not missing, f'unfetched auxiliary inventory {missing}')
    rejected = {tree.find(key(k)) for k in policy['excluded_keys']}
    grouped = defaultdict(list)
    separate = []
    for ref, row in by_ref.items():
        root = tree.find(row['family_keys'][0])
        if root in rejected:
            require(ref not in aux, 'excluded auxiliary input must be resolved')
            exclude(dict(ref=ref, reason='excluded family', key=root))
            continue
        family = digest(root.encode())
        if ref in aux:
            separate.append(document([row], family, sorted(set(aux[ref]))))
            continue
        # No cross-author padding, translated material, or unrelated short
        # records joined to simulate context. Only an explicit collection
        # under a common source + creator may contribute multiple members.
        collection = row.get('collection_key') or ('single', ref)
        grouped[family, row['share'], row['lang'], ref[0], collection].append(row)
    docs = []
    for (family, *_), members in grouped.items():
        members.sort(key=lambda r: (stamp(r['first_pub_date']), r['native_id']))
        parts, size, completed = [], 0, []
        for row in members:
            parts.append(row)
            size += len(row['raw'])
            if size >= limits.min_document:
                completed.append(parts)
                parts, size = [], 0
        if parts and completed:
            completed[-1].extend(parts)
        elif parts:
            exclude(dict(reason='insufficient context within collection', family=family,
                         refs=[[r['source_id'], r['native_id']] for r in parts], byte_len=size))
        docs.extend(document(group, family) for group in completed)
    ids = [d['doc_id'] for d in docs + separate]
    require(len(ids) == len(set(ids)), 'duplicate document identifiers')
    return sorted(docs, key=lambda d: d['doc_id']), separate


def document(group, family, roles=None):
    first = group[0]
    offsets, n = [], 0
    for part in group:
        meta = {k: v for k, v in part.items() if k not in ('raw', 'share', 'lang')}
        end = n + len(part['raw'])
        offsets.append(dict(meta, begin=n, end=end, sha256=digest(part['raw'])))
        n = end
    raw = b''.join(p['raw'] for p in group)
    return dict(doc_id=digest(canonical(offsets).encode()), share=first['share'],
                lang=first['lang'], source_family=family, byte_len=n,
                doc_sha256=digest(raw), first_pub_date=group[-1]['first_pub_date'],
                members=offsets, auxiliary=roles or [], raw=raw)


def cell(d):
    return d['share'], d['lang']


def summarize(rows):
    table = []
    for share, lang in CELLS:
        docs = [r for r in rows if cell(r) == (share, lang)]
        sizes = [d['byte_len'] for d in docs]
        table.append(dict(share=share, lang=lang, documents=len(docs), bytes=sum(sizes),
                          families=len({d['source_family'] for d in docs}),
                          shortest=min(sizes, default=0), longest=max(sizes, default=0)))
    return table


def validate_split(rows, limits=LOCK):
    table = summarize(rows)
    unit = table[1]['bytes']
    require(unit >= limits.min_quarter, 'less than the share floor')
    for c in table:
        require(c['families'] >= limits.families and c['shortest'] >= limits.min_document
                and c['bytes'] == unit * WEIGHTS[c['lang']], f'split floor or weight: {c}')
    for d in rows:
        require(len(d['raw']) == d['byte_len'] and digest(d['raw']) == d['doc_sha256'],
                'payload integrity')
    return table


def plan(rows, limits):
    """Fix the family floor, then solve a whole-document subset sum.

    Bit i is set iff i extra bytes can be selected. This preserves complete
    turns, executions and corrections. No truncation, padding or oversampling.
    """
    anchors, extras, families = [], [], set()
    for d in sorted(rows, key=lambda r: (r['byte_len'], r['doc_id'])):
        f = d['source_family']
        if len(families) < limits.families and f not in families:
            families.add(f)
            anchors.append(d)
        else:
            extras.append(d)
    return anchors, extras, sum(d['byte_len'] for d in anchors)


def reachable(extras, cap, checkpoints=None):
    mask = (1 << (cap + 1)) - 1
    bits = 1
    for i, d in enumerate(extras):
        if checkpoints is not None and i % 32 == 0:
            checkpoints.append(bits)
        if d['byte_len'] <= cap:
            bits |= (bits << d['byte_len']) & mask
        if bits >> cap and checkpoints is not None:
            return bits
    return bits


def reconstruct(base, extras, need):
    if need == 0:
        return base
    points = []
    possible = reachable(extras, need, points)
    require(possible >> need, 'subset reconstruction failed')
    chosen = list(base)
    for j in reversed(range(len(points))):
        bits, layer = points[j], []
        for d in extras[32*j:32*j+32]:
            layer.append((bits, d))
            bits |= (bits << d['byte_len']) & ((1 << (need + 1))-1)
        for prev, doc in reversed(layer):
            if not (prev >> need & 1):
                need -= doc['byte_len']
                chosen.append(doc)
        if not need:
            break
    require(need == 0, 'byte balance mismatch')
    return chosen


def select(pool, limits=LOCK):
    groups = defaultdict(list)
    for d in pool:
        groups[cell(d)].append(d)
    shortages = [c for c in summarize(pool) if c['families'] < limits.families]
    require(not shortages, f'independent families below floor: {shortages}')
    plans = {k: plan(groups[k], limits) for k in CELLS}
    low = max(limits.min_quarter, max((n+WEIGHTS[l]-1)//WEIGHTS[l]
                                     for (_, l), (_, _, n) in plans.items()))
    high = min(sum(d['byte_len'] for d in group)//WEIGHTS[k[1]]
               for k, group in groups.items())
    require(low <= high, f'no common byte budget, need {low} bytes per quarter, have {high}')
    # Try small budgets first. Expand only if scarce cells force a larger packet.
    cap = min(high, low + (1 << 20))
    while True:
        common = ((1 << (cap-low+1)) - 1) << low
        for (_, lang), (_, more, n) in plans.items():
            w = WEIGHTS[lang]
            choices = reachable(more, cap*w-n) << n
            if w == 2:  # decimate bit positions 0, 2, 4 ... (EN)
                choices = int(bin(choices)[2:][::-2][::-1], 2)
            common &= choices
            if not common:
                break
        if common or cap == high:
            break
        cap = min(high, cap*2)
    require(common, 'whole-document exact balance impossible with available candidates')
    quarter = (common & -common).bit_length()-1
    chosen = []
    for (_, lang), (base, more, n) in plans.items():
        chosen.extend(reconstruct(base, more, WEIGHTS[lang]*quarter - n))
    validate_split(chosen, limits)
    return sorted(chosen, key=lambda d: d['doc_id'])
