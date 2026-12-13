"""Canonical serialization, policy constants and binding of every downloaded byte."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
import hashlib

HERE = Path(__file__).resolve().parent
CUTOFF = '2022-11-29T23:59:59Z'
SHARES = ('reporting', 'fiction', 'essays', 'forums', 'technical', 'reference',
          'dialogues', 'workflows')
WEIGHTS = {'en': 2, 'es': 1, 'zh': 1}
CELLS = tuple((s, l) for s in SHARES for l in WEIGHTS)
AUX = ('dictionaries', 'lexicons', 'tuning', 'replay')
BASE = 'eb2ab17819bfda81da4f14391d09c4686c6b3537'


def require(ok, why):
    if not ok:
        raise ValueError(why)


def stamp(value):
    require(isinstance(value, str) and re.fullmatch(
        r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?Z', value),
        f'expected a UTC publication instant, got {value!r}')
    return datetime.fromisoformat(value)


def now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(',', ':')) + '\n'


def save(path, obj):
    path.write_bytes(canonical(obj).encode())


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return sha256(data).hexdigest()


def file_hash(path, algorithm='sha256'):
    with path.open('rb') as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def manifest(root):
    """Also bind filenames, lengths, order, metadata and index sidecars."""
    result = []
    for p in sorted(root.rglob('*')):
        require(not p.is_symlink(), f'unexpected symlink {p}')
        if p.is_file():
            result.append(dict(path=p.relative_to(root).as_posix(), bytes=p.stat().st_size,
                               sha256=file_hash(p)))
    require(result, 'empty manifest')
    return result


def check_source(src):
    parts = urlsplit(src['url'])
    require(parts.scheme == 'https' and parts.hostname and not parts.username
            and not parts.fragment and not parts.query, 'expected an exact public HTTPS URL')
    require(all(isinstance(src.get(k), str) and src[k].strip()
                for k in ('id', 'license', 'revision')), 'missing source details')
    require(not set(re.split(r'[/.:]', src['url'].lower())) &
            {'main', 'master', 'latest', 'head', 'current', 'trunk'}, 'moving endpoint')
    require(stamp(src['published_before']) <= stamp(CUTOFF), 'source outside cutoff')
    for alg, length in (('sha256', 64), ('sha1', 40)):
        if alg in src:
            require(re.fullmatch('[a-f0-9]{%d}' % length, src[alg]), 'invalid digest')


class Fetch:
    """Per-URL write-once cache. A rerun rehashes files, never re-dates cache hits."""
    def __init__(self, cache, log, offline=False, opener=urlopen):
        self.cache, self.log, self.offline, self.opener = cache, log, offline, opener
        self.seen = {}
        cache.mkdir(parents=True, exist_ok=True)

    def __call__(self, src):
        check_source(src)
        url = src['url']
        identity = {k: src[k] for k in ('id', 'url', 'revision', 'license', 'published_before')}
        key = digest(url.encode())
        folder = self.cache / key
        folder.mkdir(exist_ok=True)
        name = urlsplit(url).path.split('/')[-1]
        require(name not in ('', '.', '..', 'receipt.json'), 'bad filename')
        raw, receipt = folder / name, folder / 'receipt.json'
        rejection = folder / 'unavailable.json'
        if rejection.exists():
            rejected = read(rejection)
            require(rejected['identity'] == identity and rejected['status'] in [404,410],
                    'rejection receipt mismatch')
            raise HTTPError(url, rejected['status'], 'frozen unavailability', {}, None)
        if receipt.exists():
            row = read(receipt)
            require(all(row[k] == v for k, v in identity.items()), 'cache identity mismatch')
            require(raw.stat().st_size == row['bytes'] and file_hash(raw) == row['raw_sha256'],
                    f'cache corrupt: {name}')
            stamp(row['fetched_utc'])
        else:
            require(not self.offline, f'no cached archive for {url}')
            for attempt in range(3):
                try:
                    row = self.download(raw, src, identity)
                    break
                except (OSError, EOFError) as error:
                    if isinstance(error, HTTPError) and error.code in (404,410):
                        save(rejection, dict(identity=identity, status=error.code, checked=now()))
                    if (isinstance(error, HTTPError) and
                            error.code not in (408, 429, 500, 502, 503, 504)) or attempt == 2:
                        raise
                    delay = (error.headers or {}).get('Retry-After') if isinstance(error, HTTPError) else None
                    if delay and not delay.isdigit():
                        from email.utils import parsedate_to_datetime
                        time.sleep(max(0, parsedate_to_datetime(delay).timestamp() - time.time()))
                    else:
                        time.sleep(int(delay) if delay else 2 ** attempt)
        for alg in ('sha256', 'sha1'):
            if alg in src:
                actual = row['raw_sha256'] if alg == 'sha256' else file_hash(raw, alg)
                require(actual == src[alg], f'archive {alg} mismatch: {name}')
        if not receipt.exists():
            save(receipt, row)
        if src['id'] in self.seen:
            require(self.seen[src['id']] == row, 'same source id for different archives')
        else:
            self.seen[src['id']] = row
            self.log.write(canonical(row))
            self.log.flush()
        return raw

    def download(self, raw, src, identity):
        limit = src.get('max_bytes')
        request = Request(src['url'], headers={'User-Agent': 'K28-public-archive/1.0',
                                                'Accept-Encoding': 'identity'})
        with self.opener(request, timeout=120) as resp, tempfile.NamedTemporaryFile(
                dir=raw.parent, delete=False) as out:
            tmp = Path(out.name)
            try:
                require(urlsplit(resp.geturl()).scheme == 'https', 'downgraded redirect')
                size = resp.headers.get('Content-Length')
                if limit and size and int(size) > limit:
                    raise OverflowError('above archive budget')
                h = sha256()
                while chunk := resp.read(1 << 20):
                    if limit and out.tell() + len(chunk) > limit:
                        raise OverflowError('above archive budget')
                    h.update(chunk)
                    out.write(chunk)
                require(out.tell() and (not size or int(size) == out.tell()), 'short download')
                out.flush()
                os.fsync(out.fileno())
                row = dict(identity, raw_sha256=h.hexdigest(), bytes=out.tell(), fetched_utc=now())
                os.replace(tmp, raw)
                return row
            finally:
                tmp.unlink(missing_ok=True)
