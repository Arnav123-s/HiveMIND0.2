"""Offline Git publication controls. No network or corpus payloads."""
import gzip
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from urllib.error import HTTPError

from . import events, publication
from .common import CUTOFF, Fetch, HERE, canonical, digest, read


class PublicationTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.row = {
            'source_id': 'test-archive', 'native_id': 'control.ipynb',
            'first_pub_date': '2019-10-17T12:20:00Z',
            'evidence': {'repo': 'example/notes', 'commit': 'b' * 40, 'clock': 'git'},
        }
        self.event = {
            'type': 'PushEvent', 'public': True, 'id': '512',
            'repo': {'name': 'example/notes'}, 'created_at': '2019-10-17T12:25:05Z',
            'payload': {'head': 'b' * 40},
        }
        self.calls, self.drops = [], []

    def run_archive(self, data, rows=None):
        path = self.root / 'metadata.json.gz'
        path.write_bytes(gzip.compress(b''.join(canonical(ev).encode() for ev in data)))

        def fetch(source):
            self.calls.append(source)
            return path

        return list(publication.public_records(rows or [self.row], fetch, self.drops.append))

    def test_catalog_covers_git_hours_exactly(self):
        sources = read(HERE / 'workflows.json')
        pins = publication.publication_catalog(sources)
        hours = sorted({meta['first_pub_date'][:13] for source in sources
                        for meta in source['blobs'].values()})
        self.assertEqual([p['published_before'][:13] for p in pins], hours)
        self.assertEqual(pins, publication.publication_catalog(reversed(sources)))
        self.assertEqual(len({p['id'] for p in pins}), len(hours))
        self.assertEqual(publication._source(publication._hour('2019-10-17T02:20:00Z'))['url'],
                         'https://data.gharchive.org/2019-10-17-2.json.gz')

    def test_one_pass_per_hour_and_earliest_witness(self):
        # Two different notebooks in one push, including a distinct non-head commit.
        other = dict(self.row, native_id='other.ipynb',
                     evidence=dict(self.row['evidence'], commit='c' * 40))
        early = dict(self.event, created_at='2019-10-17T12:21:00Z', id='499',
                     payload={'head': 'b' * 40, 'commits': [{'sha': 'c' * 40, 'distinct': True}]})
        rows = self.run_archive([self.event, early], [self.row, other])
        self.assertEqual(self.calls, [events._entry('2019-10-17-12')])
        self.assertEqual(self.drops, [])
        self.assertEqual([r['evidence']['event_match'] for r in rows], ['head', 'distinct'])
        for row in rows:
            proof = row['evidence']
            self.assertEqual(row['first_pub_date'], early['created_at'])
            self.assertEqual(proof['git_time'], '2019-10-17T12:20:00Z')
            self.assertEqual(proof['event_line'], 2)
            self.assertEqual(proof['event_line_sha256'], digest(canonical(early).encode()))
            self.assertEqual(proof['event_id'], '499')
        self.assertNotIn('event_id', self.row['evidence'])

    def test_negative_controls(self):
        bad = [
            dict(self.event, type='CreateEvent'),
            dict(self.event, public=False),
            dict(self.event, public=1),
            dict(self.event, repo={'name': 'someone/notes'}),
            dict(self.event, id=''),
            dict(self.event, created_at='2019-10-17T13:00:00Z'),
            dict(self.event, created_at='2019-10-17T12:25:05'),
            dict(self.event, payload={'head': 'c' * 40, 'before': 'b' * 40}),
            dict(self.event, payload={'commits': [{'sha': 'b' * 40, 'distinct': False}]}),
            dict(self.event, payload={'commits': [{'sha': 'b' * 39, 'message': 'b' * 40,
                                                   'distinct': True}]}),
        ]
        self.assertEqual(self.run_archive(bad), [])
        self.assertEqual(len(self.drops), 1)
        self.assertIn('no matching', self.drops[0]['reason'])
        self.assertEqual(self.drops[0]['native_id'], self.row['native_id'])
        earlier = dict(self.event, created_at='2019-10-17T12:19:59Z')
        self.assertEqual(self.run_archive([self.event, earlier]), [])
        self.assertIn('predates', self.drops[-1]['reason'])

    def test_cutoff_and_invalid_origin(self):
        row = dict(self.row, first_pub_date=CUTOFF)
        future = dict(self.event, created_at='2022-11-30T00:00:00Z')
        self.assertEqual(self.run_archive([future], [row]), [])
        self.assertEqual(self.run_archive([dict(self.event, created_at=CUTOFF)], [row])[0]
                         ['first_pub_date'], CUTOFF)
        with self.assertRaises(ValueError):
            self.run_archive([future], [dict(row, first_pub_date=future['created_at'])])
        with self.assertRaises(ValueError):
            self.run_archive([], [dict(row, evidence=dict(row['evidence'], commit='HEAD'))])

    def test_404_drops_but_access_failure_is_fatal(self):
        def failure(status):
            def fetch(src):
                raise HTTPError(src['url'], status, 'test', None, None)
            return list(publication.public_records([self.row], fetch, self.drops.append))
        self.assertEqual(failure(404), [])
        self.assertIn('404', self.drops[0]['reason'])
        with self.assertRaises(HTTPError):
            failure(403)

    def test_cached_event_identity_matches_discovery(self):
        data = gzip.compress(canonical(self.event).encode(), mtime=0)
        log = io.StringIO()

        def open_fixture(req, timeout):
            self.calls.append(req.full_url)
            reply = io.BytesIO(data)
            reply.headers = {'Content-Length': str(len(data))}
            reply.geturl = lambda: req.full_url
            return reply

        fetch = Fetch(self.root, log, opener=open_fixture)
        fetch(events._entry('2019-10-17-12'))
        original = list(publication.public_records([self.row], fetch, self.fail))
        cached = Fetch(self.root, io.StringIO(), offline=True)
        self.assertEqual(original, list(publication.public_records([self.row], cached, self.fail)))
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(json.loads(log.getvalue())['raw_sha256'], digest(data))


if __name__ == '__main__':
    unittest.main()
