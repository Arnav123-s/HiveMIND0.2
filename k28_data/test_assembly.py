"""Split arithmetic, provenance gates, exclusion closure and transport failures."""
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import random
import unittest
from unittest.mock import patch

from . import assembly as a, common as c, preflight, packet
from .__main__ import catalog


class AssemblyTests(unittest.TestCase):
    def setUp(self):
        self.rows = list(preflight.controls())
        self.policy = c.read(c.HERE/'policy.json')
        self.sources = {'test': {'published_before': c.CUTOFF}}
        self.drops = []
        self.limits = a.Limits(families=1, min_document=48, min_quarter=48)

    def units(self):
        return a.units(self.rows, self.policy, self.sources, self.drops.append, self.limits)

    def test_catalog_and_policy(self):
        self.assertEqual(set(self.policy['auxiliary']), set(c.AUX))
        self.assertTrue(all(not refs for refs in self.policy['auxiliary'].values()))
        pins = catalog()
        self.assertEqual(len(pins['wiki']), 15)
        self.assertEqual(len(pins['encoder']['revision']), 40)
        self.assertTrue(pins['publication'])
        for src in pins['publication']:
            self.assertIn(src['revision'] + '.json.gz', src['url'])
            self.assertLessEqual(c.stamp(src['published_before']), c.stamp(c.CUTOFF))

    def test_whole_docs_bottom_up(self):
        docs, _ = self.units()
        first = a.select(docs, self.limits)
        second = a.select(list(reversed(docs)), self.limits)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 24)
        self.assertEqual(sum(d['byte_len'] for d in first), 8 * 192)
        self.assertTrue(all(d in docs for d in first))
        with self.assertRaisesRegex(ValueError, 'independent families'):
            a.select(first)
        with self.assertRaisesRegex(ValueError, 'share floor'):
            a.validate_split(first)

    def test_real_floors_and_negative_mutations(self):
        # Actual production sizes, with raw memory shared among structural fixtures.
        base = {lang: (b'X' * (32769 * w)) for lang, w in c.WEIGHTS.items()}
        docs = [dict(share=s, lang=l, source_family=f'{s}/{l}/{n}', doc_id=f'{s}/{l}/{n}',
                     raw=base[l], doc_sha256=c.digest(base[l]), byte_len=len(base[l]))
                for s, l in c.CELLS for n in range(30)]
        counts = a.validate_split(a.select(docs))
        self.assertTrue(all(d['families'] == 30 and d['shortest'] > 32768 for d in counts))
        self.assertEqual(set(d['bytes'] for d in counts), {983070, 1966140})
        for edit in [dict(source_family=docs[1]['source_family']), dict(byte_len=32768),
                     dict(doc_sha256='0'*64)]:
            with self.assertRaises(ValueError):
                a.validate_split([dict(docs[0], **edit)] + docs[1:])

    def test_integer_solver_including_even_english_projection(self):
        docs, _ = self.units()
        # Force 1:2:1 byte totals with 1+2 records in some coordinates.
        row = next(d for d in docs if d['share']=='essays' and d['lang']=='es')
        docs = [d for d in docs if not (d['share']=='essays' and d['lang']=='es')]
        raw = row['raw']*2
        docs.append(dict(row, raw=raw, byte_len=96, doc_sha256=c.digest(raw)))
        selected = a.select(docs, self.limits)
        self.assertEqual(sum(d['byte_len'] for d in selected), 8*4*96)
        with self.assertRaises(ValueError):
            a.select(docs[:-1] + [dict(docs[-1], byte_len=97)], self.limits)

    def test_reconstruct_across_checkpoints(self):
        rng = random.Random(72)
        options = [dict(i=i, byte_len=rng.randrange(20, 400)) for i in range(130)]
        for want in (sum(d['byte_len'] for d in options[::2]),
                     sum(d['byte_len'] for d in options), 0):
            got = a.reconstruct([], options, want)
            self.assertEqual(sum(d['byte_len'] for d in got), want)
            self.assertEqual(len(got), len({d['i'] for d in got}))

    def test_aliases_and_transitive_exclusion(self):
        A, B, C, D = [self.rows[i] for i in (1, 6, 47, 100)]
        A['family_keys'] += ['author:ONE']
        B['family_keys'] += ['author:one', 'work:夏']
        C['family_keys'] += ['work:夏', 'edition:1999']
        D['family_keys'] += ['translator:10']
        self.policy['family_links'] = [['edition:1999', 'translator:10']]
        docs, _ = self.units()
        keys = {d['members'][0]['native_id']: d['source_family'] for d in docs}
        self.assertEqual(len({keys[x['native_id']] for x in (A,B,C,D)}), 1)
        self.policy['excluded_keys'] = ['work:夏']
        self.assertEqual(len(self.units()[0]), len(self.rows)-4)

    def test_duplicate_forms_and_publication_validation(self):
        self.rows[0]['raw'] = self.rows[1]['raw'].upper()
        docs, _ = self.units()
        self.assertEqual(len({r['source_family'] for r in docs}), len(docs)-1)
        for instant in ('2022-11-30T00:00:00Z', '2022-11-29', '2022-11-10T00:00:00+01:00', None):
            self.rows[0]['first_pub_date'] = instant
            with self.assertRaises(ValueError):
                self.units()
        self.rows[0]['first_pub_date'] = c.CUTOFF
        self.rows[0]['evidence'] = {}
        with self.assertRaisesRegex(ValueError, 'no evidence'):
            self.units()

    def test_only_explicit_collection(self):
        self.rows = self.rows[:2]
        for d in self.rows:
            d.update(raw=('漢'*8).encode(), family_keys=['creator:1'])
        self.assertFalse(self.units()[0])
        for d in self.rows:
            d['collection_key'] = 'creator:1'
        doc, = self.units()[0]
        self.assertEqual(doc['raw'], ('漢'*16).encode())
        self.assertEqual([m['begin'] for m in doc['members']], [0,24])

    def test_missing_auxiliary_is_fatal(self):
        self.policy['auxiliary']['lexicons'] = [['absent', 'x']]
        with self.assertRaisesRegex(ValueError, 'unfetched auxiliary'):
            self.units()

    def test_quarantine_entire_family(self):
        docs, _ = self.units()
        train = a.select(docs, self.limits)
        available = [r for r in docs if r not in train]
        bad = a.select(available, self.limits)[0]
        linked = next(r for r in available if a.cell(r)==a.cell(bad) and r!=bad)
        linked['source_family'] = bad['source_family']
        witness = dict(query=bad['doc_id'], target=train[0]['doc_id'], kind='raw32')
        with TemporaryDirectory() as temp, patch.object(packet.lexical, 'build'), \
                patch.object(packet.lexical, 'scan', side_effect=[[witness], []]), \
                patch.object(packet.semantic, 'build'), patch.object(packet.semantic, 'select'), \
                patch.object(packet.semantic, 'scan_index', return_value=[]):
            _, dev = packet.allocate(Path(temp), docs, [], None, self.drops.append, self.limits)
            self.assertFalse(bad in dev or linked in dev)
            self.assertEqual(c.read(Path(temp)/'overlap.json')['attempts'], 2)
            self.assertEqual(len([r for r in self.drops if r['reason']=='quarantined component']), 2)


class TransportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cache = Path(temp.name)
        self.src = c.read(c.HERE/'wiki.json')[0]
        self.body = b'integrity control'
        self.src['sha256'] = c.digest(self.body)

    def opener(self, req, timeout):
        stream = BytesIO(self.body)
        stream.headers = {'Content-Length': str(len(self.body))}
        stream.geturl = lambda: req.full_url
        return stream

    def test_digest_and_replay(self):
        one, two = StringIO(), StringIO()
        path = c.Fetch(self.cache, one, opener=self.opener)(self.src)
        replay = c.Fetch(self.cache, two, offline=True)
        self.assertEqual(replay(self.src), path)
        self.assertEqual(one.getvalue(), two.getvalue())
        path.write_bytes(b'different')
        with self.assertRaisesRegex(ValueError, 'cache corrupt'):
            replay(self.src)

    def test_pin_and_time(self):
        for patch_ in (dict(url='https://example.org/main/x'), dict(revision=''),
                       dict(license=''), dict(published_before='2023-01-01T00:00:00Z')):
            with self.assertRaises(ValueError):
                c.check_source(dict(self.src, **patch_))
        with self.assertRaisesRegex(ValueError, 'sha256 mismatch'):
            c.Fetch(self.cache, StringIO(), opener=self.opener)(dict(self.src, sha256='0'*64))
        with self.assertRaisesRegex(ValueError, 'no cached archive'):
            c.Fetch(self.cache, StringIO(), offline=True)(self.src)
