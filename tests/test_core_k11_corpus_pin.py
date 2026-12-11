"""Offline data-registration tests; never import a model or trainer."""
import json
import struct
import unittest
from pathlib import Path

from training.experiments import core_k11_pin_corpus as pin


HERE = Path(pin.__file__).parent
MANIFEST_BYTES = (HERE / pin.MANIFEST_FILENAME).read_bytes()
MANIFEST = json.loads(MANIFEST_BYTES)
CERTIFICATE = json.loads((HERE / pin.CERTIFICATE_FILENAME).read_bytes())


class K11CorpusPin(unittest.TestCase):
    def test_manifest_chain_and_assignment(self):
        self.assertEqual(CERTIFICATE['manifest_sha256'], pin.sha256(MANIFEST_BYTES))
        self.assertEqual(MANIFEST['corpus']['revision'], pin.REVISION)
        self.assertEqual(MANIFEST['corpus']['archive']['sha256'], pin.ARCHIVE_SHA256)
        members = MANIFEST['shards_in_upstream_manifest_order']
        self.assertEqual(len(members), 18)
        self.assertEqual(len({m['shard_id'] for m in members}), 18)
        self.assertEqual([m['document_manifest_index'] for m in members], list(range(18)))
        eligible = [m for m in members if m['structurally_eligible']]
        roles = MANIFEST['roles']
        self.assertEqual([roles[r]['shard_id'] for r in 'ABD'], [m['shard_id'] for m in eligible[:3]])
        self.assertEqual(MANIFEST['AB_source']['midpoint'], 466292)
        self.assertEqual(roles['A']['combined_AB_range'], [0, 466292])
        self.assertEqual(roles['B']['combined_AB_range'], [466292, 932584])
        self.assertIsNone(roles['D']['combined_AB_range'])
        self.assertFalse(MANIFEST['excluded_unused_AB_suffix']['eligible_for_D'])
        for cmp in CERTIFICATE['source_level_pairwise_checks']:
            self.assertTrue(cmp['distinct_full_document_bytes'])
            self.assertTrue(cmp['distinct_full_document_sha256'])
            self.assertTrue(cmp['distinct_shard_document_ids'])
            self.assertEqual(cmp['source_byte_occurrence_intersection'], 0)
        self.assertEqual(CERTIFICATE['training_updates'], 0)

    def test_all_panel_contexts_outside_training(self):
        layout = CERTIFICATE['reference_old_v2_context_and_panel_audit']['roles']
        for role, r in MANIFEST['roles'].items():
            n = r['stream_bytes']; cut = pin.train_cut(n)
            self.assertEqual(layout[role]['panel_spans'], pin.panel_spans(n))
            spans = layout[role]['panel_spans']
            self.assertEqual(len(spans), 32)
            self.assertEqual(sum(s['target_range'][1]-s['target_range'][0] for s in spans), 32768)
            prev = cut
            for s in spans:
                start, stop = s['footprint']
                self.assertGreaterEqual(start, prev)
                self.assertGreaterEqual(start, cut)
                self.assertEqual(s['context_range'], [start, start + 8])
                self.assertEqual(s['target_range'], [start + 8, stop])
                self.assertLessEqual(stop, n)
                prev = stop
            self.assertEqual(layout[role]['train_panel_context_and_target_byte_occurrence_overlap'], 0)
        with self.assertRaisesRegex(ValueError, 'insufficient'):
            pin.panel_spans(1024)

    def test_exact_d_payload_view(self):
        a, b, d = b'abcdeabc', b'uvwxyz', b'abcXXXuvwZZZabc111222333444'
        eligible, rec = pin.background_eligibility(a, b, d, context=2)
        ab = {s[i:i+3] for s in (a, b) for i in range(len(s)-2)}
        expected = [i for i in range(pin.train_cut(len(d))-2) if d[i:i+3] not in ab]
        self.assertEqual(eligible, expected)
        self.assertGreater(rec['D_excluded_occurrences_exact_duplicate'], 0)
        self.assertEqual(rec['D_eligible_distinct_payloads_shared_with_A_or_B'], 0)
        self.assertEqual(rec['D_eligible_offset_tape']['sha256'], pin.sha256(b''.join(struct.pack('<Q', i) for i in expected)))
        self.assertEqual(rec['D_eligible_payload_tape']['sha256'], pin.sha256(b''.join(d[i:i+3] for i in expected)))
        p = CERTIFICATE['reference_old_v2_D_payload_nonduplication']
        self.assertEqual(p['D_raw_train_candidate_occurrences'], 588886)
        self.assertEqual(p['D_eligible_occurrences'], 302371)
        self.assertEqual(p['D_excluded_occurrences_exact_duplicate'], 286515)
        self.assertEqual(p['D_eligible_distinct_payloads_shared_with_A_or_B'], 0)
        self.assertGreater(p['A_B_shared_distinct_payloads'], 0)
        self.assertFalse(p['raw_shard_modified'])
        self.assertFalse(p['training_or_sampling_run'])

    def test_bad_download_fails_closed(self):
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            pin.source_receipt(pin.ARCHIVE_PATH, b'not the pinned archive', pin.ARCHIVE_SHA256, pin.ARCHIVE_GIT_BLOB)
        with self.assertRaisesRegex(ValueError, 'Git blob mismatch'):
            pin.source_receipt(pin.ARCHIVE_PATH, b'x', pin.sha256(b'x'), '0'*40)


if __name__ == '__main__':
    unittest.main()
