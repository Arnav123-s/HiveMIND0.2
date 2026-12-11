"""Stdlib tests for the K11 stop receipt; no model or training."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from training.experiments import core_k11_preflight as k11


class K11Preflight(unittest.TestCase):
    def test_untouched_base_and_synthetic(self):
        self.assertEqual(set(k11.verify_base_files()), set(k11.PINS))
        audit = k11.summarize_conflicts(k11.core_k1.windows())
        self.assertEqual(audit['unique_prefixes'], 768)
        self.assertEqual(audit['inconsistent_assignments'], 0)
        with patch.dict(k11.PINS, {'core_k1.py': '0' * 64}):
            with self.assertRaisesRegex(RuntimeError, 'differs from base'):
                k11.verify_base_files()

    def test_pinned_actual_prose_witness_and_unfiltered_batch(self):
        witness = k11.prose_witness()
        self.assertIn('NOT the v2 A/B', witness['role'])
        self.assertEqual(witness['first_one_byte_collision']['prefix_hex'], '20')
        self.assertEqual(witness['first_one_byte_collision']['offsets'], [1, 6])
        self.assertEqual(witness['first_one_byte_collision']['first_target'], 67)
        self.assertEqual(witness['first_one_byte_collision']['second_target'], 75)
        self.assertEqual(witness['all_windows']['inconsistent_assignments'], 6303)
        self.assertEqual(witness['all_windows']['inconsistent_by_prefix_length']['1'], 2552)
        self.assertEqual([r['inconsistent_assignments'] for r in witness['first_batch_diagnostics']], [42,43,42])

    def test_stopped_receipt_and_preset(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'fresh'
            report = k11.run(output)
            self.assertEqual(report['actual_training_updates'], 0)
            self.assertEqual(report['actual_scored_seeds'], 0)
            self.assertEqual(report['promotion'], 'UNASSESSED')
            self.assertFalse(report['gpu_profile_attempted'])
            source = json.loads((output / 'source-registration.json').read_text())
            self.assertFalse(source['training_authorized_by_preflight'])
            self.assertIsNone(source['serialized_source_sha256'])
            for name in ['A', 'B']:
                self.assertIsNone(source[name]['stream_sha256'])
            self.assertIsNone(source['D']['first_eligible_unused_shard_ids'])
            self.assertIsNone(source['selected_model_shape'])
            with (output / 'results-not-run.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([(r['seed'],r['arm']) for r in rows], [(str(s),a) for s,arms in [(101,'NRC'),(202,'RCN'),(303,'CNR')] for a in arms])
            self.assertTrue(all(r['status'] == 'NOT RUN' and not r['raw_half_life_steps'] and not r['peak_host_bytes'] and not r['charged_B_wall_s'] for r in rows))
            self.assertEqual((output / 'preset.json').read_bytes(), k11.PRESET.read_bytes())
            preset = json.loads((output / 'preset.json').read_text())
            self.assertEqual(preset['endpoint']['ordinary_plus_ticks'], list(range(385,401)))
            self.assertEqual(preset['endpoint']['pre_refresh'], '400-')
            self.assertEqual(preset['endpoint']['phase_15'], '399+')
            self.assertEqual(preset['bank']['extra_after_ordinary_B_ticks'], list(range(16,401,16)))
            self.assertEqual(preset['bank']['capacity_slots'], 4096)
            self.assertEqual(preset['gates']['memory']['whole_process_strict_upper_bytes'], 10_000_000_000)
            with self.assertRaises(FileExistsError):
                k11.run(output)


if __name__ == '__main__':
    unittest.main()
