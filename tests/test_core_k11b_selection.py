"""Regression checks for the archived K11b T4 selection used by CPU Actions."""
import json
import tempfile
import unittest
from pathlib import Path

from training.experiments.k11b import data, run


ORIGINAL = Path(__file__).parent / 'data' / 'k11b-20261211T181554482559Z' / 'selection.json'


class ArchivedSelection(unittest.TestCase):
    def test_14_original_selection_accepted(self):
        selection, digest = run.check_selection(ORIGINAL)
        self.assertEqual((selection['status'], selection['dim']), ('SELECTED', 192))
        self.assertEqual(selection['code_fingerprint'],
                         '55b44a90a64c3108f823039ccd98c6e93fdedf5fb8decdf6778947705ee8196e')
        self.assertEqual(selection['manifest_sha256'], data.MANIFEST_SHA)
        self.assertEqual(digest, run.K11B_SELECTION_SHA)
        self.assertEqual(digest, data.sha(data.jbytes(selection)))

        # A compact dispatch without a final newline must resolve to the same pin.
        with tempfile.TemporaryDirectory() as tmp:
            compact = Path(tmp) / 'selection.json'
            compact.write_text(json.dumps(selection, separators=(',', ':')), encoding='utf-8')
            self.assertEqual(run.check_selection(compact), (selection, digest))

    def test_15_tampered_selection_rejected(self):
        selection = data.load_json(ORIGINAL)
        # Change only a digest outside the shape and environment checks.
        selection['preflight_sha256'] = '0' * 64
        with tempfile.TemporaryDirectory() as tmp:
            changed = Path(tmp) / 'selection.json'
            data.write_json(changed, selection)
            with self.assertRaisesRegex(ValueError, 'selection receipt drift'):
                run.check_selection(changed)
