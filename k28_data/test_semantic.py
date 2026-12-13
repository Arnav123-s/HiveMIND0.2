"""The real-model tests require the pinned offline cache, never a stand-in."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import semantic
from .lexical import fold, windows


class RangeJoinTests(unittest.TestCase):
    def test_boundary_and_no_top_k(self):
        q = np.array([[1, 0, 0, 0, 0]], dtype=float)
        boundary = np.array([[17, 10, 3, 1, 1]], dtype=float) / 20.
        below = boundary.copy()
        below[0, 0] -= 0.000001
        below /= np.linalg.norm(below)
        t = np.vstack([q] * 100 + [boundary, below])
        hits = list(semantic._hits(q, t))
        self.assertEqual(len(hits), 101)
        self.assertEqual(hits[-1][:2], (0, 100))
        self.assertAlmostEqual(hits[-1][2], .85, places=14)

    def test_cache_corruption_never_triggers_substitution(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / semantic.SHA256
            path.mkdir()
            (path / "model.tgz").write_bytes(b"corruption")
            with patch("urllib.request.urlopen", side_effect=AssertionError("network")):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    semantic.model(Path(temp))

    def test_missing_cache_offline(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, K28_MODEL_CACHE=temp):
            with patch("urllib.request.urlopen", side_effect=AssertionError("network")):
                with self.assertRaises(FileNotFoundError):
                    semantic.offline_model()


@unittest.skipUnless(os.environ.get("K28_MODEL_CACHE"), "requires pinned model cache")
class RealModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch("urllib.request.urlopen", side_effect=AssertionError("network")):
            cls.model = semantic.offline_model()

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_cross_language_and_negative(self):
        semantic.build(self.root, {"en": b"The cat is sleeping on the sofa."}, self.model)
        queries = {
            "es": "El gato está durmiendo en el sofá.".encode(),
            "zh": "猫正在沙发上睡觉。".encode(),
            "unrelated": b"Do you sell blue hats?",
        }
        hits = list(semantic.scan(self.root, queries, self.model))
        self.assertEqual([d["query"] for d in hits], ["es", "zh"])
        for hit in hits:
            self.assertGreaterEqual(hit["score"], .85)
            self.assertEqual((hit["target"], hit["kind"], hit["count"]), ("en", "cosine", 4))

    def test_every_passage_tail_and_deterministic_selection(self):
        raw = "上星期的会议已经结束。".encode() * 32 + b" The bus arrived late."
        one, two = self.root / "one", self.root / "two"
        doc = {"z": raw}
        semantic.build(one, doc, self.model)
        other = {"a": b"Conifers grow well in cold weather."}
        semantic.build(two, other, self.model)
        meta, mat = semantic._load(one)
        spans = list(windows(fold(raw.decode())))
        self.assertEqual(mat.shape, (len(spans) + 1, 384))
        np.testing.assert_array_equal(mat[-1], self.model.encode(spans[-1]))
        self.assertEqual(meta["documents"][0]["doc_id"], "z")
        joined, direct = self.root / "joined", self.root / "direct"
        semantic.select(joined, [one, two], {"a", "z"})
        self.model._cached_chunk.cache_clear()
        semantic.build(direct, {**doc, **other}, self.model)
        for name in ("vectors.f32", "index.json"):
            self.assertEqual((direct / name).read_bytes(), (joined / name).read_bytes())
        with self.assertRaises(ValueError):
            semantic.select(self.root / "invalid", [one, two], {"absent"})

    def test_long_document_includes_last_tokens(self):
        prefix = "The horse ran across the field. " * 30
        a = self.model.encode(prefix + "A traveller crossed the bridge.")
        b = self.model.encode(prefix + "A train stopped at the station.")
        self.assertFalse(np.array_equal(a, b))

    def test_refuse_wrong_model_and_modified_vectors(self):
        semantic.build(self.root, {"en": b"This sentence can be tested."}, self.model)
        meta = self.root / "index.json"
        index = json.loads(meta.read_text())
        index["encoder"]["revision"] = "0" * 40
        meta.write_text(json.dumps(index))
        with self.assertRaisesRegex(ValueError, "model"):
            semantic._load(self.root)
        index["encoder"]["revision"] = semantic.REVISION
        meta.write_text(json.dumps(index))
        (self.root / "vectors.f32").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "corrupt"):
            semantic._load(self.root)


if __name__ == "__main__":
    unittest.main()
