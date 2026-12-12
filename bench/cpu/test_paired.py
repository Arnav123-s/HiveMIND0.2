"""Gate tests with fabricated measurements only. The full comparison uses paired.py."""
import hashlib
import math
import unittest
from unittest.mock import patch

import paired


def trials():
    return {k: [dict(block=i, prefill_ms=100, peak_rss_bytes=123,
                     decode_ms=[ms] * paired.STEPS, prefill_sha256="a" * 64,
                     tokens_sha256="b" * 64, logits_sha256="c" * 64)
                for i in range(6)] for k, ms in zip(paired.LABELS, (13, 11.5, 10))}


class Gates(unittest.TestCase):
    def test_faster_control_and_boundary(self):
        rows = trials()
        for r in rows["w16"]:
            r["prefill_ms"] = 105
        result = paired.timing_summary(rows)
        self.assertTrue(result["passed"])
        self.assertEqual(result["median_speedup_vs_faster"], 1.15)
        for r in rows["w4"]:
            r["decode_ms"] = [11] * paired.STEPS
        self.assertFalse(paired.timing_summary(rows)["checks"]["median_vs_faster"])

    def test_tail_prefill_and_traces_are_independent(self):
        rows = trials()
        # Nearest rank 365 out of 384. Keep all twenty slow calls.
        rows["w16"][0]["decode_ms"][:20] = [14] * 20
        rows["w16"][2]["tokens_sha256"] = "f" * 64
        for r in rows["w16"]:
            r["prefill_ms"] = 105.01
        self.assertEqual(paired.timing_summary(rows)["checks"],
                         dict(median_vs_faster=True, p95_vs_b=False, prefill_vs_b=False, traces=False))
        rows["w16"][0]["decode_ms"].pop()
        with self.assertRaises(ValueError):
            paired.timing_summary(rows)

    def test_scoring_requires_all_hashes_and_quality(self):
        nll = paired.P3B_BPB * 511 * paired.SHARD * math.log(2)
        rows = {k: [dict(offset=i, nll=nll, logits_sha256="0" * 64, peak_rss_bytes=123)
                    for i in range(0, paired.BLOCKS, paired.SHARD)] for k in paired.LABELS}
        # Matching the two controls alone is insufficient.
        self.assertFalse(paired.parity_summary(rows)["checks"]["scored_hashes"])
        with patch.object(paired, "P3B_DIGEST", hashlib.sha256(bytes(32 * 32)).hexdigest()):
            self.assertTrue(paired.parity_summary(rows)["passed"])
            rows["w16"][0]["logits_sha256"] = "1" * 64
            rows["w16"][1]["nll"] += 100
            self.assertEqual(paired.parity_summary(rows)["checks"],
                             dict(scored_hashes=False, quality=False))
            rows["b"].pop()
            with self.assertRaises(ValueError):
                paired.parity_summary(rows)


if __name__ == "__main__":
    unittest.main()
