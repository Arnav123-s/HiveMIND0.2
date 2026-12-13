"""CPU-only conformance examples. None of these fixtures are corpus inputs."""
import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest

from k28_data import lexical


def reference(text):
    result = []
    for s in lexical.windows(lexical.fold(text.decode())):
        result.append({s[i:i+5] for i in range(len(s)-4)} or {s})
    return result


def brute(targets, queries):
    out = set()
    target_grams = {key: reference(data) for key, data in targets.items()}
    for q, a in queries.items():
        for label, normalize in [("raw", lambda s: s),
                                 ("fold", lambda s: lexical.fold(s.decode()).encode())]:
            x = normalize(a)
            for length in [32, 128]:
                runs = {x[i:i+length] for i in range(len(x)-length+1)}
                for t, b in targets.items():
                    y = normalize(b)
                    if any(y[i:i+length] in runs for i in range(len(y)-length+1)):
                        out.add((q, t, label + str(length)))
        grams = reference(a)
        for t, sets in target_grams.items():
            if any(2*len(s & u) >= len(s | u) for s in grams for u in sets):
                out.add((q, t, "jaccard"))
    return out


class LexicalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def match(self, targets, queries):
        lexical.build(self.root, targets)
        rows = list(lexical.scan(self.root, queries))
        result = {(r["query"], r["target"], r["kind"]) for r in rows}
        self.assertEqual(len(rows), len(result))
        self.assertEqual(result, brute(targets, queries))
        for r in rows:
            if r["kind"] == "jaccard":
                self.assertGreaterEqual(r["score"], .50)
                continue
            a = queries[r["query"]]
            b = targets[r["target"]]
            if r["kind"].startswith("fold"):
                a, b = [lexical.fold(s.decode()).encode() for s in (a, b)]
            x, y = r["query_offset"], r["target_offset"]
            n = 32 if r["kind"].endswith("32") else 128
            self.assertEqual(a[x:x+n], b[y:y+n])
            self.assertEqual(len(a[x:x+n]), n)
        return result

    def test_normalization_and_cjk_windows(self):
        self.assertEqual(lexical.fold(" ＡＢ\t\r\nStraße  e\u0301 "), "ab strasse é")
        self.assertEqual(list(lexical.windows("太短")), ["太短"])
        ascii_text = "a"*511 + "b" + "c"*63
        self.assertEqual(list(lexical.windows(ascii_text)),
                         [ascii_text[:512], ascii_text[63:], ascii_text[64:]])
        s = "".join(chr(0x5000+i) for i in range(420))
        segs = list(lexical.windows(s))
        self.assertEqual(segs[0], s[:170])
        self.assertEqual(segs[1], s[22:192])
        self.assertEqual(segs[3], s[64:234])  # No accumulated drift.
        self.assertTrue(segs[-1].endswith(s[-1]))
        self.assertTrue(all(len(seg.encode()) <= 512 for seg in segs))
        self.assertEqual(set("".join(segs)), set(s))

    def test_exact_all_alignments_and_bounds(self):
        body = bytes(range(33, 120))*2
        targets = {f"t{j}": b"!"*j + body[:128] + b"!" for j in range(9)}
        queries = {f"q{n}": b"?"*(n%7) + body[:n] + b"?" for n in (31, 32, 127, 128)}
        result = self.match(targets, queries)
        for target in targets:
            self.assertNotIn(("q31", target, "raw32"), result)
            self.assertIn(("q32", target, "raw32"), result)
            self.assertNotIn(("q127", target, "raw128"), result)
            self.assertIn(("q128", target, "raw128"), result)

    def test_bytes_inside_codepoints_and_document_edges(self):
        targets = {"a": b"x"*16, "b": b"y"*16, "c": "Á".encode()+b"k"*31}
        queries = {"q": b"x"*16+b"y"*16, "r": "ā".encode()+b"k"*31}
        result = self.match(targets, queries)
        self.assertIn(("r", "c", "raw32"), result)
        self.assertFalse(any(q=="q" and k.endswith("32") for q, _, k in result))

    def test_threshold_short_and_fold_only(self):
        rows = self.match({"a":b"abcde", "s":"動物".encode(), "f":("abc def "*22).encode()},
                          {"q":b"abcdef", "n":b"abcdefg", "z":"動物".encode(),
                           "f":("ＡＢＣ\t\n DEF "*22).encode()})
        self.assertIn(("q", "a", "jaccard"), rows)  # exactly one of two grams
        self.assertNotIn(("n", "a", "jaccard"), rows)
        self.assertIn(("z", "s", "jaccard"), rows)
        self.assertIn(("f", "f", "fold128"), rows)
        self.assertNotIn(("f", "f", "raw32"), rows)

    def test_inverted_index_vs_all_pairs(self):
        rng = random.Random(71)

        def sample(n):
            return "".join(rng.choices("abcde ñá¿中罕𠮷XYZ\n", k=n))

        targets, queries = {}, {}
        for i in range(10):
            s = sample(620+i)
            targets[str(i)] = s.encode()
            # One edit in 23 characters. No guaranteed common 128B substring.
            edited = "".join("§" if j%23 == 0 else c for j, c in enumerate(s))
            queries[str(i)] = (sample(3)+edited).encode()
        targets["end"] = (sample(700) + "文"*180).encode()
        queries["end"] = (sample(130) + "文"*180).encode()
        queries["control"] = sample(100).encode()
        result = self.match(targets, queries)
        self.assertTrue(all((k,k,"jaccard") in result for k in targets))
        self.assertFalse(any(q=="control" for q, _, _ in result))

    def test_persistent_hashes_and_determinism(self):
        docs = {"x": "電影\t美術".encode(), "y": b"  sample  "}
        lexical.build(self.root, docs)
        before = {p.name:p.read_bytes() for p in self.root.iterdir()}
        lexical.build(self.root, dict(reversed(list(docs.items()))))
        self.assertEqual(before, {p.name:p.read_bytes() for p in self.root.iterdir()})
        for line in before["documents.jsonl"].splitlines():
            row = json.loads(line)
            original = docs[row["doc_id"]]
            self.assertEqual(row["doc_sha256"], hashlib.sha256(original).hexdigest())
            folded = lexical.fold(original.decode()).encode()
            self.assertEqual(row["folded_sha256"], hashlib.sha256(folded).hexdigest())
        self.assertEqual(list(lexical.scan(self.root, {})), [])
        (self.root / "folded.posts").write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "digest"):
            list(lexical.scan(self.root, docs))
        with self.assertRaises(UnicodeDecodeError):
            lexical.build(self.root, {"bad": b"\xff"})


if __name__ == "__main__":
    unittest.main()
