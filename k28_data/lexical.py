"""Lossless lexical search on the two byte streams. No network or model required.

Files are little-endian. The document table binds both concatenated blobs to
document boundaries and hashes. Each end array has one uint32 exclusive end
per document. Window intervals are absolute [start, end) bytes in folded.bin.
The three derived inverted files are built and read by lexical.cpp. Treat the
index as a local build artifact and verify the packet hashes before reusing it.
"""
from functools import lru_cache
from hashlib import file_digest, sha256
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
from typing import Iterator
import unicodedata


def fold(text: str) -> str:
    """Compatibility normalization, Unicode case folding and whitespace folding."""
    canonical = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(unicodedata.normalize("NFKC", canonical).split())


def _intervals(data: bytes) -> Iterator[tuple[int, int]]:
    """Snap nominal starts *forward* and ends *back* to UTF-8 boundaries.

    Include the last partial stride and a right-aligned full tail when distinct.
    Never drift by accumulating 1-3 byte roundings, including within CJK runs.
    """
    def start(pos):
        while pos < len(data) and 128 <= data[pos] < 192:
            pos += 1
        return pos

    if len(data) <= 512:
        yield 0, len(data)
        return
    tail = start(len(data) - 512)
    for nominal in range(0, len(data), 64):
        a = start(nominal)
        if a >= tail:
            yield tail, len(data)
            if a != tail:
                yield a, len(data)
            return
        b = a + 512
        while 128 <= data[b] < 192:
            b -= 1
        yield a, b


def windows(text: str) -> Iterator[str]:
    """Return Unicode strings in document order. Call fold first for NFKC views."""
    data = text.encode("utf-8")
    for a, b in _intervals(data):
        yield data[a:b].decode("utf-8")


@lru_cache(maxsize=1)
def _compiler():
    # Never load a binary supplied by the pool or a downloaded document.
    temp = TemporaryDirectory(prefix="k28-lexical-")
    binary = Path(temp.name) / "search"
    subprocess.run(["g++", "-O3", "-std=c++17", "-Wall", "-Wextra",
                    str(Path(__file__).with_suffix(".cpp")), "-o", str(binary)], check=True)
    return binary, temp


def _write(root, docs):
    if not docs:
        raise ValueError("empty lexical inventory")
    root.mkdir(parents=True, exist_ok=True)
    ids = sorted(docs)
    with ((root / "raw.bin").open("wb") as raw,
          (root / "folded.bin").open("wb") as norm,
          (root / "raw.end").open("wb") as rend,
          (root / "folded.end").open("wb") as nend,
          (root / "windows.bin").open("wb") as spans,
          (root / "windows.end").open("wb") as wend,
          (root / "documents.jsonl").open("w", encoding="utf-8", newline="\n") as table):
        for key in ids:
            buf = docs[key]
            view = fold(buf.decode("utf-8")).encode("utf-8")
            if max(raw.tell() + len(buf), norm.tell() + len(view)) >= 2**32:
                raise ValueError("split the lexical pool into sub-4 GiB shards before indexing")
            row = dict(doc_id=key, raw_offset=raw.tell(), folded_offset=norm.tell(),
                       byte_len=len(buf), folded_byte_len=len(view),
                       doc_sha256=sha256(buf).hexdigest(), folded_sha256=sha256(view).hexdigest())
            table.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
            base = norm.tell()
            for a, b in _intervals(view):
                spans.write(struct.pack("<II", base + a, base + b))
            raw.write(buf)
            norm.write(view)
            rend.write(struct.pack("<I", raw.tell()))
            nend.write(struct.pack("<I", norm.tell()))
            wend.write(struct.pack("<I", spans.tell() // 8))
    return ids


def _inventory(root):
    def digest(path):
        with path.open("rb") as source:
            return file_digest(source, "sha256").hexdigest()

    names = ["documents.jsonl", "raw.bin", "raw.end", "folded.bin", "folded.end",
             "windows.bin", "windows.end", "grams.minimum"]
    names.extend(f"{view}.{field}" for view in ("raw", "folded", "grams")
                 for field in ("offsets", "posts"))
    return dict(format_version=1, byte_order="little", unicode=unicodedata.unidata_version,
                fold="NFKC, casefold, NFKC, split/join single ASCII space",
                exact_bytes=[32, 128], forms=["raw", "folded"], gram_unit="Unicode codepoint",
                gram_width=5, min_jaccard=0.5, window_bytes=512, stride_bytes=64,
                rounding="starts forward, ends back, include right-aligned and stride tails",
                short_grams="whole string singleton if fewer than five codepoints",
                files_sha256={name: digest(root / name) for name in names})


def build(root: Path, docs: dict[str, bytes]):
    root = Path(root)
    _write(root, docs)
    subprocess.run([_compiler()[0], "build", root], check=True)
    (root / "index.json").write_text(json.dumps(_inventory(root), sort_keys=True, indent=2)
                                     + "\n", encoding="utf-8")


def scan(root: Path, queries: dict[str, bytes]) -> Iterator[dict]:
    """Emit one verified witness per (query, target, kind) positive triple."""
    if not queries:
        return
    root = Path(root)
    if json.loads((root / "index.json").read_bytes()) != _inventory(root):
        raise ValueError("lexical index digest or Unicode version mismatch")
    with (root / "documents.jsonl").open(encoding="utf-8") as f:
        targets = [json.loads(line)["doc_id"] for line in f]
    with TemporaryDirectory(prefix="k28-queries-") as tmp:
        ids = _write(Path(tmp), queries)
        # Buffer to disk so a failed helper can never emit a partial clean result.
        with (Path(tmp) / "hits").open("w+b") as output:
            subprocess.run([_compiler()[0], "scan", root, tmp], stdout=output, check=True)
            output.seek(0)
            for line in output:
                q, t, kind, a, b, shared, union = line.decode("ascii").split()
                row = dict(query=ids[int(q)], target=targets[int(t)], kind=kind,
                           query_offset=int(a), target_offset=int(b))
                if kind == "jaccard":
                    row.update(intersection=int(shared), union=int(union),
                               score=int(shared) / int(union))
                yield row
