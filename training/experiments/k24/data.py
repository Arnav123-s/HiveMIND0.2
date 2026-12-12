"""K24 raw streams. Verify the K14 Gutenberg fixture before exposing either book."""

from hashlib import sha1, sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from ..train import SequentialBatches


MANIFEST = Path(__file__).with_name("core_k11_corpus_manifest.json")
MANIFEST_SHA = "dd2fdfc4775366a6f7d9cea56849091088f2c2961c2a7bac6a8fbb51843a120a"
ARCHIVE_SHA = "2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611"
# K14 source indices 0 and 2. K11's original role B was Persuasion.
EMMA = "gutenberg/austen-emma.txt"
KJV = "gutenberg/bible-kjv.txt"
STREAM_SHA = {
    EMMA: "ccfff2f02af21b1029087ebe8c89fa2daed104e4e2045e56184687f27667abc4",
    KJV: "0a631f33d920e9082cc1bb5d04580adce9ebef0a2becb04d9c2a36e2e277ad68",
}
TRAIN_END, STREAM_END = 408_005, 466_292
PILOT_START = 320_000
ROWS, CONTEXT, BATCH = 64, 512, 2


def load_books(archive) -> tuple[bytes, bytes]:
    """Verify the original manifest, ZIP, every document and both selected prefixes."""
    manifest = MANIFEST.read_bytes()
    if sha256(manifest).hexdigest() != MANIFEST_SHA:
        raise ValueError("K11 manifest mismatch")
    pins = json.loads(manifest)
    source = pins["corpus"]["archive"]
    with Path(archive).open("rb") as file:
        raw = file.read(source["bytes"] + 1)
    if (len(raw) != source["bytes"]
            or sha256(raw).hexdigest() != ARCHIVE_SHA
            or sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != source["git_blob_sha1"]):
        raise ValueError("Gutenberg archive mismatch")

    books = {}
    with ZipFile(BytesIO(raw)) as corpus:
        names = corpus.namelist()
        shards = pins["shards_in_upstream_manifest_order"]
        if (len(set(names)) != len(names)
                or [n for n in names if n.endswith(".txt")] != [s["shard_id"] for s in shards]):
            raise ValueError("Gutenberg member order mismatch")
        readme = pins["corpus"]["upstream_readme"]
        if sha256(corpus.read(readme["member"])).hexdigest() != readme["sha256"]:
            raise ValueError("Gutenberg README mismatch")
        for shard in shards:
            name = shard["shard_id"]
            doc = corpus.read(name)
            if (len(doc) != shard["bytes"] or sha256(doc).hexdigest() != shard["sha256"]
                    or f"{corpus.getinfo(name).CRC:08x}" != shard["zip_crc32_hex"]):
                raise ValueError(f"Gutenberg member mismatch {name}")
            if name in STREAM_SHA:
                doc.decode("utf-8", errors="strict")
                stream = doc[:STREAM_END]
                if len(stream) != STREAM_END or sha256(stream).hexdigest() != STREAM_SHA[name]:
                    raise ValueError(f"K24 stream mismatch {name}")
                books[name] = stream
    return books[EMMA], books[KJV]


def panels(books, *, pilot: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """64 disjoint 513-byte rows per book, including each row's cold start."""
    if type(pilot) is not bool or len(books) != 2:
        raise ValueError("expected a pilot flag and both books")
    start, limit = (PILOT_START, TRAIN_END) if pilot else (TRAIN_END, STREAM_END)
    stop = start + ROWS * (CONTEXT + 1)

    def panel(stream):
        if stop > min(len(stream), limit):
            raise ValueError("panel would cross split or book boundary")
        raw = np.frombuffer(stream, dtype=np.uint8, offset=start, count=stop - start)
        return torch.from_numpy(raw.astype(np.int64)).reshape(ROWS, CONTEXT + 1)

    return panel(books[0]), panel(books[1])


def batches(stream, start, steps):
    """Yield the stock consecutive overlapping rows without any wrap or panel access."""
    if type(start) is not int or type(steps) is not int or start < 0 or steps <= 0:
        raise ValueError("invalid batch range")
    end = start + steps * BATCH * CONTEXT + 1  # include the final target byte
    if end > min(len(stream), PILOT_START):
        raise ValueError("training would cross panel or book boundary")
    source = SequentialBatches(np.frombuffer(stream, dtype=np.uint8, count=end),
                               end=end, batch=BATCH, ctx=CONTEXT, start=start)
    for _ in range(steps):
        rows = source.next()
        if source.passes:
            raise ValueError("training wrapped")
        yield rows
