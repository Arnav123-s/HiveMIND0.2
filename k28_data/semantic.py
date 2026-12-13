"""Pinned CPU sentence encoder, dense document + passage index and exact range join.

The data-only archive's NOTICE and model-manifest.json identify the upstream
revision. Verify the archive *and* both members. No npm installation, network
inference, generic model resolver, pickle or remote code is involved.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
from itertools import batched
from pathlib import Path

import numpy as np

from .lexical import fold, windows

URL = ("https://registry.npmjs.org/@lemoncat7/dsh-partner-attention-model/"
       "-/dsh-partner-attention-model-1.0.0.tgz")
SHA256 = "694d2e60e8bc65eb280816cd2bc73b2b5844dd1ebdb9009c9ca528528ce1b300"
MODEL_ID = "Xenova/paraphrase-multilingual-MiniLM-L12-v2"
REVISION = "2c4055b12046f11709e9df2c122e59ffbdc2f900"
FILES = {
    "model.onnx": "66fc00f5f29afcaff34092e1bdd20008ca3918265a82fb9695a551e510cc4ebc",
    "tokenizer.json": "b60b6b43406a48bf3638526314f3d232d97058bc93472ff2de930d43686fa441",
}
DIM, THRESHOLD = 384, 0.85
PIN = {
    "model_id": MODEL_ID, "revision": REVISION, "license": "Apache-2.0",
    "url": URL, "archive_sha256": SHA256, "files_sha256": FILES,
    "release": "@lemoncat7/dsh-partner-attention-model@1.0.0",
    "upstream": f"https://huggingface.co/{MODEL_ID}/tree/{REVISION}",
    "provider": "CPUExecutionProvider", "batch": 1, "dimensions": DIM,
    "pooling": "token mean / 126-token chunks weighted by content length / L2",
    "rows": "whole folded doc followed by each folded 512B/64B window in order",
    "format": "little-endian float32, row-major",
}


def _sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _download(cache: Path) -> None:
    # Publish an immutable cache entry only after a successful hash check.
    with tempfile.TemporaryDirectory(dir=cache) as stage:
        tmp = Path(stage)
        with urllib.request.urlopen(URL, timeout=180) as response, (tmp / "model.tgz").open("wb") as f:
            shutil.copyfileobj(response, f)
        if _sha(tmp / "model.tgz") != SHA256:
            raise ValueError("encoder archive SHA-256 mismatch")
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        (tmp / "fetch-end").write_text(now + "\n", encoding="ascii")
        os.replace(tmp / "model.tgz", cache / "model.tgz")
        os.replace(tmp / "fetch-end", cache / "fetch-end")


def _encoder(cache: Path, *, online: bool):
    cache = Path(cache) / SHA256
    archive = cache / "model.tgz"
    if not archive.exists() and online:
        cache.mkdir(parents=True, exist_ok=True)
        _download(cache)
    if _sha(archive) != SHA256:
        raise ValueError("cached encoder archive SHA-256 mismatch")
    stamp = (cache / "fetch-end").read_text(encoding="ascii").strip()
    datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")
    with tarfile.open(archive, "r:gz") as tar:
        for name, expected in FILES.items():
            path = cache / name
            if not path.exists():
                # Never extract arbitrary archive paths or execute package scripts.
                with tar.extractfile("package/" + name) as src, tempfile.TemporaryDirectory(dir=cache) as tmp:
                    staged = Path(tmp) / name
                    with staged.open("wb") as f:
                        shutil.copyfileobj(src, f)
                    if _sha(staged) != expected:
                        raise ValueError(f"bad digest for encoder member {name}")
                    os.replace(staged, path)
            if _sha(path) != expected:
                raise ValueError(f"bad digest for cached encoder member {name}")
    return _Encoder(cache, stamp)


def model(cache: Path):
    """Fetch if needed. Never substitute an alternate model."""
    return _encoder(cache, online=True)


def offline_model():
    """Run the identical neural model without network access or test doubles."""
    return _encoder(Path(os.environ["K28_MODEL_CACHE"]), online=False)


class _Encoder:
    def __init__(self, cache, stamp):
        import onnxruntime as ort
        import tokenizers

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.use_deterministic_compute = True
        self.session = ort.InferenceSession(str(cache / "model.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        if self.session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError("non-CPU execution provider")
        self.tokenizer = tokenizers.Tokenizer.from_file(str(cache / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self._cached_chunk = lru_cache(maxsize=512)(self._chunk)
        self.metadata = dict(PIN, fetched_at=stamp, onnxruntime=ort.__version__,
                             tokenizers=tokenizers.__version__, numpy=np.__version__)

    def _chunk(self, ids: tuple[int, ...]) -> np.ndarray:
        # Dynamic INT8 scales depend on batch peers. Always one unpadded sequence.
        tokens = np.array([[0, *ids, 2]], dtype=np.int64)  # pinned <s>, </s>
        hidden, = self.session.run(["last_hidden_state"], {
            "input_ids": tokens, "attention_mask": np.ones_like(tokens),
            "token_type_ids": np.zeros_like(tokens),
        })
        return hidden[0].mean(axis=0, dtype=np.float64)

    def encode(self, text: str) -> np.ndarray:
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if not ids:
            raise ValueError("encoder received no content tokens")
        # Preserve the model's native 128 token limit, without truncating a tail.
        result = np.zeros(DIM, dtype=np.float64)
        for chunk in batched(ids, 126):
            result += len(chunk) * self._cached_chunk(chunk)
        norm = np.linalg.norm(result)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("degenerate sentence embedding")
        return (result / norm).astype("<f4")


def _write(root, metadata, documents):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    index = root / "index.json"
    if index.exists():
        raise FileExistsError(index)
    rows, records = 0, []
    with (root / "vectors.f32").open("xb") as out:
        for doc_id, digest, vectors in documents:
            start = rows
            for block in vectors:
                out.write(block.tobytes())
                rows += block.size // DIM
            if rows - start < 2:
                raise ValueError("document missing a whole-document or window row")
            records.append(dict(doc_id=doc_id, doc_sha256=digest, start=start, count=rows-start))
    if rows == 0:
        raise ValueError("empty pool")
    data = dict(encoder=metadata, documents=records, rows=rows,
                vectors_sha256=_sha(root / "vectors.f32"))
    index.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def build(root: Path, docs: dict[str, bytes], encoder):
    """Index every document and every lexical passage, in deterministic order."""
    if not isinstance(encoder, _Encoder):
        raise TypeError("requires the pinned encoder")

    def vectors(raw, workers):
        text = fold(raw.decode("utf-8"))
        yield encoder.encode(text)
        for batch in batched(windows(text), 128):
            yield from workers.map(encoder.encode, batch)

    with ThreadPoolExecutor(max_workers=4) as workers:
        _write(root, encoder.metadata, (
            (key, hashlib.sha256(raw).hexdigest(), vectors(raw, workers))
            for key, raw in sorted(docs.items())
        ))


def _load(root):
    root = Path(root)
    meta = json.loads((root / "index.json").read_text(encoding="utf-8"))
    path = root / "vectors.f32"
    if any(meta["encoder"].get(k) != v for k, v in PIN.items()):
        raise ValueError("wrong semantic index model or settings")
    if _sha(path) != meta["vectors_sha256"] or path.stat().st_size != meta["rows"] * DIM * 4:
        raise ValueError("corrupt vector pool")
    rows, seen = 0, set()
    for d in meta["documents"]:
        if d["doc_id"] in seen or d["start"] != rows or d["count"] < 2:
            raise ValueError("invalid row map")
        seen.add(d["doc_id"])
        rows += d["count"]
    if rows != meta["rows"] or rows == 0:
        raise ValueError("unmapped or missing vector rows")
    matrix = np.memmap(path, dtype="<f4", mode="r", shape=(rows, DIM))
    for start in range(0, rows, 8192):
        norms = np.linalg.norm(matrix[start:start+8192], axis=1)
        if not np.all(np.abs(norms - 1) <= 1e-6):
            raise ValueError("non-unit or invalid vectors")
    return meta, matrix


def select(destination: Path, roots: list[Path], doc_ids: set[str]):
    """Copy retained rows from one or more scans without repeating inference."""
    selected = {}
    metadata = None
    for root in roots:
        data, matrix = _load(root)
        if metadata is not None and metadata != data["encoder"]:
            raise ValueError("inconsistent semantic index provenance")
        metadata = data["encoder"]
        for doc in data["documents"]:
            key = doc["doc_id"]
            if key in doc_ids:
                if key in selected:
                    raise ValueError("ambiguous semantic doc ID")
                i = doc["start"]
                selected[key] = (doc["doc_sha256"], [matrix[i:i+doc["count"]]])
    if set(selected) != set(doc_ids):
        raise ValueError("missing semantic rows")
    _write(destination, metadata, ((k, *selected[k]) for k in sorted(selected)))


def _hits(q, t):
    # Exhaustive range join. No top-k limit. For 384 unit-vector terms,
    # gamma_384 < 2.3e-5 for FP32 accumulation; allow 1e-4 including norm
    # rounding, then re-evaluate all candidates from stored rows in FP64.
    scores = q @ t.T
    qi, ti = np.nonzero(scores >= THRESHOLD - 1e-4)
    for offset in range(0, len(qi), 4096):
        a, b = qi[offset:offset+4096], ti[offset:offset+4096]
        x, y = q[a].astype(np.float64), t[b].astype(np.float64)
        precise = (x*y).sum(axis=1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
        for i in np.flatnonzero(precise >= THRESHOLD):
            yield int(a[i]), int(b[i]), float(min(1., precise[i]))


def scan_index(root: Path, query_root: Path) -> Iterator[dict]:
    """Emit every matching document pair, its strongest rows and total hit count.

    Local row 0 denotes the full document, rows 1..N the one-based window IDs.
    Compare all four combinations of full and passage embeddings.
    """
    target, t = _load(root)
    query, q = _load(query_root)
    # A second host may fetch the very same archive at a different time.
    def identity(meta):
        return {k: v for k, v in meta["encoder"].items() if k != "fetched_at"}

    if identity(target) != identity(query):
        raise ValueError("incompatible semantic index provenance")
    td, qd = target["documents"], query["documents"]
    ti = np.repeat(np.arange(len(td)), [d["count"] for d in td])
    qi = np.repeat(np.arange(len(qd)), [d["count"] for d in qd])
    hits = {}
    for i in range(0, len(q), 512):
        for j in range(0, len(t), 4096):
            for x, y, score in _hits(q[i:i+512], t[j:j+4096]):
                a, b = qd[qi[i+x]], td[ti[j+y]]
                pair = (a["doc_id"], b["doc_id"])
                hit = hits.setdefault(pair, dict(query=pair[0], target=pair[1], kind="cosine",
                                                 score=-1., count=0))
                hit["count"] += 1
                if score > hit["score"]:
                    hit.update(score=score, query_row=i+x-a["start"], target_row=j+y-b["start"])
    for pair in sorted(hits):
        yield hits[pair]


def scan(root: Path, queries: dict[str, bytes], encoder) -> Iterator[dict]:
    with tempfile.TemporaryDirectory() as temp:
        build(Path(temp), queries, encoder)
        yield from scan_index(root, Path(temp))
