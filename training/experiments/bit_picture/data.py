import csv
import hashlib
from pathlib import Path
import numpy as np


def load_rows(split, csv_dir=None):
    if csv_dir:
        with open(Path(csv_dir) / (split + ".csv"), encoding="utf-8", newline="") as f:
            return [(title + " " + description, int(label) - 1)
                    for label, title, description in csv.reader(f)]
    from datasets import load_dataset
    ds = load_dataset("fancyzhx/ag_news", split=split)
    return [(r["text"], r["label"]) for r in ds]


def prepare(split, limit, seed, csv_dir=None):
    rows = load_rows(split, csv_dir)
    expected = 120000 if split == "train" else 7600
    if len(rows) != expected:
        raise ValueError(f"{split}: expected {expected} rows, got {len(rows)}")
    order = np.random.default_rng(seed).permutation(len(rows))[:limit]
    ids = np.zeros((len(order), 256), dtype=np.uint8)
    lengths = np.empty(len(order), dtype=np.int16)
    labels = np.empty(len(order), dtype=np.int64)
    digest = hashlib.sha256()
    for i, j in enumerate(order):
        text, labels[i] = rows[j]
        raw = text.encode("utf-8")[:256]
        if len(raw) <= 64:
            raise ValueError(f"article {j} lacks a nonempty second view")
        lengths[i] = len(raw)
        ids[i, :len(raw)] = np.frombuffer(raw, np.uint8)
        digest.update(raw + bytes([labels[i]]) + len(raw).to_bytes(2, "little"))
    return dict(ids=ids, lengths=lengths, labels=labels, indices=order, sha256=digest.hexdigest())


def bigrams(row):
    x = row.astype(np.int64)
    counts = np.bincount(256 * x[:-1] + x[1:], minlength=65536)
    nz = np.flatnonzero(counts)
    vals = counts[nz].astype(np.float32)
    return nz, vals / max(float(np.linalg.norm(vals)), 1.0)


def views_as_bigrams(data):
    a, b, full = [], [], []
    for row, n in zip(data["ids"], data["lengths"]):
        a.append(bigrams(row[:64]))
        b.append(bigrams(row[64:n]))
        full.append(bigrams(row[:n]))
    return a, b, full


def overlap_slice(a, b):
    # Cosine overlap of L2-normalized count vectors, with stable index tie-break.
    overlap = np.array([np.dot(av[ai], bv[bi]) for (ak, av), (bk, bv) in zip(a, b)
                        for _, ai, bi in [np.intersect1d(ak, bk, return_indices=True)]])
    return np.argsort(overlap, kind="stable")[:len(overlap) // 2], overlap


def compact_bigrams(vectors):
    features = np.unique(np.concatenate([k for k, _ in vectors]))
    matrix = np.zeros((len(vectors), len(features)), np.float32)
    for i, (keys, values) in enumerate(vectors):
        matrix[i, np.searchsorted(features, keys)] = values
    return matrix, features
