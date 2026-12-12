"""Pinned raw English bytes. Loading and training are entirely offline.

A/B match K20 (1bbb9b0), including the exact order of all 393,216
training targets per book. C adds a different author for evaluation only.
Pilot rows follow the sealed screen rows. Neither panel shares context.
"""
import hashlib
import io
from pathlib import Path
import zipfile

import numpy as np
import torch

URL = ("https://raw.githubusercontent.com/nltk/nltk_data/"
       "550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/gutenberg.zip")
SHA256 = "2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611"
ARCHIVE_BYTES = 4_251_829
CTX, BATCH, STEPS, BURN = 512, 2, 384, 256
ROWS, PILOT_ROWS = 96, 16
TRAIN_BYTES = CTX * BATCH * STEPS + 1
BOOKS = {
    "A": ("gutenberg/austen-emma.txt", 408005),
    "B": ("gutenberg/austen-persuasion.txt", 408005),
    "C": ("gutenberg/carroll-alice.txt", 32768),
}


def _check_disjoint(train, panels):
    """Check literal 128-byte runs, including runs crossing row boundaries."""
    held = set()
    for raw in panels:
        for start in range(len(raw) - 127):
            run = raw[start:start+128]
            if run in held:
                raise ValueError("duplicate 128-byte run in evaluation text")
            held.add(run)
    for raw in train:
        if any(raw[i:i+128] in held for i in range(len(raw) - 127)):
            raise ValueError("training shares a 128-byte run with evaluation")


def _rows(raw, stride):
    view = np.lib.stride_tricks.sliding_window_view(np.frombuffer(raw, np.uint8), CTX + 1)
    return torch.from_numpy(view[::stride].astype(np.int64))


def load_data(archive, *, pilot):
    """Return train[A,B] [384,2,513] and panels[A,B,C] [16 or 96,513]."""
    if type(pilot) is not bool:
        raise TypeError("pilot must explicitly select a split")
    with Path(archive).open("rb") as source:
        raw = source.read(ARCHIVE_BYTES + 1)
    if len(raw) != ARCHIVE_BYTES or hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Gutenberg ZIP size or SHA-256 mismatch")

    train, held = {}, {}
    panel_bytes = (ROWS + PILOT_ROWS) * (CTX + 1)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for role, (name, offset) in BOOKS.items():
            book = z.read(name)
            if len(book) < offset + panel_bytes:
                raise ValueError("short evaluation panel")
            if role in ("A", "B"):
                if TRAIN_BYTES > offset:
                    raise ValueError("training crossed into evaluation")
                train[role] = book[:TRAIN_BYTES]
            held[role] = book[offset:offset+panel_bytes]
    _check_disjoint(train.values(), held.values())

    split = ROWS * (CTX + 1)
    batches = {k: _rows(buf, CTX).view(STEPS, BATCH, CTX + 1) for k, buf in train.items()}
    panels = {k: _rows(buf[split:] if pilot else buf[:split], CTX + 1) for k, buf in held.items()}
    return batches, panels
