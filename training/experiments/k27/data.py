"""Local pilot only. No download, sampling, wraparound or reserved test panel."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from . import BLOCK, PANEL_TARGETS, WIDTH, fresh_count

# nltk/nltk_data at 550b6625bcef1f2abff2ff770a5a0d272c9c6b2a, packages/corpora/brown.zip
ARCHIVE_SHA = "9b275f9b3b95d7bd66ccfb7cd259f445a13bbe5d1f4107aba09fd3e8364bafa6"
DOMAINS = ("news", "fiction", "belles_lettres", "editorial", "learned")


def _text(corpus, names):
    # Retain slashes inside tokens. The last slash separates the POS label.
    return b"\n".join(b" ".join(token.rsplit(b"/", 1)[0]
                               for token in corpus.read("brown/" + name).split())
                      for name in names)


def _runs(streams):
    for raw in streams:
        for i in range(len(raw) - WIDTH + 1):
            yield raw[i:i + WIDTH]


def load(archive: Path) -> tuple[tuple[bytes, ...], tuple[bytes, ...]]:
    """Return 400 fresh slices and five disjoint 256 × 129 byte probes."""
    raw = Path(archive).read_bytes()
    if sha256(raw).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Brown archive hash mismatch")
    sessions, panels, streams = [], [], []
    panel_size = (PANEL_TARGETS // WIDTH) * (WIDTH + 1)
    used = set()
    with ZipFile(BytesIO(raw)) as corpus:
        index = [line.split() for line in corpus.read("brown/cats.txt").decode().splitlines()]
        for domain in DOMAINS:
            names = [name for name, category in index if category == domain][:12]
            if len(set(names)) != 12 or used.intersection(names):
                raise ValueError("missing or duplicate Brown documents")
            used.update(names)
            stream = _text(corpus, names[:8])
            panel = _text(corpus, names[8:])[:panel_size]
            offset = 0
            for _ in range(BLOCK):
                # Only session one is all fresh. Later sessions have two replay slots.
                end = offset + fresh_count(len(sessions)) * WIDTH
                if end >= len(stream):
                    raise ValueError("short Brown training stream")
                sessions.append(stream[offset:end + 1])
                offset = end
            if len(panel) != panel_size:
                raise ValueError("short Brown probe")
            streams.append(stream[:offset + 1])
            panels.append(panel)
    if not set(_runs(panels)).isdisjoint(_runs(streams)):
        raise ValueError("training and probe share a 128-byte run")
    return tuple(sessions), tuple(panels)
