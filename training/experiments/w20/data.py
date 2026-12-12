"""K14 Gutenberg source(archive, 0) and source(archive, 2) on the CPU branch.

Pins derived from df55f050c3c25418edf209fcffa0abee55017c6c, using the K11
manifest and K13 verifier. K11's B was Persuasion. This screen uses KJV.
"""

import hashlib
import io
from pathlib import Path
from urllib.request import urlopen
import zipfile

TRAIN_END, STREAM_END = 408005, 466292
ARCHIVE_URL = (
    "https://raw.githubusercontent.com/nltk/nltk_data/"
    "550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/gutenberg.zip"
)
ARCHIVE_BYTES = 4_251_829
ARCHIVE_SHA = "2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611"
MEMBERS_SHA = "3d071d3d089b34d24a93e4d7157de10de8a74081b90d58af9fa01dcbbdacfa2b"
PREFIXES = {
    "gutenberg/austen-emma.txt": "ccfff2f02af21b1029087ebe8c89fa2daed104e4e2045e56184687f27667abc4",
    "gutenberg/bible-kjv.txt": "0a631f33d920e9082cc1bb5d04580adce9ebef0a2becb04d9c2a36e2e277ad68",
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load_books(path):
    """Download only if absent. Fail closed before returning either raw prefix."""
    path = Path(path)
    cached = path.exists()
    if cached:
        with path.open("rb") as f:
            raw = f.read(ARCHIVE_BYTES + 1)
    else:
        with urlopen(ARCHIVE_URL, timeout=90) as f:
            raw = f.read(ARCHIVE_BYTES + 1)
    if len(raw) != ARCHIVE_BYTES or sha(raw) != ARCHIVE_SHA:
        raise ValueError("Gutenberg archive size or SHA-256 mismatch")

    # Compress the 18 manifest pins to one ordered hash over (name, SHA-256).
    members = hashlib.sha256()
    streams = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for name in archive.namelist():
            if name.startswith("gutenberg/") and name.endswith(".txt"):
                document = archive.read(name)  # also checks the ZIP CRC
                members.update(name.encode("ascii") + b"\0" + hashlib.sha256(document).digest())
                if name in PREFIXES:
                    document.decode("utf-8", errors="strict")
                    streams[name] = document[:STREAM_END]
                    if sha(streams[name]) != PREFIXES[name]:
                        raise ValueError(f"Wrong Gutenberg prefix for {name}")
    if members.hexdigest() != MEMBERS_SHA:
        raise ValueError("Gutenberg member order or content mismatch")
    if not cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return tuple(streams[name] for name in PREFIXES)
