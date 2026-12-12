"""Training-only character SimHash. Leave the bytes used for learning untouched."""

from hashlib import blake2b
import unicodedata as ud

import numpy as np
from text_unidecode import unidecode


def _tokens(text):
    """Split alphabet runs, treating Han characters as individual syllables."""
    run, script = [], None
    for char in text:
        if char.isalpha():
            kind = ud.name(char, "").partition(" ")[0]
        elif char.isdecimal():
            kind = "digit"
            char = str(ud.decimal(char))
        elif ud.category(char).startswith("M"):
            # Remaining combining signs may represent vowels in Indic scripts.
            kind = script
        else:
            kind = None

        if run and (kind != script or kind in ("CJK", None)):
            yield "".join(run)
            run.clear()
        script = kind
        if kind is None:
            if ud.category(char).startswith("S"):
                yield char
            continue
        latin = char if char.isascii() else unidecode(char).strip().casefold()
        # Characters outside the table must not all turn into the same placeholder.
        run.append(char if not latin or latin == "[?]" else latin)
    if run:
        yield "".join(run)


def fingerprint(raw: bytes | str, *, encoding="utf-8") -> int:
    """64-bit majority vote over normalized Unicode trigrams, with multiplicity.

    Fixed-size byte windows may start or end inside a code point. Ignore partial
    characters at those edges. A caller with another encoding can name it or
    supply decoded text. Transliteration approximates spelling, not translation.
    """
    text = raw.decode(encoding, errors="replace") if isinstance(raw, bytes) else raw
    text = ud.normalize("NFKC", text.strip("\ufffd\ufeff")).casefold()
    canonical = " ".join(_tokens(text)) or text.strip()
    if not canonical:
        return 0
    # One space on either side gives even a single character a trigram.
    padded = f" {canonical} "
    hashes = b"".join(blake2b(padded[i:i+3].encode(), digest_size=8).digest()
                      for i in range(len(canonical)))
    bits = np.unpackbits(np.frombuffer(hashes, dtype=np.uint8)).reshape(-1, 64)
    majority = bits.sum(axis=0) * 2 > len(bits)
    return int.from_bytes(np.packbits(majority).tobytes(), "big")
