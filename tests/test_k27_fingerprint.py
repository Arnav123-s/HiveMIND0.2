"""Fingerprint invariants, including cross-script and raw byte-window cases."""

from hashlib import blake2b
import os
import subprocess
import sys

import pytest

from training.experiments.k27.fingerprint import fingerprint


@pytest.mark.parametrize("text, equivalent", [
    ("Ｐｒｉｖｅｔ，　ｍｉｒ！", "Привет, мир!"),
    ("МОСКВА", "Moskva"),
    ("Αθήνα", "Athena"),
    ("你好世界", "ni hao shi jie"),
    ("中文AI", "Zhong Wen AI"),
    ("中國", "中国"),
    ("한국어", "hangugeo"),
    ("Café STRAẞE", "Cafe\u0301 strasse"),
    ("word٢٠٢٦", "WORD 2026"),
    ("\ufeffone...   two\r\nthree", "one two three"),
])
def test_script_and_format_equivalence(text, equivalent):
    assert fingerprint(text.encode()) == fingerprint(equivalent) != 0


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "utf-32", "cp1251"])
def test_declared_nondefault_encoding(encoding):
    text = "Привет мир"
    assert fingerprint(text.encode(encoding), encoding=encoding) == fingerprint(text)


def test_split_utf8_code_points():
    chunk = "界Москва北".encode("utf-8")
    assert fingerprint(chunk[1:-1]) == fingerprint("Moskva")


def test_short_and_unmapped_characters_survive():
    assert fingerprint(b"") == fingerprint("  ") == 0
    words = ["x", "y", "go", "𑀑", "𑀧", "😺", "🌊"]
    values = {fingerprint(w) for w in words}
    assert len(values) == len(words)
    assert all(type(v) is int and 0 < v < 2**64 for v in values)


def test_character_trigrams_with_multiplicity():
    # Out-of-table Brahmi letters exercise code-point slicing on multibyte text.
    padded = " 𑀑𑀧𑀑𑀧𑀑𑀧𑀑𑀧𑀑 "
    hashes = [int.from_bytes(blake2b(padded[i:i + 3].encode(), digest_size=8).digest(), "big")
              for i in range(len(padded) - 2)]
    expected = sum(1 << bit for bit in range(64)
                   if 2 * sum((h >> bit) & 1 for h in hashes) > len(hashes))
    assert fingerprint(padded.strip()) == expected


def test_small_edit_closer_than_different_content():
    text = "The curious cat spent the morning sleeping in the sun on the windowsill."
    base = fingerprint(text)
    edited = fingerprint(text.replace("on the", "by the"))
    other = fingerprint("Machine learning systems require high-quality data and a reliable training pipeline.")
    assert 0 < (base ^ edited).bit_count() < 12 < (base ^ other).bit_count()


def test_independent_of_process_hash_seed():
    script = ("from training.experiments.k27.fingerprint import fingerprint; "
              "print(fingerprint('Café ＭＯＳＫＶＡ 世界'))")
    result = subprocess.check_output([sys.executable, "-c", script],
                                     env=dict(os.environ, PYTHONHASHSEED="12345"))
    assert int(result) == fingerprint("Café ＭＯＳＫＶＡ 世界") == 0x0F2633F9C4AAA250
