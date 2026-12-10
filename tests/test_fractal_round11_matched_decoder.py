"""Checks of the independent component reader against the two committed seals."""
import hashlib
import json
from pathlib import Path

import pytest

from training.fractal import round11_matched_decoder as reader


REPORTS = Path(__file__).resolve().parents[1] / "training" / "reports"


def _seals():
    original = json.loads((REPORTS / "fractal_round11.json").read_text())
    improved = json.loads((REPORTS / "fractal_round11_boundary_recheck.json").read_text())
    old = original["results"]["combined"]["full"]["accounting"]
    new = improved["sequential"]
    return tuple(bytes.fromhex(seal["hex"]) for seal in (old, new))


def test_independent_reader_committed_seals_and_components():
    old, new = _seals()
    a, b = reader.decode_indexed(old), reader.decode_sequential(new)
    assert a["sha256"] == hashlib.sha256(old).hexdigest()
    assert b["sha256"] == hashlib.sha256(new).hexdigest()
    assert (a["indexed_bits"], a["physical_bits"]) == (2528, 2784)
    assert (b["indexed_bits"], b["physical_bits"]) == (2460, 2472)
    assert (a["totals"]["boundary_attributed_bits"], b["totals"]["boundary_attributed_bits"]) == (805, 736)
    assert (a["totals"]["interior_attributed_bits"], b["totals"]["interior_attributed_bits"]) == (1516, 1517)
    assert len(a["records"]) == len(b["records"]) == 32
    assert [r["grid"] for r in a["records"]] == [r["grid"] for r in b["records"]]
    assert a["boundary_counts_zero_one"] == b["boundary_counts_zero_one"] == [437, 43]
    assert a["interior_counts_zero_one"] == b["interior_counts_zero_one"]
    for arm in (a, b):
        for row in arm["records"]:
            component = row["boundary_component"]
            assert len(component["boundary_symbol_bitstring"]) == 31
            assert len(component["boundary_cell_bitstring"]) == row["boundary_attributed_bits"]
            assert len(row["record_bitstring"]) == row["record_bits"]
            assert len(row["interior_defect_bitstring"]) == 225
            if row["mode"] == "zero":
                assert component["boundary_cell_bitstring"] == ""
                assert component["boundary_interval"] == {"lo": [0, 1], "hi": [1, 1]}


def test_sequential_fails_closed_on_invalid_framing():
    _, new = _seals()
    with pytest.raises(ValueError):
        reader.decode_sequential(bytes([0xA1]) + new[1:])
    with pytest.raises(ValueError):
        reader.decode_sequential(new + b"\0")
    with pytest.raises(ValueError):
        reader.decode_sequential(new[:-1])


def test_b2_declares_pooled_model_independently_of_record_tag():
    # One flat record needs no interior state, so its canonical record bits
    # are identical across B1/B2. Only the externally self-declared model
    # differs. A full non-flat B2 regression is part of the matched arm audit.
    record = "0010" + "0" * 31
    payload = record + "1"
    payload += "0" * (-len(payload) % 8)
    tail = int(payload, 2).to_bytes(len(payload) // 8, "big")
    a = reader.decode_sequential(bytes([0xB1]) + tail)
    b = reader.decode_sequential(bytes([0xB2]) + tail)
    assert a["version"] == "B1" and not a["force_single"]
    assert b["version"] == "B2" and b["force_single"]
    assert a["records"] == b["records"]
