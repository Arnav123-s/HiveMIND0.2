"""The standalone log needs no external lengths or fixture to recover grids."""
import pytest

from training.fractal import round7_codec, round9, round9_codec
from training.fractal import round11_codec as codec
from training.fractal import round11_sequential as sequential
from training.fractal import round11_stream


def test_mixed_sequential_records_self_delimit_and_preserve_bits():
    stream = round9.streams()["S1"]
    jagged = [g for family, g in stream if family == "jagged"]
    parity = next(g for family, g in stream if family == "parity")
    zero = next(g for g in jagged if not any(round7_codec.transform(g)[0]))
    nonzero = [g for g in jagged if any(round7_codec.transform(g)[0])]
    weights, boundary = codec.fresh_weights(), codec.fresh_boundary_weights()

    def old(g, choice):
        record = codec.encode(g, "StreamKT24", weights=weights, boundary_mode=choice)
        codec.advance_boundary(boundary, round7_codec.transform(g)[0])
        return record

    grids = (nonzero[0], parity, nonzero[1], zero, nonzero[2], nonzero[3], parity)
    records = (old(nonzero[0], "coded"), round9_codec.encode_plaquette(parity),
               codec.encode_persistent(nonzero[1], weights, boundary),
               old(zero, "zero"), old(nonzero[2], "raw"),
               codec.encode_persistent(nonzero[3], weights, boundary),
               round9_codec.encode_plaquette(parity))
    data = sequential.encode_stream(records)
    decoded = sequential.decode_stream(data)
    assert tuple(r.grid for r in decoded.records) == grids
    assert tuple(r.record for r in decoded.records) == records
    assert decoded.accounting["frame_directory_bits"] == 0
    assert decoded.accounting["header_bits"] == 8
    assert decoded.accounting["terminator_bits"] == 1
    assert decoded.accounting["record_bits"] == sum(map(len, records))
    assert decoded.accounting["physical_bits"] == 8 * len(data)
    assert "".join(f"{byte:08b}" for byte in data[1:]) == (
        "".join(records) + sequential.TERMINATOR + "0" * decoded.accounting["byte_padding_bits"])
    assert decoded.accounting["boundary_counts_zero_one"] == [(x - 1) // 2 for x in boundary]
    assert decoded.accounting["interior_counts_zero_one"] == [
        [(x - 1) // 2 for x in row] for row in weights]
    assert sequential.encode_stream([r.record for r in decoded.records]) == data
    indexed = round11_stream.decode_stream(round11_stream.encode_stream(records), count=len(records))
    assert tuple(r.grid for r in indexed.records) == grids
    assert indexed.accounting["indexed_bits"] == decoded.accounting["indexed_bits"]


def test_bad_log_and_unsupported_records_are_rejected():
    parity = next(g for family, g in round9.streams()["S1"] if family == "parity")
    flat = round9_codec.encode_plaquette(parity)
    data = sequential.encode_stream((flat,))
    assert len(flat) == 35
    assert data[0:1] == sequential.HEADER
    with pytest.raises(ValueError):
        sequential.decode_stream(b"\x00" + data[1:])
    with pytest.raises(ValueError):
        sequential.decode_stream(data[:-1])
    with pytest.raises(ValueError):
        sequential.decode_stream(data + b"\x00")
    with pytest.raises(ValueError):
        sequential.decode_stream(data[:-1] + bytes([data[-1] | 1]))
    with pytest.raises(ValueError):
        sequential.encode_stream((round9_codec.encode_raw(parity),))
    with pytest.raises(ValueError):
        sequential.encode_stream((flat[:-1],))
    with pytest.raises(ValueError):
        sequential.encode_stream(())


def test_sequential_requires_canonical_arithmetic_cells():
    g = next(g for family, g in round9.streams()["S1"] if family == "jagged")
    record = codec.encode_persistent(g, codec.fresh_weights(), codec.fresh_boundary_weights())
    # A longer dyadic subcell also fits the decoded interval, but cannot be
    # concatenated as another valid record; the minimal cell ends earlier.
    extended = record + "0"
    assert codec.decode_persistent(
        extended, codec.fresh_weights(), codec.fresh_boundary_weights()) == g
    with pytest.raises(ValueError, match="noncanonical"):
        sequential.encode_stream((extended,))
