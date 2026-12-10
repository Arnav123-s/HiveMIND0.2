"""Round 10 byte framing and decoded scoring must not trust allocator metadata."""
from random import Random

import pytest

from training.fractal import round9_codec as legacy
from training.fractal import round10_stream as wire
from training.fractal.round6_part_b import Option


def _grid():
    r = Random(123)
    return tuple(tuple(r.randrange(2) for _ in range(16)) for _ in range(16))


def test_legacy_modes_and_bit_accounting_and_independent_score():
    zero = ((0,) * 16,) * 16
    grid = _grid()
    records = [legacy.encode_plaquette(zero),
               legacy.encode_hybrid(zero, (7,)),
               legacy.encode_raw(grid)]
    records.extend(legacy.encode_fallback(grid, s) for s in range(4))
    # Lie about names and score deliberately: bytes and decoded score must
    # come from actual bits, not allocator metadata.
    options = [Option("wrong", b, ()) for b in records]
    data = wire.encode_stream(options, {"Frozen3": (8, 8, 8)})
    decoded = wire.decode_stream(data, count=len(records))
    assert decoded.tables == {}
    assert [r.record for r in decoded.records] == records
    assert [r.mode for r in decoded.records] == [
        "plaquette", "hybrid", "raw", "fallback0", "fallback1", "fallback2", "fallback3"]
    assert decoded.accounting["record_bits"] == sum(map(len, records))
    assert decoded.accounting["indexed_bits"] == sum(map(len, records))
    assert decoded.accounting["frame_directory_bits"] == 8 * len(records)
    assert decoded.accounting["physical_bits"] == 8 * len(data)
    assert decoded.accounting["physical_bits"] == (decoded.accounting["indexed_bits"] +
                                                   decoded.accounting["frame_directory_bits"] +
                                                   decoded.accounting["byte_padding_bits"])
    assert bytes.fromhex(decoded.accounting["hex"]) == data
    assert wire.evaluate(decoded, [("noise", g) for g in [zero, zero] + [grid]*5])[
        "exact_pattern_scales"] == 25


def test_partial_credit_uses_exact_inference_not_guesses():
    # A saturated block (one quarter of the grid) forces all descendants,
    # while each other equal-mixed block leaves every fine count ambiguous.
    grid = tuple(tuple(int(i < 8 and j < 8) or (j % 2)
                       for j in range(16)) for i in range(16))
    decoded = wire.decode_stream(wire.encode_stream([legacy.encode_fallback(grid, 1)]), count=1)
    scored = wire.evaluate(decoded, [("clumped", grid)])
    assert scored["exact_pattern_scales"] == 2
    assert scored["partial_by_scale"] == [1.0, 1.0, 0.25, 0.25, 0.25]
    assert scored["partial_credit"] == (2 + 3*.25)/5


def test_malformed_or_missing_wire_metadata():
    zero = ((0,) * 16,) * 16
    record = legacy.encode_plaquette(zero)
    data = wire.encode_stream([record])
    with pytest.raises(ValueError):
        wire.decode_stream(data[:-1], count=1)
    with pytest.raises(ValueError):
        wire.decode_stream(data + bytes(1), count=1)
    with pytest.raises(ValueError, match="padding"):
        wire.decode_stream(data[:-1] + bytes([data[-1] | 1]), count=1)
    with pytest.raises(ValueError, match="missing selected frozen"):
        wire.encode_stream(["00010"])
    with pytest.raises(ValueError, match="reserved contextual"):
        wire.encode_stream(["00001" + "00000"])
    with pytest.raises(ValueError, match="physical frame range"):
        wire.encode_stream(["01" * 130])


def test_both_frozen_tables_are_in_wire_and_roundtrip_contextual_modes():
    from training.fractal import round10_codec as contextual

    grid = tuple(tuple(int((i+j) % 5 == 0) for j in range(16)) for i in range(16))
    zero = ((0,) * 16,) * 16
    f3 = (1, 20, 14)
    f24 = tuple(range(24))
    for single in (False, True):
        # Frozen records use only transmitted tables, not the mapping object
        # originally supplied by the encoder.
        records = [
            contextual.encode(zero, "KT3", force_single=single),
            legacy.encode_raw(grid),
            contextual.encode(zero, "Frozen24", table=f24, force_single=single),
            contextual.encode(zero, "Frozen3", table=f3, force_single=single),
        ]
        tables = {"Frozen24": f24, "Frozen3": f3}  # deliberately reverse order
        data = wire.encode_stream(records, tables)
        tables.clear()
        decoded = wire.decode_stream(data, count=4, force_single=single)
        assert decoded.tables == {"Frozen3": f3, "Frozen24": f24}
        assert decoded.accounting["table_bits"] == 135
        assert decoded.accounting["indexed_bits"] == sum(map(len, records)) + 135
        assert wire.evaluate(decoded, [("parity", s) for s in [zero, grid, zero, zero]])[
            "exact_pattern_scales"] == 20
