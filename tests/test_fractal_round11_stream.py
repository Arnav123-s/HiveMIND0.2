"""Mixed round-11 byte envelopes: no table/state side channels."""
import pytest

from training.fractal import round9, round10, round10_codec, round10_stream
from training.fractal import round11_codec as codec, round11_stream as stream


def test_stream_state_crosses_noncounting_records_and_matches_decoded_visits():
    fixture = round9.streams()["S1"]
    jagged = [g for f, g in fixture if f == "jagged"]
    parity = next(g for f, g in fixture if f == "parity")
    weights = codec.fresh_weights()
    a = codec.encode(jagged[0], "StreamKT24", weights=weights)
    flat = next(o.record for o in round9.candidate_options(parity) if o.name == "plaquette")
    table = tuple(round10.fit_entry(*c) for c in round10_codec.context_counts(jagged[1], 24))
    b = codec.encode(jagged[1], "CodedFrozen24", table=table)
    c = codec.encode(jagged[2], "StreamKT24", weights=weights)
    assert c != codec.encode(jagged[2], "StreamKT24", weights=codec.fresh_weights())
    data = stream.encode_stream([a, flat, b, c], {"Frozen24": table})
    decoded = stream.decode_stream(data, count=4)
    assert tuple(r.grid for r in decoded.records) == (jagged[0], parity, jagged[1], jagged[2])
    assert decoded.tables == {"Frozen24": table}
    acc = decoded.accounting
    assert acc["indexed_bits"] == sum(map(len, (a, flat, b, c))) + 120
    assert acc["physical_bits"] == 8 * len(data)
    assert acc["counting"]["slots"] == [0, 3]
    assert acc["counting"]["total_visits"] == 450
    assert acc["counting"]["counts_zero_one"] == [[(w - 1) // 2 for w in row] for row in weights]
    assert stream.encode_stream([r.record for r in decoded.records], decoded.tables) == data
    with pytest.raises(ValueError):
        stream.encode_stream([a, b, c])
    with pytest.raises(ValueError):
        stream.decode_stream(data + b"\x00", count=4)


def test_old_envelope_bytes_are_unchanged_and_no_unused_table_is_sent():
    fixture = round9.streams()["S1"]
    grids = [g for _, g in fixture[:3]]
    records = [round10_codec.encode(grids[0], "KT3")] + [
        next(o.record for o in round9.candidate_options(g) if o.name == "plaquette") for g in grids[1:]
    ]
    old = round10_stream.encode_stream(records)
    new = stream.encode_stream(records, {"Frozen24": (0,) * 24})
    assert old == new
    decoded = stream.decode_stream(new, count=3)
    assert tuple(r.grid for r in decoded.records) == tuple(grids)
    assert decoded.accounting["table_bits"] == 0
    assert decoded.accounting["counting"]["total_visits"] == 0
