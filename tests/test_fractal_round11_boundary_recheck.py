"""Independent arithmetic, history replay, and wire checks for pooled boundary KT."""
from fractions import Fraction
from random import Random

import pytest

from training.fractal import round7_codec as old
from training.fractal import round9, round10_codec as prior
from training.fractal import round11_allocate as alloc
from training.fractal import round11_codec as codec
from training.fractal import round11_stream as stream


def _grid(side, seed):
    rng = Random(seed)
    return tuple(tuple(rng.randrange(2) for _ in range(side)) for _ in range(side))


def _boundary(grid):
    n = len(grid)
    return ((grid[0][0],)
            + tuple(grid[0][j] ^ grid[0][j-1] for j in range(1, n))
            + tuple(grid[i][0] ^ grid[i-1][0] for i in range(1, n)))


def _shortest(lo, hi):
    """Search from width zero, returning the leftmost fully contained cell."""
    width = 0
    while True:
        scale = 1 << width
        k = -(-lo.numerator * scale // lo.denominator)
        if Fraction(k+1, scale) <= hi:
            return format(k, f"0{width}b") if width else ""
        width += 1


def _reference(grid, weights, boundary_weights):
    """Independent rational construction, including causal interior contexts."""
    weights = [pair[:] for pair in weights]
    boundary_weights = boundary_weights[:]
    lo, hi = Fraction(0), Fraction(1)

    def append(bit, pair, adaptive=True):
        nonlocal lo, hi
        p0 = Fraction(pair[0], sum(pair))
        split = lo + (hi-lo) * p0
        if bit:
            lo = split
        else:
            hi = split
        if adaptive:
            pair[bit] += 2

    origin, *diffs = _boundary(grid)
    append(origin, [1, 1], adaptive=False)
    for bit in diffs:
        append(bit, boundary_weights)
    boundary_width = len(_shortest(lo, hi))
    n = len(grid)
    for i in range(1, n):
        previous = 0
        for j in range(1, n):
            nw, north, west = grid[i-1][j-1], grid[i-1][j], grid[i][j-1]
            ur = north ^ grid[i-1][j+1] if j+1 < n else 0
            context = 8*((north ^ nw)+(west ^ nw)) + 4*ur + 2*nw + previous
            previous = grid[i][j] ^ nw ^ north ^ west
            append(previous, weights[context])
    return _shortest(lo, hi), boundary_width, weights, boundary_weights


@pytest.mark.parametrize("side", (4, 8, 16))
def test_persistent_boundary_reference_and_no_origin_training(side):
    assert codec.PERSISTENT_TAG == "011000000"
    assert len(codec.PERSISTENT_TAG) == len(codec.TAGS["StreamKT24"]) + len(codec.ESCAPES["coded"])
    # Opposite origins, sparse differences, and a prior determined by earlier
    # patterns. The reference uses one counter over the entire difference
    # sequence (not the origin, not one per line, not one per transition).
    enc = codec.fresh_weights()
    bd = codec.fresh_boundary_weights()
    dec = codec.fresh_weights()
    dec_bd = codec.fresh_boundary_weights()
    for seed, origin in ((19, 0), (73, 1), (924, 0), (81, 1)):
        g = _grid(side, seed)
        if g[0][0] != origin:
            g = tuple(tuple(x ^ 1 for x in row) for row in g)
        pre, pre_bd = [p[:] for p in enc], bd[:]
        payload, boundary_width, next_enc, next_bd = _reference(g, pre, pre_bd)
        record = codec.encode_persistent(g, enc, bd)
        assert record == codec.PERSISTENT_TAG + payload
        assert enc == next_enc and bd == next_bd
        assert sum(bd) - sum(pre_bd) == 4*(side-1)
        assert codec.decode_persistent(record, dec, dec_bd, size=side) == g
        assert dec == enc and dec_bd == bd
        ledger = codec.ledger_persistent(record, g, pre, pre_bd)
        assert ledger["boundary_bits"] == boundary_width
        assert ledger["mode_tag_bits"] + ledger["boundary_flag_bits"] == len(codec.PERSISTENT_TAG)
        assert ledger["boundary_bits"] + ledger["arithmetic_bits"] == len(payload)
        assert ledger["total_bits"] == len(record)
        assert sum(v for k, v in ledger.items() if k != "total_bits") == len(record)
        assert pre != enc and pre_bd != bd
        assert _reference(g, pre, pre_bd) == (payload, boundary_width, enc, bd)


def test_mixed_wire_only_selected_counting_records_train_boundary_and_interior():
    side = 16
    zero = old.reconstruct((0,)*(2*side-1), (0, 2, 13), side)
    jagged = [g for family, g in round9.streams()["S1"] if family == "jagged" and any(_boundary(g))]
    coded, raw, persistent = jagged[:3]
    static = old.reconstruct((1,)*(2*side-1), (), side)
    enc, bd = codec.fresh_weights(), codec.fresh_boundary_weights()
    records = []
    for g, escape in ((zero, "zero"), (coded, "coded"), (raw, "raw")):
        records.append(codec.encode(g, "StreamKT24", weights=enc, boundary_mode=escape))
        codec.advance_boundary(bd, _boundary(g))
    records.append(next(o.record for o in round9.candidate_options(static) if o.name == "plaquette"))
    boundary_before = bd[:]
    expected, _, _, _ = _reference(persistent, enc, bd)
    records.append(codec.encode_persistent(persistent, enc, bd))
    assert records[-1] == codec.PERSISTENT_TAG + expected
    decoded = stream.decode_stream(stream.encode_stream(records), count=len(records))
    assert tuple(r.grid for r in decoded.records) == (zero, coded, raw, static, persistent)
    assert tuple(r.mode for r in decoded.records) == (
        "StreamKT24", "StreamKT24", "StreamKT24", "plaquette", codec.PERSISTENT_MODE)
    accounting = decoded.accounting["counting"]
    assert accounting["slots"] == [0, 1, 2, 4]
    assert accounting["total_visits"] == 4*(side-1)**2
    assert accounting["counts_zero_one"] == [[(w-1)//2 for w in p] for p in enc]
    diffs = [b for g in (zero, coded, raw, persistent) for b in _boundary(g)[1:]]
    assert accounting["boundary_counts_zero_one"] == [diffs.count(0), diffs.count(1)]
    assert boundary_before[0] >= 1+2*(2*side-2)
    assert sum(bd) == 2+2*len(diffs)
    assert stream.encode_stream(tuple(r.record for r in decoded.records)) == stream.encode_stream(records)


def test_exact_price_and_state_for_every_small_history():
    source = round9.streams()["S1"]
    zero = next((family, g) for family, g in source
                if family == "jagged" and not any(_boundary(g)))
    fixture = (*source[:3], zero, *source[3:6])
    counting = alloc.counting_candidates(fixture, persistent_boundary=True)
    assert {option.name for row in counting.rows for option in row.values()} == {
        codec.PERSISTENT_MODE, "StreamKT24"}
    states = [(codec.fresh_weights(), codec.fresh_boundary_weights())]
    for slot, (family, g) in enumerate(fixture):
        if family != "jagged":
            assert not counting[slot]
            continue
        advanced = []
        boundary = _boundary(g)
        for mask, (weights, bd) in enumerate(states):
            records = [codec.encode(g, "StreamKT24", weights=[p[:] for p in weights],
                                    boundary_mode=escape)
                       for escape in ("coded", "raw" if any(boundary) else "zero")]
            if any(boundary):
                records.append(codec.encode_persistent(g, [p[:] for p in weights], bd[:]))
            wire = min(records, key=lambda r: (len(r), r))
            assert counting[slot][mask].record == wire
            assert counting[slot][mask].name == stream.record_mode(wire)

            # Direct optimized composition agrees with independent, ordinary
            # encodes and produces exactly the same future states.
            w1, b1 = [p[:] for p in weights], bd[:]
            assert codec.counting_candidate(
                boundary, tuple(prior.context_symbols(g, 24)), w1,
                persistent_boundary_weights=b1,
            ) == wire
            w2, b2 = [p[:] for p in weights], bd[:]
            if wire.startswith(codec.PERSISTENT_TAG):
                assert codec.decode_persistent(wire, w2, b2) == g
            else:
                assert codec.decode(wire, weights=w2) == g
                codec.advance_boundary(b2, boundary)
            assert w1 == w2 and b1 == b2
            expected_bd = bd[:]
            for bit in boundary[1:]:
                expected_bd[bit] += 2
            assert b2 == expected_bd
            advanced.append((w2, b2))
        states += advanced


def test_invalid_or_crossing_cells_do_not_change_either_counter():
    g = _grid(16, 81)
    enc, bd = codec.fresh_weights(), codec.fresh_boundary_weights()
    # Use nonfresh state for the transaction test.
    codec.encode_persistent(g, enc, bd)
    pre, pre_bd = [p[:] for p in enc], bd[:]
    record = codec.encode_persistent(_grid(16, 82), [p[:] for p in enc], bd[:])
    for bad in ("", codec.PERSISTENT_TAG, codec.PERSISTENT_TAG+"2", record[:-1]):
        with pytest.raises(ValueError):
            codec.decode_persistent(bad, enc, bd)
        assert enc == pre and bd == pre_bd
    with pytest.raises(ValueError):
        codec.encode_persistent(((0, 1),), enc, bd)
    assert enc == pre and bd == pre_bd
    for invalid_bd in ([2, 1], [1], [0, 1], [1, -1]):
        with pytest.raises(ValueError):
            codec.encode_persistent(g, enc, invalid_bd)
        assert enc == pre
