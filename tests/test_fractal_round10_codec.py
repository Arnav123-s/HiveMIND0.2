"""New contextual wires: exact arithmetic, causal contexts and compatibility."""
from fractions import Fraction
from itertools import product
from random import Random

import pytest

from training.fractal import round10_codec as codec
from training.fractal import round7_codec as old
from training.fractal import round9_codec as legacy


def _interval(grid, mode, table=None, force_single=False):
    """Deliberately slow independent Fraction reference for emitted lengths."""
    width = codec.CONTEXTS[mode]
    weights = [[1, 1] for _ in range(width)] if table is None else [
        [63 - 2 * q, 2 * q + 1] for q in table
    ]
    low, high = Fraction(0), Fraction(1)
    for c, d in codec.context_symbols(grid, width, force_single=force_single):
        w = weights[c]
        split = low + (high - low) * Fraction(w[0], sum(w))
        if d:
            low = split
        else:
            high = split
        if table is None:
            w[d] += 2
    return low, high


def _earliest_cell(low, high, length):
    k = -(-low.numerator * (1 << length) // low.denominator)
    return k if Fraction(k + 1, 1 << length) <= high else None


@pytest.mark.parametrize("side", [4, 8, 16, 32])
def test_exact_roundtrip_and_ledger(side):
    rng = Random(side)
    n = (side - 1)**2
    for defects in ((), (0,), (n-1,), tuple(range(n)),
                    tuple(sorted(rng.sample(range(n), n//2)))):
        for boundary in ((0,) * (2*side-1),
                         tuple(rng.randrange(2) for _ in range(2*side-1))):
            grid = old.reconstruct(boundary, defects, side)
            legacy_wires = [legacy.encode_plaquette(grid),
                            legacy.encode_hybrid(grid, ()),
                            legacy.encode_raw(grid)] + [
                                legacy.encode_fallback(grid, scale)
                                for scale in range(min(4, side.bit_length()))]
            assert all(not s.startswith("000") for s in legacy_wires)
            for name in codec.MODES:
                table = None if name == "KT3" else tuple(
                    rng.randrange(32) for _ in range(codec.CONTEXTS[name]))
                for control in (False, True):
                    wire = codec.encode(grid, name, table, control)
                    assert codec.mode(wire) == name
                    assert wire.startswith(codec.TAGS[name])
                    assert codec.decode(wire, table, control, size=side) == grid
                    charge = codec.ledger(wire, side)
                    assert charge["mode_tag_bits"] == len(codec.TAGS[name])
                    assert charge["boundary_flag_bits"] == 1
                    assert charge["boundary_bits"] == (len(boundary) if any(boundary) else 0)
                    assert charge["total_bits"] == len(wire) == sum(
                        v for k, v in charge.items() if k != "total_bits")


def test_shortest_contained_dyadic_cell_matches_exact_fraction_reference():
    rng = Random(14)
    for _ in range(6):
        grid = tuple(tuple(rng.randrange(2) for _ in range(16)) for _ in range(16))
        for name in codec.MODES:
            table = None if name == "KT3" else tuple(
                rng.randrange(32) for _ in range(codec.CONTEXTS[name]))
            for control in (False, True):
                low, high = _interval(grid, name, table, control)
                wire = codec.encode(grid, name, table, control)
                length = codec.ledger(wire)["arithmetic_bits"]
                emitted = int(wire[-length:], 2)
                assert Fraction(emitted, 1 << length) >= low
                assert Fraction(emitted + 1, 1 << length) <= high
                assert _earliest_cell(low, high, length) == emitted
                assert _earliest_cell(low, high, length-1) is None


def test_context_numbering_and_missing_neighbor_defaults():
    # Every possible first plaquette plus independent upper-right bit.
    for a, b, c, d, ur in product(range(2), repeat=5):
        grid = ((a,b,ur,0),(c,d,0,0),(0,0,0,0),(0,0,0,0))
        h, v = a^b, a^c
        y = a^b^c^d
        assert next(codec.context_symbols(grid, 1)) == (0, y)
        assert next(codec.context_symbols(grid, 3)) == (h+v, y)
        assert next(codec.context_symbols(grid, 4)) == (2*h+v, y)
        assert next(codec.context_symbols(grid, 24)) == (
            8*(h+v) + 4*(b^ur) + 2*a, y)
    grid = ((1,0,1,0),(0,1,1,1),(1,0,0,1),(0,1,1,0))
    symbols = tuple(codec.context_symbols(grid, 24))
    previous_d = 0
    for p, (c, y) in enumerate(symbols):
        i, j = divmod(p, 3)
        i, j = i+1, j+1
        if j == 1:
            previous_d = 0
        a,b,l = grid[i-1][j-1],grid[i-1][j],grid[i][j-1]
        h, v = a^b, a^l
        ur = b ^ grid[i-1][j+1] if j+1 < 4 else 0
        assert c == 8*(h+v) + 4*ur + 2*a + previous_d
        assert y == a^b^l^grid[i][j]
        previous_d = y
    counts = codec.context_counts(grid, 24)
    assert sum(sum(x) for x in counts) == 9
    assert codec.context_counts(grid, 24, force_single=True)[0] == codec.context_counts(grid, 1)[0]
    assert all(x == (0,0) for x in codec.context_counts(grid, 24, force_single=True)[1:])


def test_kt_prior_is_symmetric_and_adapts_in_both_directions():
    n = 225
    counts = [[1,1] for _ in range(3)]
    all_zeros = codec._encode_arithmetic(((2,0) for _ in range(n)), counts, True)
    assert counts[2] == [1+2*n,1]
    counts = [[1,1] for _ in range(3)]
    all_ones = codec._encode_arithmetic(((2,1) for _ in range(n)), counts, True)
    assert counts[2] == [1,1+2*n]
    assert all_zeros == "0"*len(all_zeros)
    assert all_ones == "1"*len(all_ones)
    assert len(all_zeros) == len(all_ones)


def test_invalid_wires_and_parameters():
    g = ((0,)*16,)*16
    for invalid in ("", "0", "0000", "00000", "00010", "000110", "00001",
                    "0010101", "000001" + "0"*32, "000002"):
        with pytest.raises(ValueError):
            codec.decode(invalid)
    with pytest.raises(ValueError, match="five-bit"):
        codec.encode(g, "Frozen3", [1,2,32])
    with pytest.raises(ValueError, match="five-bit"):
        codec.encode(g, "Frozen3", [1,2])
    with pytest.raises(ValueError, match="requires"):
        codec.encode(g, "Frozen3")
    with pytest.raises(ValueError, match="no transmitted"):
        codec.encode(g, "KT3", [0,0,0])
    # This payload's one-bit cell crosses every final KT interval.
    with pytest.raises(ValueError, match="crosses"):
        codec.decode("0000000")
