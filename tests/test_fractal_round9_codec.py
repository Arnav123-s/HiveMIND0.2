"""Round 9's charged wires are real, independently decodable bit strings."""
from itertools import combinations
from math import comb
from random import Random

import pytest

from training.fractal import round2_sieve as repo
from training.fractal import round7_codec as old
from training.fractal import round9_codec as codec
from training.fractal.round6_part_b import gaps, rice_cost


def _toggle(grid, positions):
    size = len(grid)
    f = set(positions)
    return tuple(tuple(bit ^ int(i * size + j in f) for j, bit in enumerate(row))
                 for i, row in enumerate(grid))


def _mask(positions):
    return sum(1 << p for p in positions)


def test_enumerative_every_small_subset_and_integer_charge():
    for n in range(9):
        for count in range(n + 1):
            seen = set()
            for positions in combinations(range(n), count):
                payload = codec.encode_subset(positions, n)
                assert len(payload) == (comb(n, count) - 1).bit_length()
                assert codec.decode_subset(payload, n, count) == positions
                seen.add(payload)
            assert len(seen) == comb(n, count)
            assert codec.entropy_bits(n, count) == (comb(n, count) - 1).bit_length()
            if comb(n, count) < 1 << codec.entropy_bits(n, count):
                with pytest.raises(ValueError, match="rank outside"):
                    codec.decode_subset("1" * codec.entropy_bits(n, count), n, count)
    for n in (225, 256):
        rng = Random(n)
        for count in range(n + 1):
            positions = tuple(sorted(rng.sample(range(n), count)))
            payload = codec.encode_subset(positions, n)
            assert (len(payload), codec.decode_subset(payload, n, count)) == (
                (comb(n, count) - 1).bit_length(), positions)
    for bad in ((2, 1), (2, 2), (-1,), (3,)):
        with pytest.raises(ValueError):
            codec.encode_subset(bad, 3)


@pytest.mark.parametrize("side", [4, 8, 16, 32])
def test_pure_raw_and_hybrid_roundtrip_and_itemized_exact_charge(side):
    rng = Random(side)
    n = (side - 1) ** 2
    # Flat, Rice-favorable nearby defects, dense enumerative extremes, and
    # arbitrary nonzero boundary. All bases arise via inverse transform.
    for d in ((), (0,), (n - 1,), tuple(range(n)), tuple(range(n - 1)),
              tuple(sorted(rng.sample(range(n), n // 2)))):
        boundary = tuple(rng.randrange(2) for _ in range(2 * side - 1))
        for b in (boundary, (0,) * (2 * side - 1)):
            base = old.reconstruct(b, d, side)
            assert codec.encode_plaquette(base) == "00" + old.encode_plaquette(base)
            assert codec.decode_lossless(codec.encode_plaquette(base), side) == base
            assert len(codec.encode_raw(base)) == side * side + 2
            assert codec.decode_lossless(codec.encode_raw(base), side) == base
            for f in ((), (0,), tuple(range(side * side)),
                      tuple(sorted(rng.sample(range(side * side), 13)))):
                grid = _toggle(base, f)
                record = codec.encode_hybrid(grid, f)
                ledger = codec.hybrid_cost_ledger(grid, f)
                enc_charge = (comb(side * side, len(f)) - 1).bit_length()
                gamma_charge = 2 * (len(f) + 1).bit_length() - 1
                if d:
                    rice_charge = min(rice_cost(gaps(d), k) for k in range(8))
                    enum_charge = (comb(n, len(d)) - 1).bit_length()
                    pos_charge = min(3 + rice_charge, n.bit_length() + enum_charge)
                    base_charge = 3 + (2 * side - 1 if any(b) else 0) + 1 + pos_charge
                    assert ledger["defect_selector_bits"] == 1
                    assert ledger["rice_gap_payload_bits"] == rice_charge
                    assert ledger["enumerative_payload_bits"] == enum_charge
                    assert ledger["defect_mode"] == (
                        "rice" if 3 + rice_charge <= n.bit_length() + enum_charge else "enumerative")
                else:
                    base_charge = 2 + 2 * side - 1
                    assert ledger["defect_mode"] == "flat"
                assert ledger["base_bits"] == base_charge
                assert ledger["flip_count_bits"] == gamma_charge
                assert ledger["exception_payload_bits"] == enc_charge
                assert len(record) == ledger["total_bits"] == 2 + gamma_charge + base_charge + enc_charge
                assert len(record) == codec.hybrid_bits(
                    _mask(i for i, bit in enumerate(b) if bit), _mask(d), len(f), side)
                assert codec.mode(record, side) == "hybrid"
                assert codec.decode_hybrid(record, side) == grid
                assert codec.decode_lossless(record, side) == grid


def test_hybrid_malformed_rank_and_nonflat_payloads_rejected():
    side = 16
    n = (side - 1) ** 2
    zero = ((0,) * side,) * side
    flips = (2, 7)
    grid = _toggle(zero, flips)
    encoded = codec.encode_hybrid(grid, flips)
    width = codec.entropy_bits(side * side, len(flips))
    invalid_exception_rank = encoded[:-width] + "1" * width
    with pytest.raises(ValueError, match="rank outside"):
        codec.decode_hybrid(invalid_exception_rank, side)
    for malformed in ("", "01", "0100000", encoded[:-1], encoded + "2", "11" + "0" * 256):
        with pytest.raises(ValueError):
            codec.decode_hybrid(malformed, side)
    for f in ((-1,), (256,), (1, 1)):
        with pytest.raises(ValueError):
            codec.encode_hybrid(grid, f)
    # nonflat, zero boundary, enum selector; cardinality 224 needs 8 bits
    # and rank 225..255 is unused.
    enum_head = "1101"
    invalid_d = (
        enum_head + format(n - 1, "08b") + "1" * 8,
        enum_head + "0" * 8,
        enum_head + "1" * 8,
        enum_head + "0" * 7,
        "1100",      # Rice header without parameter
        "11000001",  # unterminated Rice word
        "10" + "0" * 30,
    )
    for malformed in invalid_d:
        with pytest.raises(ValueError):
            codec.decode_hybrid_base(malformed, side)


def test_fallback_ladder_exact_charges_and_all_possible_scale_zero_counts():
    side = 16
    assert tuple(codec.fallback_bits(side, i) for i in range(4)) == (10, 29, 81, 151)
    assert (5 ** 64 - 1).bit_length() == 149
    seen = set()
    for count in range(257):
        grid = tuple(tuple(int(i * side + j < count) for j in range(side)) for i in range(side))
        record = codec.encode_fallback(grid, 0)
        assert len(record) == 10
        assert codec.mode(record) == "fallback0"
        scale, decoded = codec.decode_fallback(record, side)
        assert scale == 0 and decoded.query(0, 0, 16)[0] == count
        seen.add(record)
    assert len(seen) == 257
    with pytest.raises(ValueError, match="outside range"):
        codec.decode_fallback("1" * 10, side)


@pytest.mark.parametrize("side", [4, 8, 16, 32])
def test_fallback_every_retained_count_and_identifiable_extra_count(side):
    rng = Random(side)
    checkerboard = tuple(tuple((i + j) % 2 for j in range(side)) for i in range(side))
    zero = ((0,) * side,) * side
    ones = ((1,) * side,) * side
    random_grid = tuple(tuple(rng.randrange(2) for _ in range(side)) for _ in range(side))
    for grid in (zero, ones, checkerboard, random_grid):
        for scale in range(min(4, side.bit_length())):
            record = codec.encode_fallback(grid, scale)
            assert len(record) == codec.fallback_bits(side, scale)
            assert codec.mode(record, side) == f"fallback{scale}"
            decoded_scale, decoded = codec.decode_fallback(record, side)
            assert decoded_scale == scale
            assert decoded == repo.FlatCountArray.from_grid(grid, side.bit_length() - 1 - scale)
            nominal, extra = codec.verify_fallback(grid, record)
            assert nominal == tuple(range(scale + 1))
            if grid in (zero, ones):
                assert extra == tuple(range(scale + 1, side.bit_length()))
            if grid == checkerboard:
                assert extra == ()
            for s in range(side.bit_length()):
                block = side >> s
                for i in range(0, side, block):
                    for j in range(0, side, block):
                        value = repo.recover_query(decoded, i, j, block)[0]
                        if s in nominal or s in extra:
                            assert value is not None
                        if value is not None:
                            assert value == repo.direct_count(grid, i, j, block)
            with pytest.raises(ValueError):
                codec.decode_lossless(record, side)
            if side == 16 and scale > 0:
                with pytest.raises(ValueError, match="outside range"):
                    codec.decode_fallback("10" + "1" * (len(record) - 2), side)


def test_mask_cost_evaluator_exhaustive_small_defect_universe():
    side = 4
    n = (side - 1) ** 2
    for mask in range(1 << n):
        positions = tuple(p for p in range(n) if mask >> p & 1)
        for boundary in ((0,) * (2 * side - 1), (1,) * (2 * side - 1)):
            grid = old.reconstruct(boundary, positions, side)
            encoded = codec.encode_hybrid_base(grid)
            assert codec.decode_hybrid_base(encoded, side) == grid
            assert len(encoded) == codec.hybrid_base_bits(
                _mask(i for i, bit in enumerate(boundary) if bit), mask, side)


def test_ten_bit_fallback_frame_cannot_alias_ten_bit_plaquette():
    side = 16
    grid = old.reconstruct((0,) * 31, (1,), side)
    pure = codec.encode_plaquette(grid)
    fallback = codec.encode_fallback(grid, 0)
    assert len(pure) == len(fallback) == 10
    assert pure[:2] == "00"
    assert fallback[0] == "1"
    assert codec.mode(pure) == "plaquette"
    assert codec.mode(fallback) == "fallback0"
    assert codec.decode_lossless(pure, side) == grid
    assert codec.decode_fallback(fallback, side)[0] == 0
