"""Hybrid-search invariants independent of the round-8 fixtures."""
from training.fractal import round7_codec as previous
from training.fractal import round8_codec as r8
from training.fractal import round9_codec as codec
from training.fractal.round9_search import select_flips


def test_selector_is_deterministic_and_prices_a_genuine_round_trip():
    grid = tuple(tuple((i % 3 == 0) ^ (j % 5 == 1) for j in range(16)) for i in range(16))
    corrupt = (5, 39, 67, 117, 172, 218)
    grid = r8.toggle_cells(grid, corrupt)
    flips = select_flips(grid)
    record = codec.encode_hybrid(grid, flips)
    boundary, defects = previous.transform(r8.toggle_cells(grid, flips))
    b_mask = sum(bit << i for i, bit in enumerate(boundary))
    d_mask = sum(1 << p for p in defects)
    assert tuple(sorted(set(flips))) == flips == select_flips(grid)
    assert codec.decode_hybrid(record, 16) == grid
    assert len(record) == codec.hybrid_bits(b_mask, d_mask, len(flips), 16)
    assert len(record) <= len(codec.encode_hybrid(grid, corrupt))
    assert len(record) < len(codec.encode_hybrid(grid, ()))


def test_complement_exception_seed_is_not_discarded():
    # F=all positions has zero list payload, not 2,048 flat address bits.
    # It restores the all-zero boundary while preserving the nonflat D;
    # the extra gamma-count bits are still charged.
    base = tuple(tuple(int(4 <= i <= 7 and 4 <= j <= 7)
                       for j in range(16)) for i in range(16))
    grid = r8.toggle_cells(base, tuple(range(256)))
    empty_record = codec.encode_hybrid(grid, ())
    complement_record = codec.encode_hybrid(grid, tuple(range(256)))
    assert len(complement_record) < len(empty_record)
    record = codec.encode_hybrid(grid, select_flips(grid))
    assert len(record) <= len(complement_record)
    assert codec.decode_hybrid(record, 16) == grid
