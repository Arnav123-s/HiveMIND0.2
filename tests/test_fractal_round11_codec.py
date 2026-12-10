"""Independent references for causal boundary cells and persistent interior KT."""
from fractions import Fraction
from random import Random

import pytest

from training.fractal import round7_codec as old
from training.fractal import round10_codec as prior
from training.fractal import round11_codec as codec


def grid(side, seed):
    rng = Random(seed)
    return tuple(tuple(rng.randrange(2) for _ in range(side)) for _ in range(side))


def test_boundary_reference_and_line_local_resets():
    # Deliberately independent rational intervals: the second line cannot
    # inherit either previous symbol or transition counts from the first.
    boundary = (1, 0, 0, 0, 1, 1, 0)
    low, high = Fraction(0), Fraction(1)
    for line in (boundary[:4], boundary[4:]):
        visits = [[0, 0], [0, 0]]
        for i, bit in enumerate(line):
            if i == 0:
                probability_zero = Fraction(1, 2)
            else:
                pair = visits[line[i-1]]
                probability_zero = Fraction(2*pair[0]+1, 2*sum(pair)+2)
                pair[bit] += 1
            split = low + (high-low)*probability_zero
            if bit:
                low = split
            else:
                high = split
    wire = codec.boundary_cell(boundary, 4)
    _assert_shortest(wire, low, high)
    lo, hi, denominator = codec.boundary_interval(boundary, 4)
    assert Fraction(lo, denominator) == low
    assert Fraction(hi, denominator) == high


def _assert_shortest(wire, low, high):
    width = len(wire)
    k = int(wire, 2)
    assert Fraction(k, 1 << width) >= low
    assert Fraction(k+1, 1 << width) <= high
    earliest = -(-low.numerator * (1 << width) // low.denominator)
    assert k == earliest
    shorter = -(-low.numerator * (1 << (width-1)) // low.denominator)
    assert Fraction(shorter+1, 1 << (width-1)) > high


@pytest.mark.parametrize("side", (4, 8, 16, 32))
def test_every_mode_roundtrips_and_reconciles_explicit_fields(side):
    n = (side-1)**2
    for g in (grid(side, 9), old.reconstruct((0,)*(2*side-1), (0, n-1), side)):
        boundary, _ = old.transform(g)
        for name in codec.MODES:
            table = tuple(range(codec.CONTEXTS[name])) if name in codec.TABLE_MODE else None
            supplied = codec.fresh_weights() if name == 'StreamKT24' else None
            choices = ('coded', 'raw' if any(boundary) else 'zero') if supplied else ('coded',)
            for choice in choices:
                pre = None if supplied is None else [p[:] for p in supplied]
                consumer = None if supplied is None else [p[:] for p in supplied]
                wire = codec.encode(g, name, table, supplied, choice)
                assert codec.mode(wire) == name
                assert codec.boundary_mode(wire) == choice
                assert codec.decode(wire, table, consumer, size=side) == g
                assert consumer == supplied
                ledger = codec.ledger(wire, g, table, pre)
                expected = (len(codec.boundary_cell(boundary, side)) if choice == 'coded'
                            else 2*side-1 if choice == 'raw' else 0)
                assert ledger['boundary_bits'] == expected
                assert ledger['mode_tag_bits'] == len(codec.TAGS[name])
                assert ledger['boundary_flag_bits'] == (len(codec.ESCAPES[choice]) if supplied else 0)
                assert ledger['total_bits'] == len(wire) == sum(v for k, v in ledger.items() if k != 'total_bits')
                # Non-StreamKT records never consume or require weights.
                if supplied:
                    assert supplied != pre
                    previous_counts = prior.context_counts(g, 24)
                    assert supplied == [[a+2*n for a, n in zip(p, counts)] for p, counts in zip(pre, previous_counts)]


def test_joint_cell_matches_independent_exact_reference():
    g = grid(8, 99)
    boundary, _ = old.transform(g)
    enc = codec.fresh_weights()
    for _ in range(3):
        codec.encode(g, 'StreamKT24', weights=enc)
    initial = [p[:] for p in enc]
    wire = codec.encode(g, 'StreamKT24', weights=enc)
    # Rebuild the boundary probabilities and interior exact KT updates with
    # Fraction, not the codec's integer interval implementation.
    low, high = Fraction(0), Fraction(1)
    for line in (boundary[:8], boundary[8:]):
        previous, transitions = None, [[1, 1], [1, 1]]
        for symbol in line:
            pair = [1, 1] if previous is None else transitions[previous]
            split = low + (high-low)*Fraction(pair[0], sum(pair))
            if symbol:
                low = split
            else:
                high = split
            pair[symbol] += 2
            previous = symbol
    for context, d in prior.context_symbols(g, 24):
        pair = initial[context]
        split = low + (high-low)*Fraction(pair[0], sum(pair))
        if d:
            low = split
        else:
            high = split
        pair[d] += 2
    _assert_shortest(wire[len(codec.TAGS['StreamKT24'])+2:], low, high)
    assert initial == enc


def test_persistence_not_per_record_and_pricing_optimized_equals_full_encode():
    # Interpose an unrelated record, retaining the same counting state. The
    # same input must produce different bytes under the changed causal prior.
    g = grid(16, 7)
    state = codec.fresh_weights()
    first = codec.best_counting_record(g, state)
    prev = [p[:] for p in state]
    unrelated = codec.encode(grid(16, 8), 'CodedKT3')
    assert codec.decode(unrelated) == grid(16, 8)
    assert state == prev
    b, _ = old.transform(g)
    alternatives = [codec.encode(g, 'StreamKT24', weights=[p[:] for p in state], boundary_mode=choice)
                    for choice in ('raw' if any(b) else 'zero', 'coded')]
    second = codec.counting_candidate(b, tuple(prior.context_symbols(g, 24)), state, codec.boundary_interval(b))
    assert second == min(alternatives, key=lambda r: (len(r), r))
    assert len(second) < len(first)
    assert first != second
    inverse = codec.fresh_weights()
    assert codec.decode(first, weights=inverse) == g
    assert inverse == prev
    assert codec.decode(second, weights=inverse) == g
    assert state == inverse
    visits = codec.visit_counts(state)
    assert sum(sum(p) for p in visits) == 450
    assert visits == tuple(tuple(2*v for v in p) for p in prior.context_counts(g, 24))


def test_bad_frame_or_parameters_rejected_without_state_mutation():
    g = ((0,)*16,)*16
    w = codec.fresh_weights()
    for r in ('', '00001', '000010', '0000111', '00001111', '000011110',
              '00001110', '000011101', '000011110'+'0'*31+'0', '0000111112'):
        with pytest.raises(ValueError):
            codec.decode(r, weights=w)
        assert w == codec.fresh_weights()
    with pytest.raises(ValueError, match='weights'):
        codec.encode(g, 'StreamKT24')
    with pytest.raises(ValueError, match='weights'):
        codec.encode(g, 'StreamKT24', weights=[[1,1]]*24)
    with pytest.raises(ValueError, match='weights'):
        codec.encode(g, 'StreamKT24', weights=[[2,1] for _ in range(24)])
    with pytest.raises(ValueError, match='table'):
        codec.encode(g, 'StreamKT24', table=[1]*24, weights=w)
    with pytest.raises(ValueError, match='boundary'):
        codec.encode(g, 'StreamKT24', weights=w, boundary_mode='raw')
    with pytest.raises(ValueError, match='boundary'):
        codec.encode(grid(16,5), 'StreamKT24', weights=w, boundary_mode='zero')
    assert w == codec.fresh_weights()
