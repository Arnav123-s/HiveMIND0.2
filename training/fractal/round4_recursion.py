"""One second-level parity sieve measurement on structured exceptions."""

from random import Random

from .round2_pyramid import parity_generators
from .round2_sieve import parity_grid
from .round4_codec import (
    decode_addressed,
    decode_rule,
    encode_addressed,
    encode_rule,
    encode_streamed,
    reconstruct,
)


L = 32
BLOCK_SIZE = 16
BLOCK_ORIGIN = (16, 0)
SEED = 2026121404


def _extract(grid, row, col):
    return tuple(
        grid[i][col:col + BLOCK_SIZE] for i in range(row, row + BLOCK_SIZE)
    )


def _embed(block):
    """Embed at the fixed, externally known origin; all other cells are zero."""
    row, col = BLOCK_ORIGIN
    return tuple(
        tuple(block[i - row][j - col]
              if row <= i < row + BLOCK_SIZE and col <= j < col + BLOCK_SIZE
              else 0 for j in range(L))
        for i in range(L)
    )


def _xor_grid(a, b):
    return tuple(tuple(x ^ y for x, y in zip(ar, br)) for ar, br in zip(a, b))


def run() -> dict:
    """Certify blocks of the *indicator*, and compare actual exact payloads.

    The global flat list contains index and replacement value, as in the
    independent-exception experiment. The recursive representation instead
    regenerates the binary flip mask. Its origin and the zero background are
    fixed for this one probe, not additional stored state.
    """
    rng = Random(SEED)
    base = parity_grid(rng, L)
    block = parity_grid(rng, BLOCK_SIZE)
    indicator = _embed(block)
    target = _xor_grid(base, indicator)
    row, col = BLOCK_ORIGIN

    blocks = []
    for i in range(0, L, BLOCK_SIZE):
        for j in range(0, L, BLOCK_SIZE):
            candidate = _extract(indicator, i, j)
            blocks.append({
                "origin": [i, j],
                "ones": sum(map(sum, candidate)),
                "certified": parity_generators(candidate) is not None,
            })
    certified = next(b["certified"] for b in blocks if b["origin"] == [row, col])

    base_rule = encode_rule(base)
    block_rule = encode_rule(_extract(indicator, row, col))
    decoded_indicator = _embed(decode_rule(BLOCK_SIZE, block_rule))
    recursive_target = _xor_grid(decode_rule(L, base_rule), decoded_indicator)

    entries = tuple(
        (i * L + j, target[i][j]) for i in range(L) for j in range(L)
        if indicator[i][j]
    )
    addressed = encode_addressed(L, entries)
    streamed = encode_streamed(L, entries)
    local = tuple(
        (i * BLOCK_SIZE + j, target[row + i][col + j])
        for i in range(BLOCK_SIZE) for j in range(BLOCK_SIZE) if block[i][j]
    )
    local_addressed = encode_addressed(BLOCK_SIZE, local)
    # Also check the optional local flat-list representation actually decodes.
    local_exact = decode_addressed(BLOCK_SIZE, local_addressed) == local

    return {
        "L": L,
        "N": L * L,
        "block_size": BLOCK_SIZE,
        "seed": SEED,
        "block_origin": list(BLOCK_ORIGIN),
        "k": len(entries),
        "whole_indicator_certified": parity_generators(indicator) is not None,
        "sieve_certifies_structured_block": certified,
        "sieve_blocks": blocks,
        "block_rule_bits": len(block_rule),
        "flat_addressed_bits": len(addressed),
        "saving_bits": len(addressed) - len(block_rule),
        "flat_addressed_local_bits": len(local_addressed),
        "saving_local_bits": len(local_addressed) - len(block_rule),
        "flat_streamed_bits": len(streamed),
        "saving_streamed_bits": len(streamed) - len(block_rule),
        "base_rule_bits": len(base_rule),
        "recursive_total_bits": len(base_rule) + len(block_rule),
        "flat_addressed_total_bits": len(base_rule) + len(addressed),
        "flat_streamed_total_bits": len(base_rule) + len(streamed),
        "reconstruction_exact": recursive_target == target,
        "indicator_reconstruction_exact": decoded_indicator == indicator,
        "addressed_reconstruction_exact": reconstruct(L, base_rule, addressed, "addressed") == target,
        "streamed_reconstruction_exact": reconstruct(L, base_rule, streamed, "streamed") == target,
        "local_addressed_entries_exact": local_exact,
        "block_location_bits": 0,
        "location_bits_if_unknown": ((L // BLOCK_SIZE) ** 2 - 1).bit_length(),
        "framing": (
            "The block origin is fixed; outside it the indicator is zero. "
            "The flat encodings retain a replacement value bit per exception. "
            "The optional local flat list assumes the same known origin."
        ),
    }
