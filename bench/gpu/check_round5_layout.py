#!/usr/bin/env python3
"""Independent host-side checks for round-5 staging and epilogue addressing.

Does not execute ldmatrix, BMMA, or any GPU instructions. The original
check_layout.py and the GPU reference/test cases remain unchanged.
"""
from check_layout import MASK, TILE, STAGE, bits, slot

THREADS = 128
WARP_TILE = 64


def stage_rows(values, k):
    shared = [[0] * (TILE * STAGE) for _ in range(2)]
    out = [0] * TILE
    buffer = 1
    for next_k in range(0, k + STAGE * 128, STAGE * 128):
        for s in range(STAGE):
            if next_k < k:
                for tid in range(THREADS):
                    row, slice_ = divmod(tid + s * THREADS, STAGE)
                    shared[buffer ^ 1][slot(row, slice_)] = (
                        values[row] >> (next_k + 128 * slice_)
                    ) & MASK
            if next_k:
                for warp_row in range(0, TILE, WARP_TILE):
                    for half in (0, 32):
                        for lane in range(32):
                            row = warp_row + half + lane
                            out[row] |= shared[buffer][slot(row, s)] << (
                                next_k - STAGE * 128 + s * 128
                            )
        if next_k < k:
            buffer ^= 1
    return out


def scratch_offset(r, c):
    return ((r // 8) * (TILE // 8) + c // 8) * 64 + (
        ((r % 8) * 8 + c % 8) ^ (((c // 8) & 3) * 8)
    )


def check_addresses():
    written = {}
    for s in range(STAGE):
        for tid in range(0, THREADS, 8):
            slots = [slot(*divmod(t + s * THREADS, STAGE)) for t in range(tid, tid + 8)]
            assert len({x % 8 for x in slots}) == 8
    for s in range(STAGE):
        for r in range(0, TILE, 8):
            assert len({slot(r + lane, s) % 8 for lane in range(8)}) == 8
    for tid in range(THREADS):
        warp, lane = divmod(tid, 32)
        wr, wc = (warp // 2) * WARP_TILE, (warp % 2) * WARP_TILE
        tile0 = ((wr // 8) * (TILE // 8) + wc // 8) * 64
        for i in range(8):
            for j in range(8):
                offset = tile0 + (i * (TILE // 8) + j) * 64 + ((lane * 2) ^ ((j & 3) * 8))
                r, c = wr + i * 8 + lane // 4, wc + j * 8 + (lane % 4) * 2
                for e in range(2):
                    assert offset + e not in written
                    written[offset + e] = (r, c + e)
    assert set(written) == set(range(TILE * TILE))
    read = set()
    for tid in range(THREADS):
        col = (tid % 32) * 4
        for r in range(tid // 32, TILE, THREADS // 32):
            offset = scratch_offset(r, col)
            for e in range(4):
                assert written[offset + e] == (r, col + e)
                read.add(offset + e)
    assert read == set(written)
    for r in range(TILE):
        for c in range(0, TILE, 32):
            assert len({scratch_offset(r, c + i * 4) // 4 % 8 for i in range(8)}) == 8
    print("Round 5: operand bank quartets, scratch bijection and epilogue bank quartets PASS")
    return written


if __name__ == "__main__":
    written = check_addresses()
    for k in (128, 256, 384, 512, 640, 1024, 4096):
        for pattern in ("random", "zero", "one", "checker", "single"):
            a, b = (bits(TILE, k, pattern, side) for side in (False, True))
            aa, bb = stage_rows(a, k), stage_rows(b, k)
            assert aa == a and bb == b
            scratch = [(aa[r] ^ bb[c]).bit_count() for r, c in
                       (written[offset] for offset in range(TILE * TILE))]
            rows, cols = [x.bit_count() for x in a], [x.bit_count() for x in b]
            for tid in range(THREADS):
                col = (tid % 32) * 4
                for r in range(tid // 32, TILE, THREADS // 32):
                    ra = rows[(r & ~3) + ((tid // 32) & 3)]
                    for e in range(4):
                        got = (ra + cols[col + e] - scratch[scratch_offset(r, col) + e]) >> 1
                        assert got == (a[r] & b[col + e]).bit_count()
    print("Round 5: 70 staged-operand reconstructions, 35 full-tile AND recovery cases PASS (host only)")
