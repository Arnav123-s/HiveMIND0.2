#!/usr/bin/env python3
"""Host model for the round-8 quad reduction and shared-to-global packing."""
from check_layout import bits

TILE = 128


def pack_tile(a, b, thresh):
    shared = [None] * (TILE * 4)
    for warp in range(4):
        wr, wc = (warp // 2) * 64, (warp % 2) * 64
        for row in range(8):
            for i in range(8):
                r = wr + row + 8 * i
                lanes = [[0, 0] for _ in range(4)]
                for q in range(4):
                    for j in range(8):
                        c = wc + 2 * q + 8 * j
                        pair = 0
                        for e in range(2):
                            x = (a[r].bit_count() + b[c+e].bit_count()
                                 - (a[r] ^ b[c+e]).bit_count()) >> 1
                            pair |= int(x >= thresh) << e
                        lanes[q][j//4] |= pair << (8*(j%4)+2*q)
                for step in (1, 2):
                    lanes = [[x | y for x, y in zip(lanes[q], lanes[q ^ step])]
                             for q in range(4)]
                assert all(v == lanes[0] for v in lanes)
                slot = 4*r + wc//32
                assert shared[slot:slot+2] == [None, None]
                shared[slot:slot+2] = lanes[0]
    assert all(v is not None for v in shared)
    # The 128 threads each read/write a contiguous 16-byte row vector.
    for tid in range(128):
        for c in range(128):
            got = (shared[4*tid+c//32] >> (c%32)) & 1
            assert got == int((a[tid] & b[c]).bit_count() >= thresh)


if __name__ == "__main__":
    cases = 0
    for k in (128, 256, 384, 512, 640, 1024, 4096):
        for pattern in ("random", "zero", "one", "checker", "single"):
            a, b = (bits(TILE, k, pattern, side) for side in (False, True))
            for thresh in (-1, 0, 1, k//4, k//2, k, k+1):
                pack_tile(a, b, thresh)
                cases += 1
    print(f"Round 8: {cases}/{cases} packed host cases PASS")
