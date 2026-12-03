#!/usr/bin/env python3
"""CPU model of round-3 staging, fragment/output layout and XOR recovery.

This checks indexing and integer arithmetic, not CUDA execution or timing.
"""
import random

TILE, STAGE, THREADS = 128, 4, 512
MASK = (1 << 128) - 1


def slot(row, slice_):
    return slice_ * TILE + (row ^ (2 * slice_))


def check_banks():
    assert sorted(slot(r, s) for r in range(TILE) for s in range(STAGE)) == list(range(512))
    for t in range(0, THREADS, 8):
        assert len({slot(i // STAGE, i % STAGE) % 8 for i in range(t, t + 8)}) == 8
    for r in range(0, TILE, 8):
        for s in range(STAGE):
            assert len({slot(i, s) % 8 for i in range(r, r + 8)}) == 8


def staged_rows(values, k):
    out = [0] * TILE
    shared = [[0] * (TILE * STAGE) for _ in range(2)]

    def fill(buffer, base):
        for tid in range(THREADS):
            row, s = divmod(tid, STAGE)
            shared[buffer][slot(row, s)] = (values[row] >> (base + s * 128)) & MASK

    buffer = 0
    fill(buffer, 0)
    for base in range(0, k, STAGE * 128):
        if k == 4096 and base + STAGE * 128 < k:
            fill(buffer ^ 1, base + STAGE * 128)
        # ldmatrix.x4: 32 address lanes, four groups of eight rows.
        for warp_row in range(0, TILE, 32):
            for lane in range(32):
                row = warp_row + lane
                for s in range(STAGE):
                    out[row] |= shared[buffer][slot(row, s)] << (base + s * 128)
        if base + STAGE * 128 < k:
            buffer ^= 1
            if k != 4096:
                fill(buffer, base + STAGE * 128)
    return out


def positions():
    out = []
    for tid in range(THREADS):
        warp, lane = divmod(tid, 32)
        wr, wc = (warp // 4) * 32, (warp % 4) * 32
        for i in range(4):
            for j in range(4):
                for e in range(2):
                    out.append((wr + i * 8 + lane // 4, wc + j * 8 + (lane % 4) * 2 + e))
    assert len(out) == len(set(out)) == TILE * TILE
    return out


def bits(count, k, pattern, b):
    rng = random.Random(123 if b else 456)
    if pattern == 'random':
        return [rng.getrandbits(k) for _ in range(count)]
    if pattern == 'zero':
        return [0] * count
    if pattern == 'one':
        return [(1 << k) - 1] * count
    if pattern == 'checker':
        lo = int('55' * (k // 8), 16)
        hi = int('aa' * (k // 8), 16)
        return [lo if (r + b) & 1 else hi for r in range(count)]
    return [1 << ((r * 37 + (31 if b else 0)) % k) for r in range(count)]


def check(m, n, k, pattern, coords):
    a, b = bits(m, k, pattern, False), bits(n, k, pattern, True)
    rows, cols = [x.bit_count() for x in a], [x.bit_count() for x in b]
    aa = [staged_rows(a[i:i + TILE], k) for i in range(0, m, TILE)]
    bb = [staged_rows(b[i:i + TILE], k) for i in range(0, n, TILE)]
    mismatch = 0
    for i, av in enumerate(aa):
        for j, bv in enumerate(bb):
            for r, c in coords:
                rr, cc = i * TILE + r, j * TILE + c
                got = (rows[rr] + cols[cc] - (av[r] ^ bv[c]).bit_count()) >> 1
                mismatch += got != (a[rr] & b[cc]).bit_count()
    print(f'Host model {m}x{n}x{k} {pattern}: mismatches={mismatch}')
    assert mismatch == 0


if __name__ == '__main__':
    check_banks()
    coords = positions()
    for size in (128, 256, 512):
        for pattern in ('random', 'zero', 'one', 'checker', 'single'):
            check(size, size, size, pattern, coords)
    check(128, 256, 640, 'random', coords)
    for pattern in ('random', 'zero', 'one', 'checker', 'single'):
        check(128, 256, 4096, pattern, coords)
    check(4096, 4096, 4096, 'random', coords)
    print('Host layout/recovery PASS (not GPU correctness)')
