#!/usr/bin/env python3
"""Host-only checks for round-6 relative offsets, stage order and CTA mapping."""
from check_layout import bits, MASK, TILE, STAGE, slot

OPERAND = TILE * STAGE * 16
BUFFER = 2 * OPERAND

def check_offsets():
    for buffer in (0, BUFFER):
        for operand in (0, OPERAND):
            written = set()
            for tid in range(128):
                row, s = divmod(tid, 4)
                dst = buffer + operand + 16 * slot(row, s)
                for t in range(4):
                    offset = dst + 512 * t
                    assert offset == buffer + operand + 16 * slot(row + 32*t, s)
                    assert offset not in written
                    written.add(offset)
            assert len(written) == 512
            read = set()
            for row in range(TILE):
                addr = buffer + operand + 16*row
                for s in range(4):
                    assert addr == buffer + operand + 16*slot(row, s)
                    read.add(addr)
                    if s < 3:
                        addr ^= (0x820, 0x1860, 0x820)[s]
            assert written == read

def check_ctas():
    for m in range(1, 257):
        for n in (1, 2, 7, 32, 256):
            mapped = set()
            for linear in range(m*n):
                first = linear//(8*n)*8
                height = min(8, m-first)
                within = linear%(8*n)
                mapped.add((first+within%height, within//height))
            assert mapped == {(r,c) for r in range(m) for c in range(n)}

def stage(values, k):
    sm = [{}, {}]
    def publish(buf, base):
        for tid in range(128):
            row, s = divmod(tid,4)
            for t in range(4):
                sm[buf][slot(row,s)+32*t] = (values[row+32*t] >> (base+128*s)) & MASK
    publish(0, 0)
    restored = [0]*TILE
    for base in range(0,k,512):
        buf = (base//512)&1
        for s in range(4):
            if s == 3 and base+512 < k:
                publish(buf^1, base+512)
            for r in range(TILE):
                restored[r] |= sm[buf][slot(r,s)] << (base+128*s)
    return restored

def check_epilogue():
    outputs = set()
    for warp in range(4):
        for lane in range(32):
            for i in range(8):
                for j in range(8):
                    r = (warp//2)*64 + lane//4 + 8*i
                    c = (warp%2)*64 + 2*(lane%4) + 8*j
                    assert c%2 == 0
                    for e in range(2):
                        assert (r,c+e) not in outputs
                        outputs.add((r,c+e))
    assert len(outputs) == TILE*TILE

if __name__ == '__main__':
    check_offsets()
    check_ctas()
    check_epilogue()
    for k in (128,256,384,512,640,1024,4096):
        for pattern in ("random","zero","one","checker","single"):
            a,b = (bits(TILE,k,pattern,side) for side in (False,True))
            aa,bb = stage(a,k),stage(b,k)
            assert aa == a and bb == b
            for r in range(TILE):
                for c in range(TILE):
                    recovered = (a[r].bit_count()+b[c].bit_count()-(aa[r]^bb[c]).bit_count())>>1
                    assert recovered == (a[r]&b[c]).bit_count()
    print("Round 6: offsets, CTA raster, epilogue bijection, 70 operand reconstructions, 35 exact host cases PASS")
