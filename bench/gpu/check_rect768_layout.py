#!/usr/bin/env python3
"""Host-only check of the fixed three-stage operand layout and swath."""
from check_layout import bits, MASK
from check_round8_layout import pack_tile


def slot(r, c):
    return 2*r + (c ^ ((r >> 2) & 1))


def stage(values):
    shared = [[None]*256 for _ in range(2)]
    def publish(buf, base):
        for tid in range(128):
            row, c = divmod(tid, 2)
            for off in (0, 64):
                r = row + off
                shared[buf][slot(r, c)] = (values[r] >> (base+128*c)) & MASK
    publish(0, 0)
    restored = [0]*128
    for st in range(3):
        buf = st % 2
        if st < 2:
            publish(buf ^ 1, (st+1)*256)
        for r in range(128):
            for c in range(2):
                restored[r] |= shared[buf][slot(r,c)] << (256*st+128*c)
    return restored


if __name__ == "__main__":
    assert len({slot(r,c) for r in range(128) for c in range(2)}) == 256
    for r in range(0,128,8):
        for c in range(2):
            assert len({slot(i,c)%8 for i in range(r,r+8)}) == 8
    for tid in range(0,128,8):
        assert len({slot(*divmod(i,2))%8 for i in range(tid,tid+8)}) == 8
    for mt,nt in [(48,6),(48,24),(3,9)]:
        group = min(8,nt)
        mapped = []
        for linear in range(mt*nt):
            first = linear//(group*mt)*group
            width = min(group,nt-first)
            within = linear%(group*mt)
            mapped.append((within//width,first+within%width))
        assert mapped == [(r,c) for first in range(0,nt,group)
                          for r in range(mt) for c in range(first,min(first+group,nt))]
    cases = 0
    for pattern in ("random","zero","one","checker","single"):
        a,b = (bits(128,768,pattern,side) for side in (False,True))
        aa,bb = stage(a),stage(b)
        assert aa == a and bb == b
        for t in (-1,0,1,192,384,768,769):
            pack_tile(aa,bb,t)
            cases += 1
    print(f"Rect768: 3 swath layouts, 10 operand reconstructions, {cases}/{cases} packed host cases PASS")
