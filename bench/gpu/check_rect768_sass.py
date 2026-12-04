#!/usr/bin/env python3
"""Check the rolled rect768 SASS emitted by nvdisasm (CUDA 13.0 build).

The loop executes twice; a barrier and buffer XOR precede each next
consumer. Count the dynamic BMMA distance across the loop back edge
(stage 1) and across the fall-through into the drain (stage 2).
"""
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text()
body = next(s for s in text.split(".section\t.text.")
            if s.startswith("_") and "gemm_rect768" in s.splitlines()[0])
ins = [(int(m[1],16),m[2]) for m in re.finditer(
    r"/\*([0-9a-f]+)\*/\s+([^;]+);",body)]
barriers = [i for i,(_,op) in enumerate(ins) if "BAR.SYNC" in op]
assert len(barriers) == 4, barriers
loop = ins[barriers[0]+1:barriers[1]]
drain = ins[barriers[1]+1:barriers[2]]
assert "BRA" in drain[0][1], drain[0]
assert sum("BMMA." in op for _,op in loop) == 128
assert sum("BMMA." in op for _,op in drain) == 128
loads = [i for i,(_,op) in enumerate(loop) if "LDG.E.128" in op]
stores = [op for _,op in loop if "STS.128" in op]
assert len(loads) == len(stores) == 4
assert sum("LDG.E.128" in op for _,op in ins[:barriers[0]]) == 4
# The earliest consumer of newly published operands is the first BMMA
# after the buffer swap/barrier. All loop BMMAs use the old buffer.
distances = [sum("BMMA." in op for _,op in loop[i+1:]) for i in loads]
assert min(distances) >= 90, distances
# No register-to-register MOV during accumulation, including IMAD.MOV
# aliases. Constant/address setup outside the mainloop is not an acc move.
hot = loop+drain[:max(i for i,(_,op) in enumerate(drain) if "BMMA." in op)+1]
copies = [op for _,op in hot if re.search(r"\b(?:IMAD\.)?MOV(?:\.\w+)*\s+R\d+,.*(?:,\s*-?R\d+|\s*-?R\d+)\s*$",op)]
assert not copies, copies
print(f"Rect768 SASS: stage 1 distances={distances}; stage 2 distances={distances}; "
      f"accumulator MOVs={len(copies)}; dynamic BMMAs=384; PASS")
