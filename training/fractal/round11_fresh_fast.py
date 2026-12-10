"""Measurement-only exact native acceleration for the frozen round-11 experiment.

Enumerates every original history using GMP integers (no estimates). The
static menu, subset history meaning, floor, fee optimization, tie-break,
wire encoder/decoder and evaluator otherwise remain the original ones.
"""
from __future__ import annotations
import ctypes as C
from array import array
from contextlib import contextmanager
import hashlib
import importlib.util
import sysconfig
import os
from pathlib import Path
import subprocess
import tempfile
from functools import lru_cache

from . import round10_codec, round7_codec, round11_codec
from . import round11_allocate as allocator
from .round6_part_b import Option

_ORIGINAL_DP = allocator._fixed_table_dp


@lru_cache(maxsize=1)
def _library():
    source = Path(__file__).with_suffix(".cpp")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    lib = Path(tempfile.gettempdir()) / f"r11fresh_{digest}.so"
    if not lib.exists():
        temp = lib.with_name(lib.name + f".{os.getpid()}")
        subprocess.run(["g++", "-std=c++17", "-O3", "-shared", "-fPIC",
                        "-I"+sysconfig.get_path("include"), str(source), "-o", str(temp), "-lgmpxx", "-lgmp"], check=True)
        os.replace(temp, lib)
    dll=C.CDLL(str(lib))
    dll.price_history_rows.argtypes = [
        C.POINTER(C.c_ushort), C.c_int, C.c_int, C.POINTER(C.c_ubyte),
        C.c_int, C.POINTER(C.c_ubyte), C.c_int,
        C.c_char_p, C.c_char_p, C.c_char_p, C.c_int, C.c_void_p, C.c_int]
    dll.price_history_rows.restype = C.c_int
    dll.fixed_dp.argtypes = [C.c_int]*3 + [C.POINTER(C.c_int)]*6 + [C.POINTER(C.c_uint64)]*2
    dll.fixed_dp.restype = C.c_int
    return dll


def counting_candidates(stream, *, persistent_boundary=False, force_single=False):
    """Byte-exact native implementation of round11_allocate.counting_candidates."""
    dll = _library()
    columns = 50 if persistent_boundary else 48
    history = array("H", [1]*columns)
    rows=[]
    remaining=sum(label=="jagged" for label,_ in stream)
    n=1
    for label,grid in stream:
        if label!="jagged":
            rows.append({})
            continue
        remaining -= 1
        symbols=tuple(round10_codec.context_symbols(grid,24,force_single=force_single))
        boundary, _=round7_codec.transform(grid)
        chain=round11_codec.boundary_interval(boundary)
        counts=[0]*columns
        sym = bytes(2*c+d for c,d in symbols)
        for p in sym: counts[p]+=2
        if persistent_boundary:
            counts[48:]=[2*boundary[1:].count(bit) for bit in (0,1)]
        assert len(history)==n*columns
        prior=(C.c_ushort * len(history)).from_buffer(history)
        raw=C.create_string_buffer(n*259)
        code=dll.price_history_rows(
            prior,n,columns,(C.c_ubyte*len(sym)).from_buffer_copy(sym),len(sym),
            (C.c_ubyte*len(boundary))(*boundary),len(boundary),
            *(str(v).encode() for v in chain),int(persistent_boundary),raw,259)
        if code: raise RuntimeError(f"native candidate price error {code}")
        del prior
        buf=memoryview(raw).cast("B")
        opts={}
        for h in range(n):
            rec=bytes(buf[h*259:(h+1)*259]).split(b"\0",1)[0].decode()
            if rec:
                mode="StreamKT24Boundary" if rec.startswith("011000000") else "StreamKT24"
                opts[h]=Option(mode,rec,tuple(range(5)))
        rows.append(opts)
        if remaining:
            history.extend(array("H",(v+counts[i%columns] for i,v in enumerate(history))))
            n*=2
    return allocator.CountingCandidates(rows)


def _native_fixed_table_dp(choices,labels,rows,counting,full_score,max_loss,width):
    """Exact same DP as frozen Python on the parity/jagged stream geometry."""
    if (set(labels)-{"parity","jagged"} or len(rows)*width>128 or counting is None
            or full_score!=5):
        return _ORIGINAL_DP(choices,labels,rows,counting,full_score,max_loss,width)
    # Cache only immutable priced row lengths for this CountingCandidates.
    if not hasattr(counting,"_native_layout"):
        offsets=[]
        bits=[]
        n=1
        for slot,label in enumerate(labels):
            if label=="jagged":
                offsets.append(len(bits))
                opt=counting[slot]
                bits.extend(opt[h].bits if h in opt else -1 for h in range(n))
                n*=2
            else:
                offsets.append(-1)
        counting._native_layout=((C.c_int*len(offsets))(*offsets),
                                 (C.c_int*len(bits))(*bits))
    count_offset,count_bits=counting._native_layout
    offsets=[0]
    opts=[]
    for slot in choices:
        for opt in slot: opts.extend(opt)
        offsets.append(len(opts)//3)
    result_cost=(C.c_int*(max_loss+1))()
    result_low=(C.c_uint64*(max_loss+1))()
    result_high=(C.c_uint64*(max_loss+1))()
    code=_library().fixed_dp(
        len(rows),width,max_loss,
        (C.c_int*len(offsets))(*offsets),(C.c_int*len(opts))(*opts),
        count_offset,count_bits,(C.c_int*len(rows))(*map(len,rows)),
        result_cost,result_low,result_high)
    if code: raise RuntimeError(f"native fixed DP error {code}")
    return {(loss,0):(cost, int(result_low[loss])|(int(result_high[loss])<<64))
            for loss,cost in enumerate(result_cost) if cost>=0}


@lru_cache(maxsize=1)
def _python_extension():
    dll=_library()
    spec=importlib.util.spec_from_file_location("_r11native", dll._name)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextmanager
def accelerated_allocator():
    """Temporarily substitute the same fixed-table DP with native integers."""
    from . import round9_codec
    old=allocator._fixed_table_dp
    old_hybrid=round9_codec.hybrid_bits
    allocator._fixed_table_dp=_native_fixed_table_dp
    round9_codec.hybrid_bits=_python_extension().hybrid_bits
    try:
        yield
    finally:
        allocator._fixed_table_dp=old
        round9_codec.hybrid_bits=old_hybrid
