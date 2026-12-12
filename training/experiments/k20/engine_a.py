"""Packed Engine A. Compare the same native model with and without K20."""
import json
from pathlib import Path
import sys
import time

import torch

from model import memory
from p3_engine import P3Model
from suffix import apply, reference

LENGTH, SPLIT = 512, 480


class Reader:
    """One stream. Rebuild the prefix on a context slide or model replacement."""
    def __init__(self, net, enabled):
        self.net = net
        self.enabled = enabled
        self.reset()

    def reset(self):
        self.kv = self.history = None

    def prefill(self, x):
        self.reset()
        logits, self.kv = self.net._forward(x, make_cache=True)
        if self.enabled:
            self.history = x.clone()
            apply(self.history, logits)
        return logits

    def step(self, token, pos):
        if self.kv is None or pos != self.kv[0][0].size(-2) or pos >= LENGTH:
            raise ValueError("missing, stale or exhausted KV prefix")
        logits, self.kv = self.net._forward(token, self.kv, make_cache=True)
        if self.enabled:
            self.history = torch.cat((self.history, token), dim=1)
            apply(self.history, logits, pos)
        return logits


def identical(a, b):
    return torch.equal(a.view(torch.int32), b.view(torch.int32))


def compare_kv(a, b):
    assert len(a) == len(b) == 12
    for left, right in zip(a, b, strict=True):
        for l, r in zip(left, right, strict=True):
            assert identical(l, r), "packed A KV replay"


def reject_step(reader, token, pos):
    try:
        reader.step(token, pos)
    except ValueError:
        return
    raise AssertionError("stale position accepted")


def decode(reader, x):
    return torch.cat([reader.step(x[:, i:i+1], i) for i in range(SPLIT, LENGTH)], dim=1)


def timed(readers, operation, tokens):
    # All paths already warm. Each side leads twice, with no linear order trend.
    times = [[], []]
    for first in (0, 1, 1, 0):
        for side in (first, 1 - first):
            start = time.perf_counter()
            operation(readers[side])
            times[side].append(time.perf_counter() - start)
    a, b = map(sum, times)
    return dict(control_s=a, treatment_s=b, ratio=b/a, rounds=4,
                tokens_per_run=tokens, blocks_s=times)


def probe(net, x):
    readers = off, on = Reader(net, False), Reader(net, True)
    plain, actual = [r.prefill(x) for r in readers]
    assert torch.isfinite(actual).all()
    assert identical(actual, reference(x, plain.clone()))
    assert not identical(actual[:, SPLIT:], plain[:, SPLIT:]), "inactive decode fixture"
    compare_kv(on.kv, off.kv)
    for side, logits in enumerate((plain, actual)):
        logits.numpy().tofile(f"a{side}.bin")
    reject_step(on, x[:, :1], LENGTH)

    # Change a suffix at equal shape and install genuinely unrelated KV and byte state.
    future = x.clone()
    future[:, 496:] ^= 255
    altered = on.prefill(future)
    assert identical(actual[:, :496], altered[:, :496])
    assert not identical(actual[:, 496:], altered[:, 496:])
    assert torch.equal(on.history, future)
    assert not identical(on.kv[0][0], off.kv[0][0])
    on.reset()
    assert on.kv is None and on.history is None
    reject_step(on, x[:, SPLIT:SPLIT+1], SPLIT)
    assert identical(on.prefill(x), actual)
    compare_kv(on.kv, off.kv)

    prefill = timed(readers, lambda r: r.prefill(x), LENGTH)
    prefix_a, prefix_b = [r.prefill(x[:, :SPLIT]) for r in readers]
    assert identical(prefix_b, reference(x[:, :SPLIT], prefix_a.clone()))
    compare_kv(on.kv, off.kv)
    reject_step(on, x[:, :1], SPLIT - 1)

    # _forward uses torch.cat for new KV. Save immutable prefix references for
    # equally warm, matched-length replays, with each history append timed.
    prefixes = {r: (r.kv, r.history) for r in readers}

    def tail(reader):
        reader.kv, reader.history = prefixes[reader]
        return decode(reader, x)

    raw, added = map(tail, readers)
    assert identical(added, reference(x, raw.clone(), SPLIT))
    assert torch.equal(on.history, x)
    compare_kv(on.kv, off.kv)
    drift = max((full - torch.cat((head, end), dim=1)).abs().max().item()
                for full, head, end in ((actual, prefix_b, added), (plain, prefix_a, raw)))
    assert drift <= 1e-5, f"Engine A mixed-shape drift {drift}"
    timing = timed(readers, tail, LENGTH-SPLIT)
    dense = net.reference(x)
    assert dense.tobytes() == Path("torch0.bin").read_bytes()
    assert apply(x, torch.from_numpy(dense)).numpy().tobytes() == Path("torch1.bin").read_bytes()
    return dict(exact_dense=True, backend=net.actual_backend, exact_cache=True, causal=True, reset=True,
                max_error_L480=drift, prefill=prefill, decode=timing)


@torch.inference_mode()
def main(digest, side=None):
    x = torch.tensor(list(Path("tokens.bin").read_bytes()), dtype=torch.long)[None]
    assert x.shape == (1, LENGTH)
    with P3Model(Path("packed.bin"), Path("scales.json"), Path("shared.npz"),
                 expected_packed_sha256=digest) as net:
        if side is None:
            return probe(net, x)
        reader = Reader(net, bool(int(side)))
        reader.prefill(x)
        reader.prefill(x[:, :SPLIT])
        decode(reader, x)
        return memory()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Engine A checks require assertions")
    print(json.dumps(main(*sys.argv[1:]), allow_nan=False))
