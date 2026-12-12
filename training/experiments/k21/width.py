"""Width-768 preflight. One pinned CPU, two independent allocators, no held-out scores."""
from contextlib import ExitStack
import hashlib
import json
import math
import os
import select
from statistics import median
import subprocess
import sys
import time

from protocol import check, memory, ratio

# Arm that goes first in each matched pair. Include and retain both warmups.
TRAIN = (0, 1) + (0, 1, 1, 0) * 2
FORWARD = (0, 1) + (0, 1, 1, 0) * 8
BITS = 84_934_656
# Twenty 513-byte rows starting at 512*i in raw Emma, encoded as little-endian int64.
TAPE = "083905492fb716046233bafa184b3617adc208bcdb13594648ce055fb1419278"


def tensor_bytes(tr):
    """Distinct resident tensor storages reachable through the trainer, including gradients."""
    import torch
    sizes = {}

    def visit(obj):
        if torch.is_tensor(obj):
            storage = obj.untyped_storage()
            sizes[storage.data_ptr()] = storage.nbytes()
            if obj.is_leaf and obj.grad is not None:
                visit(obj.grad)
        elif isinstance(obj, torch.nn.Module):
            visit(tuple(obj.parameters()))
            visit(tuple(obj.buffers()))
        elif isinstance(obj, torch.optim.Optimizer):
            visit(obj.state_dict())
        elif isinstance(obj, (list, tuple, dict)):
            for item in (obj.values() if isinstance(obj, dict) else obj):
                visit(item)
    visit(vars(tr))
    return sum(sizes.values())


def reconstruct(m, tr, x):
    """Reinstall exactly one table at a time from packed switches and live row scales."""
    import numpy as np
    import torch
    digest = hashlib.sha256()
    before = m(x)
    check(torch.isfinite(before).all(), "full-width nonfinite logits")
    for layer, bits, a, b in zip(m.qlinears(), tr.bits, tr.alpha, tr.beta, strict=True):
        check(bits.dtype == torch.uint8 and bits.max() <= 1, "nonbinary table")
        packed = np.packbits(bits.numpy(), bitorder="big")
        digest.update(packed)
        decoded = torch.from_numpy(np.unpackbits(packed, bitorder="big")).view_as(bits)
        check(torch.equal(bits, decoded), "switch round trip")
        weight = a[:, None] * decoded.float() + b[:, None]
        check(torch.equal(layer.weight.view(torch.int32), weight.view(torch.int32)), "installed W")
        layer.weight.copy_(weight)
    check(torch.equal(before.view(torch.int32), m(x).view(torch.int32)), "reconstruction logits")
    future = x.clone()
    future[0, 407:] ^= 255
    future[1] ^= 255
    after = m(future)
    check(torch.equal(before[0, :407], after[0, :407]) and
          not torch.equal(before[0, 407:], after[0, 407:]), "full-width causality")
    other = x.clone()
    other[1] ^= 255
    check(torch.equal(before[0], m(other)[0]), "full-width row isolation")
    return digest.hexdigest()


def worker(side):
    import numpy as np
    import torch
    from model import memory as usage, start, stock, update, verified_data

    check(torch.get_num_threads() == 1 and torch.are_deterministic_algorithms_enabled(),
          "full-width CPU settings")
    m, tr = start(977, bool(side), full=True)
    check(type(m) is stock.Tiny and (len(m.blocks), m.d, m.heads) == (12, 768, 12)
          and m.tok.weight.device.type == "cpu", "full-width model")
    raw = np.frombuffer(verified_data().streams["A"], np.uint8)
    train = stock.SequentialBatches(raw, 408005, 2, 512)
    batches = [train.next() for _ in TRAIN]
    tape = hashlib.sha256(b"".join(w.numpy().tobytes() for w in batches)).hexdigest()
    train_s, forward_s = [], []
    print("ready", flush=True)
    for i, w in enumerate(batches):
        check(input() == "train", "step barrier")
        x, y = w[:, :-1], w[:, 1:]
        start_s = time.perf_counter()
        update(m, tr, x, y, i / 768)
        train_s.append(time.perf_counter() - start_s)
        print("done", flush=True)
    with torch.no_grad():
        tokens = x[:1]
        for _ in FORWARD:
            check(input() == "forward", "forward barrier")
            start_s = time.perf_counter()
            logits = m(tokens)
            forward_s.append(time.perf_counter() - start_s)
            check(torch.isfinite(logits).all(), "nonfinite forward")
            print("done", flush=True)
        check(input() == "finish" and tr.step_n == len(TRAIN), "finish barrier")
        digest = reconstruct(m, tr, x)
    return dict(side=side, core=sorted(os.sched_getaffinity(0)), tape=tape, packed=digest,
                seed=977, batch=2, context=512, layers=len(m.blocks), width=m.d, heads=m.heads,
                bits=sum(b.numel() for b in tr.bits), tensor_bytes=tensor_bytes(tr),
                exact=True, causal=True, isolated=True, train_s=train_s, forward_s=forward_s,
                **usage())


def validate(result):
    a, b = result["rows"]
    memory((a, b))
    check(a["peak_bytes"] + b["peak_bytes"] < 10**10, "combined full-width worker peaks")
    check(a["tensor_bytes"] == b["tensor_bytes"] > 0, "persistent tensor increment")
    check(a["tape"] == b["tape"] == TAPE and a["packed"] != b["packed"], "full-width pair")
    for side, row in enumerate((a, b)):
        check(row["side"] == side and row["core"] == [result["core"]] and row["bits"] == BITS
              and row["exact"] is row["isolated"] is row["causal"] is True, "full-width checks")
        check((row["seed"], row["batch"], row["context"], row["layers"], row["width"], row["heads"])
              == (977, 2, 512, 12, 768, 12), "full-width dimensions")
        check(len(bytes.fromhex(row["packed"])) == 32, "full-width hash")
    for key, order in (("train_s", TRAIN), ("forward_s", FORWARD)):
        for row in (a, b):
            check(len(row[key]) == len(order) and all(0 < s < math.inf for s in row[key]),
                  "full-width sample count or value")
        check(result["ratios"][key] == ratio(median(b[key][2:]), median(a[key][2:]), key),
              "full-width ratio mismatch")
    return result


def run(core):
    def receive(proc):
        check(select.select([proc.stdout], [], [], 180)[0], "full-width worker timeout")
        line = proc.stdout.readline()
        check(line, "full-width worker exited")
        return line.strip()

    def stop(proc):
        if proc.poll() is None:
            proc.kill()

    with ExitStack() as stack:
        workers = []
        for side in (0, 1):
            proc = subprocess.Popen(["taskset", "-c", str(core), sys.executable, __file__, str(side)],
                                    text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    env=dict(os.environ, MALLOC_MMAP_THRESHOLD_="131072"))
            stack.enter_context(proc)
            stack.callback(stop, proc)
            workers.append(proc)
        for proc in workers:
            check(receive(proc) == "ready", "full-width initialization")
        for command, order in (("train", TRAIN), ("forward", FORWARD)):
            for i, first in enumerate(order):
                if command == "train" or i % 8 == 0:
                    print(f"width 768 {command} {i+1}/{len(order)}", file=sys.stderr, flush=True)
                for side in (first, 1-first):
                    proc = workers[side]
                    print(command, file=proc.stdin, flush=True)
                    check(receive(proc) == "done", "full-width interleave")
        rows = []
        for proc in workers:
            print("finish", file=proc.stdin, flush=True)
            rows.append(json.loads(receive(proc)))
            check(proc.wait(timeout=60) == 0, "full-width worker status")
    a, b = rows
    ratios = {k: median(b[k][2:]) / median(a[k][2:]) for k in ("train_s", "forward_s")}
    return validate(dict(core=core, rows=rows, ratios=ratios))


if __name__ == "__main__":
    print(json.dumps(worker(int(sys.argv[1])), allow_nan=False), flush=True)
