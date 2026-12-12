"""Two independently packed decoders, both checked against the actual trainer."""
from contextlib import ExitStack
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import decision as d
from decision import check
from sources import sha

N, BLOCK = 512, 16


def python_worker(root, side):
    """One process per arm. The parent serializes equal-length blocks on one CPU."""
    from model import memory, torch
    import numpy as np
    from p3_engine import P3Model

    def exact(x, y):
        return torch.equal(x.view(torch.int32), y.view(torch.int32))

    def same_cache(a, b):
        check(len(a) == 12 and all(len(kv) == 2 for kv in a), "missing KV layers")
        for ka, kb in zip(a, b, strict=True):
            check(all(exact(i, j) for i, j in zip(ka, kb, strict=True)), "KV changed")

    tok = torch.tensor([(37*i+11) % 256 for i in range(N)])[None]
    head = root/"head.bin" if side else None
    digest = sha((root/"packed.bin").read_bytes())
    oracle = torch.from_numpy(np.fromfile(root/"logits.bin", dtype="<f4")).view(1, N, 256)
    with torch.inference_mode(), P3Model(
            root/"packed.bin", root/"scales.json", root/"shared.npz",
            expected_packed_sha256=digest) as net:
        net.set_head(head)
        tied = net.shared["tok.weight"]
        check(exact(net.head, tied) is (side == 0), "inactive output table")
        # Warm both the incremental kernel and the sidecar path.
        _, cache = net._forward(tok[:, :16], make_cache=True)
        net._forward(tok[:, 16:17], cache)
        elapsed, results = 0., []
        print("ready", flush=True)
        for trial in (0, 1):
            cache, logits = None, []
            for start in range(0, N, BLOCK):
                check(input() == "step", "bad engine A command")
                before = time.perf_counter()
                if not start:
                    net.set_head(head)  # charge the extra load on every decode
                for t in range(start, start+BLOCK):
                    out, cache = net._forward(tok[:, t:t+1], cache, make_cache=True)
                    logits.append(out)
                elapsed += time.perf_counter()-before
                print("done", flush=True)
            results.append(torch.cat(logits, 1))
            if trial == 0:
                original = cache
        check(input() == "verify", "missing engine A timing barrier")
        check(exact(*results), "decode replay")
        same_cache(original, cache)
        # Changing the final head alone cannot affect cached keys or values.
        if side:
            net.set_head(None)
            tied_logits, tied_kv = net._forward(tok[:, :1], make_cache=True)
            net.set_head(head)
            split_logits, split_kv = net._forward(tok[:, :1], make_cache=True)
            same_cache(tied_kv, split_kv)
            check(not exact(tied_logits, split_logits), "inactive readout")
        ref, _ = net._forward(tok)
        check(all(torch.isfinite(r).all() for r in (oracle, ref, *results)), "nonfinite logits")
        # The packed decoder and dense GEMM use different floating point reductions.
        drift = (ref-results[0]).abs().max().item()
        error = max((pred-oracle).abs().max().item() for pred in (ref, results[0]))
        # Reset means dropping the caller-owned KV list. Old state must have an
        # observable effect if deliberately reused on an unrelated prefix.
        other = tok[:, :64] ^ 255
        _, wrong = net._forward(other, make_cache=True)
        bad, _ = net._forward(tok[:, :1], wrong)
        clean, _ = net._forward(tok[:, :1])
        check(not exact(clean, bad) and exact(clean, results[0][:, :1]), "ineffective reset")
        perturbed = tok.clone()
        perturbed[:, 385:] ^= 255
        suffix, _ = net._forward(perturbed)
        check(exact(ref[:, :385], suffix[:, :385]) and not exact(ref, suffix), "future leak")
        rss = memory()  # before materializing the separate dense oracle
        check(exact(torch.from_numpy(net.reference(tok)), oracle), "dense export mismatch")
        return dict(backend=net.actual_backend, seconds=elapsed, max_error=error,
                    cache_drift=drift, exact_cache=True, exact_dense=True, causal=True,
                    packed_sha256=digest, head_sha256=sha(net.head.numpy().tobytes()), **rss)


def python_pair(cmd, root):
    with ExitStack() as stack:
        workers = []
        for side in (0, 1):
            p = subprocess.Popen(cmd+[sys.executable, __file__, str(side)], cwd=root,
                                 text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            stack.enter_context(p)
            stack.callback(p.stdin.close)
            workers.append(p)
        for p in workers:
            check(p.stdout.readline().strip() == "ready", "engine A startup")
        for trial in (0, 1):
            for block in range(N//BLOCK):
                first = (trial+block) % 2
                for side in (first, 1-first):
                    p = workers[side]
                    print("step", file=p.stdin, flush=True)
                    check(p.stdout.readline().strip() == "done", "engine A decode")
        rows = []
        for p in workers:
            print("verify", file=p.stdin, flush=True)
            rows.append(json.loads(p.stdout.readline()))
        check(all(p.wait() == 0 for p in workers), "engine A exit")
        return dict(arms=rows, seconds=[r["seconds"] for r in rows],
                    runs=2, tokens_per_run=N, block_size=BLOCK)


def validate(result):
    a, b = result["A"], result["B"]
    for engine in (a, b):
        c, t = engine["arms"]
        d.memory_ok(c)
        d.memory_ok(t)
        check(t["peak_bytes"]-c["peak_bytes"] <= d.EXTRA, "packed memory")
        tc, tt = engine["seconds"]
        check(engine["tokens_per_run"] == N and engine["runs"] == 2
              and 0 < tc < math.inf and 0 < tt/tc == engine["ratio"] <= d.RATIO_CAP,
              "packed decode cost")
    check(a["block_size"] == BLOCK and a["seconds"] == [r["seconds"] for r in a["arms"]]
          and a["arms"][0]["backend"] == a["arms"][1]["backend"], "engine A pair")
    for row in a["arms"]:
        check(row["exact_cache"] and row["causal"] and row["exact_dense"]
              and 0 <= row["cache_drift"] <= 1e-5 and 0 <= row["max_error"] <= 1e-4,
              "engine A parity")
    check(b["backend"] == "scalar" and b["bitplanes"] == 24 and b["exact_cache"] and b["causal"]
          and len(b["max_error"]) == 2 and all(0 <= v <= 1e-4 for v in b["max_error"]),
          "engine B parity")
    check(a["arms"][1]["head_sha256"] == b["sidecar_sha256"] == result["head_sha256"]
          and len(result["head_sha256"]) == 64, "inconsistent output tables")


def run(root, core):
    cmd = ["taskset", "-c", str(core)]
    a = python_pair(cmd, root)
    print("packed A", a, file=sys.stderr, flush=True)
    b = json.loads(subprocess.check_output(cmd+["./decode"], cwd=root))
    b["arms"] = [json.loads(subprocess.check_output(cmd+["./decode", str(i)], cwd=root))
                 for i in (0, 1)]
    print("packed B", b, file=sys.stderr, flush=True)
    for engine in (a, b):
        c, t = engine["seconds"]
        engine["ratio"] = t/c
    result = dict(A=a, B=b, head_sha256=sha((root/"1"/"head.bin").read_bytes()))
    validate(result)
    return result


if __name__ == "__main__":
    print(json.dumps(python_worker(Path(sys.argv[1]), int(sys.argv[1])), allow_nan=False))
