"""One isolated S-W19 worker. The driver supplies a single revision's sources."""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np
import torch

import train as ch
import speed_w3_race as w3
from fp16_matmul import LOSS_SCALE, NonFiniteStep
from speed_w1_race import FIXTURE

PARITY, WARMUP, TIMED = 200, 5, 100


def configure(exact, cpu):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(exact, warn_only=False)
    torch.backends.cudnn.deterministic = exact
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    config = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if (config != (":4096:8" if exact else None)
            or torch.are_deterministic_algorithms_enabled() != exact
            or torch.is_deterministic_algorithms_warn_only_enabled()
            or torch.backends.cudnn.deterministic != exact or torch.backends.cudnn.benchmark
            or torch.get_float32_matmul_precision() != "highest"):
        raise RuntimeError("Invalid deterministic or timing configuration")
    flags = dict(deterministic=exact, warn_only=False, cublas=config, cudnn_deterministic=exact,
                 cudnn_benchmark=False, fp32_matmul_precision="highest", threads=1)
    if cpu:
        runtime = dict(torch=str(torch.__version__), device="cpu",
                       capability=torch.backends.cpu.get_cpu_capability())
    else:
        import triton
        runtime = dict(w3.runtime_info(), triton=triton.__version__)
        flags["fp16_probe"] = w3.verify_fp32_accumulation()
    return flags, runtime


def digest(array):
    return hashlib.sha256(array).hexdigest()


def initial_sha(tr):
    # W3's initial-state guard, also supporting the original list governor.
    h = hashlib.sha256()
    for t in [*tr.model.parameters(), *tr.bits, *tr.evid, *tr.alpha, *tr.beta,
              torch.as_tensor(tr.eta_mult, dtype=torch.float64), tr.rng.get_state()]:
        arr = t.detach().cpu().contiguous().numpy()
        h.update(str(arr.dtype).encode() + str(arr.shape).encode())
        h.update(arr)
    return h.hexdigest()


def checkpoint(tr, draws):
    def flat(tensors):
        return torch.cat([t.flatten() for t in tensors]).cpu().numpy()

    bits = flat(tr.bits)
    if bits.dtype != np.uint8 or bits.max() > 1 or tr.evid[0].dtype != torch.int8:
        raise RuntimeError("Invalid counter or bit state")
    state = dict(evidence=flat(tr.evid), packed_bits=np.packbits(bits, bitorder="big"),
                 rng=tr.rng.get_state().cpu().numpy())
    hashes = {k + "_sha256": digest(v) for k, v in state.items()}
    hashes.update(flips=tr.flips, draws_sha256=draws,
                  governor_sha256=digest(torch.as_tensor(tr.eta_mult, dtype=torch.float64).cpu().numpy()))
    return hashes, state


class Trace:
    """Only for untimed parity. Observe the actual draws, including layer order."""

    def __init__(self, trainer):
        self.trainer = trainer
        self.rand = torch.rand
        self.calls = 0
        if hasattr(trainer, "_fused_vote"):
            original = trainer._fused_vote

            def counted(*args):
                self.calls += 1
                return original(*args)
            trainer._fused_vote = counted

    def draw(self, *args, **kwargs):
        value = self.rand(*args, **kwargs)
        if kwargs.get("generator") is self.trainer.rng:
            if value.shape != self.trainer.bits[self.layer].shape or value.dtype != torch.float32:
                raise RuntimeError("Unexpected rounding draw")
            self.sha.update(value.cpu().contiguous().numpy())
            self.layer += 1
        return value

    def update(self, loss, done):
        self.sha, self.layer = hashlib.sha256(), 0
        torch.rand = self.draw
        try:
            self.trainer.step(loss, done)
        finally:
            torch.rand = self.rand
        if self.layer != 48 or not math.isfinite(loss.item()):
            raise RuntimeError("Missing rounding draws or nonfinite loss")
        return self.sha.hexdigest()


def quality_data(path, rec):
    stream = np.memmap(path, dtype=np.uint8, mode="r")
    if len(stream) != w3.CORPUS_BYTES or digest(stream) != rec["corpus_sha256"]:
        raise ValueError("Expected the manifest's exact 350 MB FineWeb-Edu corpus")
    end = len(stream) - w3.HELD_BYTES
    if w3.TRAIN_TARGETS + 1 > end:
        raise ValueError("Training prefix would reach the held split")
    tail = stream[end:]
    rec.update(train_prefix_sha256=digest(stream[:w3.TRAIN_TARGETS + 1]),
               held_sha256=digest(tail[:w3.HELD_BLOCKS * (w3.CTX + 1)]))
    return ch.SequentialBatches(stream, end, w3.BATCH, w3.CTX), tail


def trial(rec, scratch, data):
    mode, seed = rec["mode"], rec["seed"]
    cpu = mode in ("cpu", "cpu_plain")
    exact = cpu or mode == "parity"
    fuse, champion = rec["arm"] == "B", mode != "cpu_plain"
    rec["flags"], rec["runtime"] = configure(exact, cpu)
    device = torch.device("cpu" if cpu else "cuda")
    dim, ctx, batch = (64, 32, 4) if cpu else (768, 512, 12)
    ch.CTX, ch.VOCAB = ctx, 256
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = ch.Tiny(layers=12, dim=dim, rotary=True).to(device)
    # A loads unmodified W3. OFF also omits the option to prove its default.
    tr = ch.BiVote(model, device_stats=champion, tensor_cores=not cpu,
                   **({"bivote_fuse": True} if fuse else {}))
    nbits = sum(b.numel() for b in tr.bits)
    if (len(tr.layers) != 48 or nbits != 144 * dim**2 or tr.fast_sync or tr.fast_ns3
            or tr.device_stats != champion or tr.tensor_cores != (not cpu)
            or (tr.precision_audit is not None) != (not cpu)
            or getattr(tr, "bivote_fuse", False) != fuse or hasattr(tr, "_fused_vote") != fuse
            or not all(layer.fp16_matmul == (not cpu) for layer in tr.layers)
            or (not cpu and sum(p.numel() for p in model.parameters()) != 85_169_664)):
        raise RuntimeError("Wrong trainer path or geometry")
    rec.update(initial_sha256=initial_sha(tr), geometry=[12, dim, ctx, batch],
               binary_weights=nbits, device_stats=champion, margin_gate=champion,
               tensor_cores=tr.tensor_cores, loss_scale=1 if cpu else LOSS_SCALE,
               backend=("native_cpu" if cpu else "triton_cuda") if fuse else "eager")

    total = PARITY if exact else (WARMUP + TIMED if mode == "timing" else w3.STEPS)
    if mode == "quality":
        stream, tail = quality_data(data, rec)
    else:
        raw = np.random.RandomState(12345).randint(0, 256, (total, batch, ctx+1), dtype=np.uint8)
        rec["fixture_sha256"] = digest(raw)
        if mode == "parity" and rec["fixture_sha256"] != FIXTURE:
            raise ValueError("Unexpected S-W1 parity fixture")
        batches = [torch.from_numpy(row).long() for row in raw]
    if exact:
        trace = Trace(tr)
        rec["checkpoints"] = [checkpoint(tr, None)[0]]

    for i in range(total):
        if mode == "timing" and i == WARMUP:
            torch.cuda.synchronize()
            started = time.perf_counter()
        done = i / total
        ch.EASE[0] = min(1., done / .5)
        rec["attempted"] = i + 1
        x = (stream.next() if mode == "quality" else batches[i]).to(device, non_blocking=champion)
        if champion:
            loss, _, tr.margin_scale = ch.chunked_margin_gated_loss(
                model, x[:, :-1], x[:, 1:], device_stats=True)
        else:
            loss = ch.chunked_ce_loss(model, x[:, :-1], x[:, 1:])
        if exact:
            draw_sha = trace.update(loss, done)
            hashes, state = checkpoint(tr, draw_sha)
            rec["checkpoints"].append(hashes)
        else:
            tr.step(loss, done)
        rec["updates"] = i + 1
        if mode == "quality" and (i+1) % 100 == 0:
            print(f"{rec['arm']} seed {seed} · {i+1}/{total} updates", flush=True)

    if mode == "timing":
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        rec.update(warmup=WARMUP, timed=TIMED, elapsed_s=elapsed, ms_per_step=1000*elapsed/TIMED)
    if tr.step_n != total or (tr.precision_audit and (tr.precision_audit.pending or tr.precision_audit.poisoned)):
        raise RuntimeError("Incomplete updates or numerical audit")
    rec["flips"] = tr.flips
    if exact:
        if trace.calls != (48 * total if fuse else 0):
            raise RuntimeError("Wrong fused dispatch count")
        rec.update(fused_calls=trace.calls, draw_tensors=48*total, draw_values=nbits*total)
        np.savez(scratch, **state)
    if mode == "quality":
        if stream.pos != w3.TRAIN_TARGETS or stream.passes:
            raise RuntimeError("Training prefix changed or wrapped")
        rec.update(train_targets=stream.pos, held_targets=w3.HELD_BLOCKS*w3.CTX,
                   held_bpb=w3.evaluate(model, tail))
    rec["status"] = "DONE"


def main():
    request = json.loads(sys.argv[1])
    rec = dict(request["trial"], status="ERROR", attempted=0, updates=0,
               nan_events=0, inf_events=0, overflow_events=0)
    try:
        trial(rec, request["scratch"], request["data"])
    except NonFiniteStep as exc:
        inf = int(any(v["inf"] for v in exc.events.values()))
        rec.update(status="NONFINITE", events=exc.events, inf_events=inf, overflow_events=inf,
                   nan_events=int(any(v["nan"] for v in exc.events.values())))
    except Exception:
        rec["error"] = traceback.format_exc()
    w3.atomic_json(request["out"], rec)
    if rec["status"] != "DONE":
        print(rec.get("error", rec.get("events")), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
