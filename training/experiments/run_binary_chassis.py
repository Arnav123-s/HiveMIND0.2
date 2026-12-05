# Binary arm runner — copy of run_scratch.py (2026-12-01) with ONLY these
# deltas, each marked [BIN]:
#   [BIN] --arm binary -> CH.BinaryDirect (train.py in THIS directory).
#   [BIN] --data-file: use an existing raw byte file instead of downloading
#         (CPU smoke); the held-tail split below is byte-identical either way.
#   [BIN] the final record gains trainer mech-state bytes + packed weight
#         bytes so the equal-storage comparison is provable from the record.
#   [BIN] --order stream (default): train batches read the train region front
#         to back with no shuffle (CH.SequentialBatches); --order random keeps
#         the original random windows. Locked binary defaults: batch 12,
#         gamma 0.98, tau 64 (BiVote = NS-3 votes + alpha/beta recalibration,
#         no PWM; see train.py).
# Everything else — data pipeline, held set (fixed 256-block subset of the
# 2 MB contiguous tail), eval, EASE ramp, loop — is the original, unchanged.
# Arms (same data, same wall-clock budget each):
#   layered — ternary Layered vote trainer (votes=32, comps=2): Colab held 1.8573.
#   direct  — ternary Direct vote trainer (votes=32).
#   binary  — {0,1} BinaryDirect vote trainer (votes=32): THIS arm.
# Judge: bits-per-byte on the fixed held-out byte slice (never trained on).
# Fail-closed: an arm that errors is reported FAILED with the exception.
import argparse, json, math, random, sys, time, traceback
from pathlib import Path
from contextlib import nullcontext
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train as CH

ap = argparse.ArgumentParser()
ap.add_argument("--arm", choices=["layered", "direct", "binary", "bivote"], required=True)  # [BIN]
ap.add_argument("--minutes", type=float, default=80.0)
ap.add_argument("--steps", type=int, default=None,
                help="fixed training steps instead of a wall-clock budget")
ap.add_argument("--profile-steps", type=int, default=0,
                help="profile N consecutive training steps after 3 warmup steps (requires --steps)")
ap.add_argument("--layers", type=int, default=12)
ap.add_argument("--dim", type=int, default=768)
ap.add_argument("--ctx", type=int, default=512)
ap.add_argument("--batch", type=int, default=12)  # [BIN] locked binary batch
ap.add_argument("--data-mb", type=int, default=350)
ap.add_argument("--data-file", default=None)  # [BIN]
ap.add_argument("--votes", type=int, default=32)  # [BIN] flip threshold
ap.add_argument("--offset", choices=["learned", "fixed", "none", "row"],
                default="learned")  # [BIN] offset mechanism variant
ap.add_argument("--route-d", action="store_true")  # [BIN] BiVote + column scale h_j
ap.add_argument("--gamma", type=float, default=0.98)  # [BIN] BiVote leak (locked)
ap.add_argument("--tau", type=int, default=64)  # [BIN] BiVote Schmitt threshold
ap.add_argument("--order", choices=["stream", "random"], default="stream")  # [BIN]
ap.add_argument("--fast", action="store_true", help="enable all three BiVote speed fixes")
ap.add_argument("--fast-sync", action="store_true", help="batch BiVote flip-count host transfers")
ap.add_argument("--fast-fp16", action="store_true", help="use FP16 autocast for the BiVote training forward")
ap.add_argument("--fast-ns3", action="store_true", help="batch BiVote NS-3 across equal-shaped layers")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="/content/scratch2bit")
ap.add_argument("--margin-gate", action="store_true", help="opt-in BiVote margin gate")
a = ap.parse_args()
if a.steps is not None and a.steps <= 0:
    ap.error("--steps must be positive")
if a.profile_steps < 0:
    ap.error("--profile-steps must be nonnegative")
if a.profile_steps:
    from step_profile import StepProfiler, WARMUP_STEPS
    if a.arm != "bivote" or a.steps is None or a.steps < WARMUP_STEPS + a.profile_steps:
        ap.error("--profile-steps requires --arm bivote and --steps >= 3 + profile-steps")
if (a.fast or a.fast_sync or a.fast_fp16 or a.fast_ns3) and a.arm != "bivote":
    ap.error("fast flags require --arm bivote")
a.fast_sync = a.fast or a.fast_sync
a.fast_fp16 = a.fast or a.fast_fp16
a.fast_ns3 = a.fast or a.fast_ns3
if a.margin_gate and a.arm != "bivote":
    ap.error("--margin-gate requires --arm bivote")

OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
DATA = Path(a.data_file) if a.data_file else OUT / "bytes.u8"  # [BIN]
LN2 = math.log(2.0)
dev = "cuda" if torch.cuda.is_available() else "cpu"

# ---- data: FineWeb-Edu text -> raw utf-8 byte stream, contiguous held-out tail ----
if not DATA.exists():
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    target = a.data_mb * 1_000_000
    buf = bytearray()
    for row in ds:
        buf += row["text"].encode("utf-8", "ignore") + b"\n"
        if len(buf) >= target:
            break
    DATA.write_bytes(bytes(buf[:target]))

stream = np.memmap(DATA, dtype=np.uint8, mode="r")
n = len(stream)
held_len = 2_000_000
train_end = n - held_len
held = np.frombuffer(bytes(stream[train_end:]), dtype=np.uint8).astype(np.int64)
CTX = a.ctx
blocks = []
for s in range(0, held_len - CTX - 1, CTX + 1):
    blocks.append(held[s:s + CTX + 1])
held_blocks = torch.from_numpy(np.stack(blocks[:256]))  # fixed 256-block eval subset, same for every arm
held_scored = held_blocks.shape[0] * CTX

# ---- model + trainer ----
CH.VOCAB = 256
CH.CTX = CTX
torch.manual_seed(a.seed)
model = CH.Tiny(layers=a.layers, dim=a.dim, rotary=True).to(dev)
n_params = sum(p.numel() for p in model.parameters())
if a.arm == "layered":
    trainer = CH.Layered(model, lr=1e-3, votes=32, comps=2)
elif a.arm == "binary":  # [BIN]
    trainer = CH.BinaryDirect(model, lr=1e-3, votes=a.votes, offset=a.offset)
elif a.arm == "bivote":  # [BIN]
    trainer = CH.BiVote(model, lr=1e-3, gamma=a.gamma, tau=a.tau,
                        route_d=a.route_d, fast_sync=a.fast_sync, fast_ns3=a.fast_ns3)
else:
    trainer = CH.Direct(model, lr=1e-3, mode="plain", votes=32)

@torch.no_grad()
def eval_bpb():
    model.eval()
    tot = 0.0
    hb = held_blocks.to(dev)
    for i in range(0, len(hb), 32):
        x = hb[i:i + 32]
        tot += float(F.cross_entropy(model.next_piece(x[:, :-1]).reshape(-1, 256),
                                     x[:, 1:].reshape(-1), reduction="sum"))
    model.train()
    return tot / (held_scored * LN2)

rnd = random.Random(a.seed)
batches = CH.SequentialBatches(stream, train_end, a.batch, CTX) if a.order == "stream" else None  # [BIN]
curve = OUT / f"curve_{a.arm}.jsonl"
curve.write_text("")
if a.margin_gate:
    margin_log = OUT / f"margin_{a.arm}.jsonl"
    margin_log.write_text("")
budget = a.minutes * 60.0
steps, text_bytes, eval_spent, last_eval = 0, 0, 0.0, 0.0
bpb0 = eval_bpb()
rec0 = {"arm": a.arm, "seed": a.seed, "t_train_s": 0.0, "steps": 0, "text_bytes": 0, "held_bpb": bpb0}
with curve.open("a") as f: f.write(json.dumps(rec0) + "\n")
step_profiler = StepProfiler(a.profile_steps, dev, OUT, a.arm) if a.profile_steps else None
t0 = time.time()
try:
    while True:
        train_elapsed = (time.time() - t0) - eval_spent
        if a.steps is not None:
            if steps >= a.steps:
                break
            done = steps / a.steps
        else:
            if train_elapsed >= budget:
                break
            done = train_elapsed / budget
        CH.EASE[0] = min(1.0, done / 0.5)
        if step_profiler is not None and steps == WARMUP_STEPS:
            step_profiler.start()
        profiling = step_profiler is not None and step_profiler.profile is not None
        profile_range = torch.profiler.record_function if profiling else nullcontext
        with profile_range("training_step"):
            with profile_range("data"):
                if batches is not None:  # [BIN] no-shuffle stream
                    x = batches.next().to(dev)
                else:
                    at = [rnd.randrange(0, train_end - CTX - 1) for _ in range(a.batch)]
                    x = torch.stack([torch.from_numpy(stream[i:i + CTX + 1].astype(np.int64)) for i in at]).to(dev)
                text_bytes += int(x.numel())
            with profile_range("forward"):
                if a.fast_fp16:
                    # Autocast only the forward; backward uses the forward's chosen
                    # dtypes and accumulates into FP32 parameters. Evaluation stays FP32.
                    with torch.autocast(device_type=dev, dtype=torch.float16):
                        if a.margin_gate:
                            loss, rho_t, s_t = CH.chunked_margin_gated_loss(model, x[:, :-1], x[:, 1:])
                            trainer.margin_scale = s_t
                        else:
                            loss = CH.chunked_ce_loss(model, x[:, :-1], x[:, 1:])
                elif a.margin_gate:
                    loss, rho_t, s_t = CH.chunked_margin_gated_loss(model, x[:, :-1], x[:, 1:])
                    trainer.margin_scale = s_t
                else:
                    loss = CH.chunked_ce_loss(model, x[:, :-1], x[:, 1:])
            if profiling:
                trainer.step(loss, done, profile_range=profile_range)
            else:
                trainer.step(loss, done)
        if profiling and steps + 1 == WARMUP_STEPS + a.profile_steps:
            step_profiler.stop()
        steps += 1
        if a.margin_gate:
            with margin_log.open("a") as f:
                f.write(json.dumps({"step": steps, "rho_t": rho_t, "s_t": s_t}) + "\n")
        train_elapsed = (time.time() - t0) - eval_spent
        eval_due = ((steps % 500 == 0 or steps == a.steps) if a.steps is not None
                    else (train_elapsed - last_eval >= 300 or train_elapsed >= budget))
        if eval_due:
            te = time.time()
            if step_profiler is not None and step_profiler.profile is not None:
                with torch.profiler.record_function("evaluation"):
                    bpb = eval_bpb()
            else:
                bpb = eval_bpb()
            eval_spent += time.time() - te
            last_eval = train_elapsed
            rec = {"arm": a.arm, "seed": a.seed, "t_train_s": round(train_elapsed, 1),
                   "steps": steps, "text_bytes": text_bytes, "held_bpb": bpb}
            with curve.open("a") as f: f.write(json.dumps(rec) + "\n")
    # [BIN] state accounting: lab-convention mech state + packed weight bytes
    n_lin = sum(m.weight.numel() for m in trainer.layers)
    if a.arm in ("binary", "bivote"):
        mech = trainer.state_bytes()
        packed = n_lin // 8
    elif a.arm == "direct":
        mech = sum(c.element_size() * t.numel() + t.numel() // 4
                   for c, t in zip(trainer.count, trainer.t))
        packed = n_lin // 4
    else:
        mech, packed = None, n_lin // 2  # layered: 2 ternary comps = 4 bits/wt
    final = {"arm": a.arm, "seed": a.seed, "status": "DONE", "steps": steps,
             "text_bytes": text_bytes, "wall_s": round(time.time() - t0, 1),
             "train_s": round(train_elapsed if a.steps is not None else budget, 1),
             "params": n_params, "held_bpb": bpb,
             "bytes_per_s": round(text_bytes / max(train_elapsed, 1), 1),
             "dim": a.dim, "layers_n": a.layers, "batch": a.batch,  # [BIN]
             "votes": a.votes, "offset": a.offset,  # [BIN]
             "route_d": bool(a.route_d), "gamma": a.gamma, "tau": a.tau,  # [BIN]
             "linear_weights": n_lin, "packed_weight_bytes": packed,  # [BIN]
             "mech_state_bytes": mech,  # [BIN]
             "order": a.order, "ctx": CTX,  # [BIN]
             "stream_passes": batches.passes if batches else None,  # [BIN]
             "flips": getattr(trainer, "flips", None),  # [BIN]
             "bit_balance": trainer.balance() if hasattr(trainer, "balance") else None}  # [BIN]
    if a.margin_gate:
        final["margin_gate"] = True
    if a.steps is not None:
        final.update(fast_sync=a.fast_sync, fast_fp16=a.fast_fp16, fast_ns3=a.fast_ns3)
except Exception:
    if step_profiler is not None:
        step_profiler.abort()
    final = {"arm": a.arm, "seed": a.seed, "status": "FAILED", "steps": steps,
             "text_bytes": text_bytes, "wall_s": round(time.time() - t0, 1),
             "error": traceback.format_exc()}
with (OUT / "results.jsonl").open("a") as f: f.write(json.dumps(final) + "\n")
print("RESULT", json.dumps(final), flush=True)
