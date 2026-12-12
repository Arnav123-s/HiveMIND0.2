"""One local CPU pair. Fork a clean worker for every load → update → durable save."""
from hashlib import sha256
import io
import math
import multiprocessing as mp
import os
from pathlib import Path
import resource
import tempfile
from time import perf_counter_ns, process_time_ns

import torch

from .. import train
from ..update_store import _write
from . import ARMS, BLOCK, HORIZON, PANEL_TARGETS, REPLAY, SEED, STEPS, WIDTH
from .replay import Replay


def trainer():
    torch.manual_seed(SEED)
    return train.BiVote(train.Tiny(12, 64, heads=4), seed=SEED, fast=True)


def update(vote, row):
    tokens = torch.tensor(list(row), dtype=torch.long)[None, :]
    loss, _, vote.margin_scale = train.chunked_margin_gated_loss(
        vote.model, tokens[:, :-1], tokens[:, 1:])
    if not math.isfinite(loss.item()):
        raise ValueError("nonfinite loss")
    vote.step(loss, vote.step_n / (HORIZON * STEPS))


@torch.inference_mode()
def score(model, panel):
    """No path to optimizer, replay, future contexts or probe labels."""
    if len(panel) != (PANEL_TARGETS // WIDTH) * (WIDTH + 1):
        raise ValueError("incomplete probe")
    rows = torch.tensor(list(panel)).view(-1, WIDTH + 1)
    nll = 0.
    for batch in rows.split(8):
        logits = model(batch[:, :-1]).double()
        nll -= logits.log_softmax(-1).gather(2, batch[:, 1:, None]).sum().item()
    if not math.isfinite(nll):
        raise ValueError("nonfinite probe")
    return nll / (PANEL_TARGETS * math.log(2))


def save(path, vote, buffer):
    """Private, temporary research checkpoints. Never install them as W13 overlays."""
    out = io.BytesIO()
    torch.save(dict(model=vote.model.state_dict(), optimizer=vote.opt.state_dict(),
                    bits=vote.bits, evid=vote.evid, alpha=vote.alpha, beta=vote.beta,
                    eta_mult=vote.eta_mult, flips=vote.flips, step=vote.step_n,
                    margin=vote.margin_scale, rounding=vote.rng.get_state(),
                    cpu=torch.get_rng_state(), replay=buffer.state()), out)
    payload = out.getvalue()
    # W13 checks readback equality and fsyncs the file and parent directory.
    _write(path.parent, path.name, payload, lambda _: None)
    return sha256(payload).hexdigest(), len(payload)


def restore(path, digest, vote, buffer, session):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError("snapshot digest mismatch")
    with torch.serialization.safe_globals([bytes]):
        state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if state["step"] != session * STEPS:
        raise ValueError("snapshot clock mismatch")
    buffer.restore(state["replay"], state["step"] - REPLAY * max(0, session - 1))
    vote.model.load_state_dict(state["model"])
    vote.opt.load_state_dict(state["optimizer"])
    with torch.no_grad():
        for name in ("alpha", "beta"):
            for dst, src in zip(getattr(vote, name), state[name], strict=True):
                dst.copy_(src)
    vote.bits, vote.evid, vote.eta_mult = state["bits"], state["evid"], state["eta_mult"]
    vote.step_n, vote.flips, vote.margin_scale = state["step"], state["flips"], state["margin"]
    vote.rng.set_state(state["rounding"])
    torch.set_rng_state(state["cpu"])


def cycle(vote, arm, path, digest, session, raw):
    start = perf_counter_ns()
    buffer = Replay(arm, SEED)
    restore(path, digest, vote, buffer, session)
    ready = perf_counter_ns()
    slots, replayed = buffer.session(raw, lambda row: update(vote, row))
    trained = perf_counter_ns()
    digest, size = save(path, vote, buffer)
    saved = perf_counter_ns()
    return dict(step=vote.step_n, seen=buffer.seen, slots=slots,
                replay_targets=sum(len(row)-1 for row in replayed),
                replay_sha=sha256(b"".join(replayed)).hexdigest(),
                snapshot_sha=digest, snapshot_bytes=size, flips=vote.flips,
                cycle_ns=saved-start, train_ns=trained-ready)


def _worker(send, vote, arm, path, digest, session, raw, panels):
    cpu = process_time_ns()
    receipt = cycle(vote, arm, path, digest, session, raw)
    if (session + 1) % BLOCK == 0:
        restore(path, receipt["snapshot_sha"], vote, Replay(arm, SEED), session + 1)
        vote.model.eval()
        receipt["bpb"] = [score(vote.model, panel) for panel in panels]
    receipt.update(cpu_ns=process_time_ns()-cpu, pid=os.getpid(),
                   peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    send.send(receipt)
    send.close()


def run_pair(sessions, panels):
    """Alternate which arm runs first, serially on one pinned Linux CPU."""
    if len(sessions) != HORIZON or len(panels) != HORIZON // BLOCK:
        raise ValueError("incomplete pilot")
    if torch.version.cuda is not None or len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("use CPU-only PyTorch and a single pinned CPU")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    ctx = mp.get_context("fork")
    vote = trainer()
    vote.model.eval()
    initial = [score(vote.model, panel) for panel in panels]
    vote.model.train()
    pair = {}
    with tempfile.TemporaryDirectory(prefix="k27-") as directory:
        for arm in ARMS:
            digest, _ = save(Path(directory) / arm, vote, Replay(arm, SEED))
            pair[arm] = dict(arm=arm, seed=SEED, initial=initial, sessions=[],
                             initial_sha=digest, panel_targets=PANEL_TARGETS,
                             panels_sha=sha256(b"".join(panels)).hexdigest(),
                             fresh_sha=sha256(b"".join(sessions)).hexdigest())
        for i, raw in enumerate(sessions):
            for arm in ARMS if i % 2 == 0 else reversed(ARMS):
                rows = pair[arm]["sessions"]
                digest = rows[-1]["snapshot_sha"] if rows else pair[arm]["initial_sha"]
                reader, writer = ctx.Pipe(duplex=False)
                with reader, writer:
                    p = ctx.Process(target=_worker, args=(writer, vote, arm,
                                    Path(directory) / arm, digest, i, raw, panels))
                    p.start()
                    writer.close()
                    try:
                        rows.append(reader.recv())
                    finally:
                        p.join()
                    if p.exitcode:
                        raise RuntimeError(f"failed {arm} session {i+1}")
            if (i+1) % BLOCK == 0:
                print(f"Reopened and scored both arms at session {i+1}", flush=True)
    return pair
