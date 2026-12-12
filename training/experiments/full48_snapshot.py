"""S-W12b full CPU snapshots with W13 uint64 Adam clocks. Restore into fresh models only."""
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

if __package__:
    from . import ondevice as device
else:
    import ondevice as device
from checkpoint_inputs import P3B_HASHES, sha256_file


def _identity(update, data):
    if len(data) != device.TARGETS + 1:
        raise ValueError("wrong session input size")
    return dict(version=4, guarded=update.continual, base=P3B_HASHES, seed=update.seed,
                stream=hashlib.sha256(data).hexdigest(), dense=update.project.dense,
                governor0=update.initial_governor, rate_scale=update.rate_scale,
                threads=torch.get_num_threads(), backend=update.kernels.backend)


def _state(update, data):
    state = _identity(update, data)
    state.update(step=update.step_n, flips=update.flips,
                 governor=np.array(update.eta_mult, dtype=np.float64),
                 vote_rng=update.rng.get_state().numpy(), cpu_rng=torch.get_rng_state().numpy())
    for i, a in enumerate(update.alpha):
        state[f"bits{i}"] = np.packbits(update.bits[i].numpy(), axis=1, bitorder="big")
        state[f"evidence{i}"] = update.evid[i].numpy()
        state[f"alpha{i}"] = a.detach().numpy()
        state[f"beta{i}"] = update.beta[i].detach().numpy()
        for k, v in update.opt.state[a].items():
            state[f"{k}{i}"] = v.numpy()
    return state


def save(path, update, data):
    """Durable, no-clobber publication on the same filesystem. Return the file hash."""
    if not 1 <= update.step_n <= device.STEPS:
        raise ValueError("invalid snapshot step")
    path = Path(path)
    state = _state(update, data)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            np.savez(tmp, **state)
            tmp.flush()
            os.fsync(tmp.fileno())
            digest = sha256_file(name)
            os.link(name, path)
        finally:
            name.unlink(missing_ok=True)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return digest


def _array(archive, name, dest):
    data = archive[name]
    if data.shape != dest.shape or data.dtype != dest.numpy().dtype or not np.isfinite(data).all():
        raise ValueError(f"invalid snapshot tensor {name}")
    return torch.from_numpy(data)


@torch.no_grad()
def restore(path, expected_sha256, update, data):
    """Load a checkpoint into an unpublished fresh session, never the live one."""
    if update.step_n or update.records:
        raise ValueError("restore needs a fresh P3b session")
    if sha256_file(path) != expected_sha256:
        raise ValueError("snapshot hash mismatch")
    with np.load(path, allow_pickle=False) as f:
        for key, value in _identity(update, data).items():
            if f[key].item() != value:
                raise ValueError(f"wrong snapshot {key}")
        step = f["step"].item()
        flips = f["flips"].item()
        if (type(step) is not int or not 1 <= step <= device.STEPS or
                type(flips) is not int or not 0 <= flips <= step * sum(b.numel() for b in update.bits)):
            raise ValueError("invalid step or flip count")
        mult = _array(f, "governor", torch.empty(len(update.layers), dtype=torch.float64))
        if (mult <= 0).any():
            raise ValueError("invalid governor")
        vote_rng = _array(f, "vote_rng", update.rng.get_state())
        cpu_rng = _array(f, "cpu_rng", torch.get_rng_state())
        for i, (bits, a, b) in enumerate(zip(update.bits, update.alpha, update.beta, strict=True)):
            raw = f[f"bits{i}"]
            if raw.dtype != np.uint8 or raw.shape != (bits.size(0), bits.size(1)//8):
                raise ValueError("invalid packed bits")
            bits.copy_(torch.from_numpy(np.unpackbits(raw, axis=1, bitorder="big")))
            update.density[i] = bits.float().mean(1)
            update.evid[i].copy_(_array(f, f"evidence{i}", update.evid[i]))
            a.copy_(_array(f, f"alpha{i}", a.detach()))
            b.copy_(_array(f, f"beta{i}", b))
            p0, a0, b0 = update.anchors[i]
            lo, hi = device.train.LOCKED["alpha_clamp"]
            if ((a < lo*update.alpha_0[i]).any() or (a > hi*update.alpha_0[i]).any()
                    or (b < -2*a).any() or (b > a).any() or (update.evid[i] == -128).any()
                    or not torch.allclose(b + a * update.density[i], b0 + p0*a0, rtol=0, atol=1e-7)):
                raise ValueError("invalid row anchor or counter")
            state = update.opt.state[a]
            for k, v in state.items():
                v.copy_(_array(f, f"{k}{i}", v))
            if state["step"].item() != step or (state["exp_avg_sq"] < 0).any():
                raise ValueError("invalid Adam state")
            update.opt.param_groups[i]["lr"] = 0. if step <= update.warmup else update.rates[i]
        update.step_n, update.flips, update.eta_mult = step, flips, mult.tolist()
        update.install()
        update.rng.set_state(vote_rng)
        torch.set_rng_state(cpu_rng)
    return update


def fingerprint(update):
    """Bitwise identity of the installed model and all state needed by the next step."""
    h = hashlib.sha256()
    h.update(repr((update.step_n, update.flips, update.eta_mult,
                   [g["lr"] for g in update.opt.param_groups])).encode())
    for group in (update.model.parameters(), update.alpha, update.beta, update.bits,
                  update.evid, update.density,
                  (v for a in update.alpha for v in update.opt.state[a].values()),
                  [update.rng.get_state(), torch.get_rng_state()]):
        for t in group:
            h.update(t.detach().contiguous().numpy())
    return h.hexdigest()
