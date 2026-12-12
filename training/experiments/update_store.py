"""Linux CPU persistence for the opt-in, bit-frozen S-W8b updater."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import io
import os
from pathlib import Path
import re
import tempfile

import numpy as np
import torch

if __package__:
    from . import ondevice as device
else:
    import ondevice as device

BASE = device.P3B_HASHES
LEGACY = "sw9-1"
SCHEMA = "sw9-1-u64"
COUNTERS = ("step", "cursor", "replay")
ADAM_CLOCKS = tuple(f"adam_{i}_step" for i in range(45, 48))
LEGACY_DTYPES = {"schema": np.array(LEGACY).dtype, **dict.fromkeys(COUNTERS, np.int64),
                 **dict.fromkeys(ADAM_CLOCKS, np.float32)}
CAPACITY = 64
HISTORY = 128
MAX_BYTES = 256 * 1024
WIDTH, STEPS = device.WIDTH, device.STEPS


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _check_id(key):
    if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("invalid snapshot identifier")
    return key


def _write(folder, name, payload, validate):
    """Make one name durable. Both the object and HEAD use this ordering."""
    with tempfile.NamedTemporaryFile(dir=folder, prefix=".pending-sw9-", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(payload)
            f.flush()
            actual = tmp.read_bytes()
            if actual != payload:
                raise OSError("snapshot readback mismatch")
            validate(actual)
            os.fsync(f.fileno())
            os.replace(tmp, folder / name)
            fd = os.open(folder, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            tmp.unlink(missing_ok=True)


class UpdateStore:
    """One live trainer, with compare-and-swap publication across processes.

    HEAD selects a complete immutable object, or BASE. All snapshots are
    self-contained relative to P3b. Parent IDs describe provenance even after
    the retention limit evicts an old ancestor. Only committed states are
    visible to other processes. Keep the store private (it contains raw bytes).
    """

    def __init__(self, export, folder, *, engine=None, rollback_to=None, simd=None, low_ram=True):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.engine = engine
        torch.manual_seed(7)
        self.model, self.update, manifest = device.load(
            export, rescue=True, simd=simd, low_ram=low_ram,
            lazy_prefix=simd is not None and not low_ram)
        self.held = (Path(export) / "p3b_eval_slice.bin").read_bytes()
        self.packed = manifest["packed_sha256"]
        # Limit each projection's RMS change to 1/8 of its fan-in scale.
        self.update.bind_base(max_scale_rms=0.125)
        self.step = self.cursor = 0
        self.pool = torch.zeros(CAPACITY, WIDTH + 1, dtype=torch.uint8)
        self.source = BASE
        self.replay = 0
        self.pending = torch.zeros(2, WIDTH + 1, dtype=torch.uint8)
        self.head = BASE
        self._base = self.state()
        if rollback_to is None:
            self.reload()
        else:
            # Explicit recovery can bypass an unreadable active object. The
            # requested target still has to pass every check before publication.
            with self._locked():
                self._select(rollback_to)

    def _tensors(self):
        yield from device.overlay(self.update).items()
        for i, p in enumerate(self.update.alpha[1:], 45):
            for k, t in self.update.opt.state[p].items():
                yield f"adam_{i}_{k}", t
        yield "reservoir", self.pool
        yield "pending", self.pending

    def state(self):
        """Full resumable state. Step counts updates, cursor counts new targets."""
        result = {k: t.detach().numpy().copy() for k, t in self._tensors()}
        result.update(cpu_rng=torch.get_rng_state().numpy(), rng=self.update.rng.get_state().numpy(),
                      schema=np.array(SCHEMA), base=np.array(BASE), packed=np.array(self.packed),
                      source=np.array(self.source))
        for k in COUNTERS:
            result[k] = np.array(device.checked_u64(getattr(self, k)), dtype=np.uint64)
        return result

    @contextmanager
    def _locked(self):
        # Lock the stable directory inode, never the replaced HEAD inode.
        fd = os.open(self.folder, os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            for path in self.folder.glob(".pending-sw9-*"):
                path.unlink()
            yield
        finally:
            os.close(fd)

    def _current(self):
        path = self.folder / "HEAD"
        if not path.exists():
            if any(self.folder.glob("*.npz")):
                raise ValueError("missing HEAD")
            self._publish(BASE)
        return _check_id(path.read_text("ascii"))

    def _publish(self, key):
        _write(self.folder, "HEAD", _check_id(key).encode(), lambda b: _check_id(b.decode()))

    def _decode(self, data, key):
        if _sha(data) != key or len(data) > MAX_BYTES:
            raise ValueError("bad snapshot hash or size")
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            if sorted(z.files) != sorted([*self._base, "parent"]):
                raise ValueError("wrong snapshot fields")
            parent = _check_id(z["parent"].item())
            if parent == key:
                raise ValueError("cyclic snapshot")
            state = {k: z[k] for k in self._base}
        legacy = state["schema"].shape == () and state["schema"].item() == LEGACY
        for k, ref in self._base.items():
            v = state[k]
            dtype = LEGACY_DTYPES.get(k, ref.dtype) if legacy else ref.dtype
            if v.dtype != dtype or v.shape != ref.shape:
                raise ValueError(f"bad snapshot shape or dtype: {k}")
            if v.dtype == np.float32 and not np.isfinite(v).all():
                raise ValueError(f"nonfinite snapshot: {k}")
            if k.startswith(("blocks.", "alpha_44", "beta_44")) or k in ("base", "packed"):
                if not np.array_equal(v, ref):
                    raise ValueError(f"wrong base or frozen parameter: {k}")
        if not legacy and state["schema"].item() != SCHEMA:
            raise ValueError("wrong snapshot schema")
        step, cursor, replay = (state[k].item() for k in COUNTERS)
        if legacy and step > 2**24:
            raise ValueError("legacy step beyond exact FP32 clock range")
        _check_id(state["source"].item())
        # Earlier sessions replayed either zero or two windows. The first
        # session was all fresh. Account separately for a partial last pair.
        prior, index = divmod(step - 1, STEPS)
        old = step - cursor // WIDTH - max(0, index + 1 - (STEPS - replay))
        if (step <= 0 or replay not in (0, 2) or (not prior and replay)
                or cursor % WIDTH or old % 2 or not 0 <= old <= 2 * max(0, prior - 1)):
            raise ValueError("invalid step or byte cursor")
        for k in ("cpu_rng", "rng"):
            torch.Generator().set_state(torch.from_numpy(state[k]))
        lo, hi = device.train.LOCKED["alpha_clamp"]
        for i, (p, a0, b0) in enumerate(self.update.anchors, 45):
            # Compare Python scalars exactly before any cast (no mixed NumPy promotion).
            if state[f"adam_{i}_step"].item() != step or (state[f"adam_{i}_exp_avg_sq"] < 0).any():
                raise ValueError("invalid Adam clock or second moment")
            a, b = (torch.from_numpy(state[f"{k}_{i}"]) for k in ("alpha", "beta"))
            init = self.update.alpha_0[i-44]
            expected = (b0 - p * (a - a0)).clamp(min=-2*a, max=a)
            if (a < lo * init).any() or (a > hi * init).any() or not torch.equal(b, expected):
                raise ValueError("invalid P3b row anchor")
        if legacy:
            # Leave the source immutable. A partial session still needs the
            # matching input digest in advance() before save can migrate it.
            for k in COUNTERS + ADAM_CLOCKS:
                state[k] = state[k].astype(np.uint64)
        return state

    def _snapshot_path(self, key):
        path = self.folder / (_check_id(key) + ".npz")
        backup = self.folder / (key + ".sw9-1")
        return backup if not path.exists() and backup.exists() else path

    def _read(self, key):
        if key == BASE:
            return self._base
        with self._snapshot_path(key).open("rb") as f:
            return self._decode(f.read(MAX_BYTES + 1), key)

    @torch.no_grad()
    def _restore(self, key, state):
        for k, t in self._tensors():
            t.copy_(torch.from_numpy(state[k]))
        self.step, self.cursor, self.replay = (state[k].item() for k in COUNTERS)
        self._legacy = state["schema"].item() == LEGACY
        self.source = state["source"].item()
        self.update.step_n = self.step % STEPS
        self.update.install()
        torch.set_rng_state(torch.from_numpy(state["cpu_rng"]))
        self.update.rng.set_state(torch.from_numpy(state["rng"]))
        self.head, self._saved_step = key, self.step
        self._refresh()

    def _refresh(self):
        if self.engine is not None:
            self.engine.swap_last_block(None if self.head == BASE else device.overlay(self.update))

    def reload(self):
        with self._locked():
            key = self._current()
            self._restore(key, self._read(key))
        return key

    def _select(self, target):
        state = self._read(target)
        self._publish(target)
        self._restore(target, state)

    def rollback(self, target=BASE):
        """Select a retained version, validating it before replacing HEAD."""
        with self._locked():
            if self._current() != self.head:
                raise ValueError("stale parent")
            self._select(target)
        return target

    def save(self, *, evaluate=None):
        """Publish only after validation. A rejected update restores the live trainer too."""
        try:
            if self.step <= self._saved_step:
                raise ValueError("no new updates")
            if evaluate is not None:
                accepted = evaluate(self.model)
                if not isinstance(accepted, (bool, np.bool_)) or not accepted:
                    raise ValueError("evaluation rejected update")
            buf = io.BytesIO()
            np.savez(buf, parent=self.head, **self.state())
            data = buf.getvalue()
            key = _sha(data)
            with self._locked():
                if self._current() != self.head:
                    raise ValueError("stale parent")
                if self._legacy:
                    # Keep the original bytes outside rolling snapshot retention.
                    original = self._snapshot_path(self.head)
                    self._read(self.head)
                    backup = self.folder / (self.head + ".sw9-1")
                    if not backup.exists():
                        os.link(original, backup)
                    elif not backup.samefile(original):
                        raise ValueError("conflicting migration backup")
                _write(self.folder, key + ".npz", data, lambda raw: self._decode(raw, key))
                self._publish(key)
                self.head, self._saved_step = key, self.step
                self._legacy = False
                history = sorted(self.folder.glob("*.npz"), key=lambda f: f.stat().st_mtime_ns)
                old = [f for f in history if f.stem != key and re.fullmatch("[a-f0-9]{64}", f.stem)]
                for path in old[:max(0, len(old) + 1 - HISTORY)]:
                    path.unlink()
            self._refresh()
            return key
        except Exception:
            self.reload()
            raise

    def _remember(self, row):
        # Algorithm R over fresh windows only. Replayed data never gains extra tickets.
        n = self.cursor // WIDTH
        slot = n if n < CAPACITY else int(torch.randint(n + 1, (), generator=self.update.rng))
        if slot < CAPACITY:
            self.pool[slot].copy_(row)
        self.cursor = device.checked_u64(self.cursor, WIDTH)

    def advance(self, data, *, replay=False, stop=STEPS, observe=None):
        """Run up to local step stop, resuming a partial session on the same 1,025 bytes.

        With replay, the final two windows are sampled without replacement
        from the reservoir as it stood *before* this session.
        An optional observe(store) sees the completed state after each update.
        """
        start = self.step % STEPS
        if len(data) != device.TARGETS + 1 or not start < stop <= STEPS:
            raise ValueError("invalid stream length or stop step")
        source = _sha(data)
        if start and source != self.source:
            raise ValueError("wrong stream for interrupted session")
        # Reserve the entire requested interval before touching moments, RNG,
        # or the replay reservoir. Resumed pending windows consume no new bytes.
        draws = self.replay if start else (2 if replay and self.step else 0)
        device.checked_u64(self.step, stop - start)
        device.checked_u64(self.cursor, WIDTH * max(0, min(stop, STEPS - draws) - start))
        rows = torch.tensor(list(data), dtype=torch.uint8).unfold(0, WIDTH + 1, WIDTH)
        if any(row.numpy().tobytes() in self.held for row in rows):
            raise ValueError("cannot train on the P3b holdout")
        if not start:
            self.source, self.update.step_n = source, 0
            self.replay = draws
            self.pending.zero_()
            if self.replay:
                count = min(CAPACITY, self.cursor // WIDTH)
                indices = torch.randperm(count, generator=self.update.rng)[:2]
                self.pending.copy_(self.pool[indices])

        def completed(model, update):
            index = self.step % STEPS
            if index < STEPS - self.replay:
                self._remember(rows[index])
            self.step = device.checked_u64(self.step, 1)
            if observe is not None:
                observe(self)

        try:
            # The frozen prefix can batch all eight inputs, including replay.
            # Sampling and reservoir changes still follow the W9b step order.
            if self.replay:
                rows = torch.cat((rows[:-self.replay], self.pending[:self.replay]))
            tokens = rows[start:stop].long()
            return device.adapt_windows(self.model, self.update, tokens[:, :-1], tokens[:, 1:],
                                        observe=completed)
        except Exception:
            self.reload()
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("store", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--stream", type=Path)
    action.add_argument("--rollback", help="P3b or a retained SHA-256")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--simd", choices=["auto", "scalar", "avx512", "avx2", "neon"])
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    target = BASE if args.rollback == "P3b" else args.rollback
    store = UpdateStore(args.export, args.store, rollback_to=target, simd=args.simd)
    if target is not None:
        print(store.head)
    else:
        with args.stream.open("rb") as f:
            f.seek(args.offset)
            store.advance(f.read(device.TARGETS + 1), replay=args.replay)
        print(store.save())
