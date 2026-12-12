"""S-W12b guarded full-model CPU sessions, isolated from last-block state."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import re
import struct
import tempfile

import numpy as np
import torch

if __package__:
    from . import full48_snapshot as snapshot, ondevice as device
    from .update_store import BASE, HISTORY, _check_id, _sha, _write
else:
    import full48_snapshot as snapshot
    import ondevice as device
    from update_store import BASE, HISTORY, _check_id, _sha, _write


def check_training(directory, data):
    if len(data) != device.TARGETS + 1:
        raise ValueError("short or oversized training stream")
    held = (Path(directory) / "p3b_eval_slice.bin").read_bytes()
    if any(data[i:i+device.WIDTH+1] in held for i in range(0, device.TARGETS, device.WIDTH)):
        raise ValueError("cannot train on the P3b evaluation slice")


def train_steps(update, data, stop=device.STEPS):
    if not update.step_n < stop <= device.STEPS:
        raise ValueError("invalid S-W12 step range")
    x, y = device.windows(data)
    for i in range(update.step_n, stop):
        update.advance(x[i:i+1], y[i:i+1])


# A completed W12b optimizer is never advanced to step nine. Only bits and
# scales cross the boundary. Bind the session, P3b, parent, verified training
# state and full checkpoint digest to those bytes under one content ID.
_HEADER = struct.Struct("<8sQ32s32s32s32s")
_POLICY = b"W12b-g01"


@torch.no_grad()
def _validate(u):
    if not u.continual or len(u.layers) != 48:
        raise ValueError("need a guarded full-48 model")
    lo, hi = device.train.LOCKED["alpha_clamp"]
    for i, (p0, a0, b0) in enumerate(u.anchors):
        bits, a, b = u.bits[i], u.alpha[i], u.beta[i]
        init = u.alpha_0[i]
        rms = ((a-a0) / init).square().mean().sqrt()
        changed = torch.count_nonzero(bits != u.base_bits[i])
        if (changed > int(bits.numel() * u.radius**2) or not rms <= u.radius + 1e-7
                or (a < lo*init).any() or (a > hi*init).any()
                or (b < -2*a).any() or (b > a).any()
                or not torch.allclose(b + a*u.density[i], b0 + p0*a0, rtol=0, atol=1e-7)):
            raise ValueError(f"invalid guarded boundary at projection {i}")


def _boundary(u, session, parent, state, checkpoint):
    header = _HEADER.pack(_POLICY, session, *map(bytes.fromhex, (BASE, parent, state, checkpoint)))
    return header + b"".join(part for bits, a, b in zip(u.bits, u.alpha, u.beta, strict=True)
                             for part in (np.packbits(bits.numpy(), bitorder="big").tobytes(),
                                          a.detach().numpy().tobytes(), b.detach().numpy().tobytes()))


def _metadata(data, key):
    if len(data) < _HEADER.size or _sha(data) != key:
        raise ValueError("bad full-48 boundary hash")
    policy, session, base, parent, saved, _ = _HEADER.unpack_from(data)
    if (policy != _POLICY or base.hex() != BASE or not session
            or (session == 1) != (parent.hex() == BASE) or parent.hex() == key):
        raise ValueError("bad full-48 boundary metadata")
    device.checked_u64(session * device.TARGETS)
    return session, saved.hex()


@torch.no_grad()
def _install(u, data):
    offset = _HEADER.size
    for i, bits in enumerate(u.bits):
        size = bits.numel() // 8
        packed = np.frombuffer(data, np.uint8, count=size, offset=offset)
        bits.copy_(torch.from_numpy(np.unpackbits(packed, bitorder="big")).view_as(bits))
        offset += size
        u.density[i] = bits.float().mean(1)
        for level in (u.alpha[i], u.beta[i]):
            raw = np.frombuffer(data, np.float32, count=level.numel(), offset=offset)
            level.copy_(torch.from_numpy(raw.copy()))
            offset += raw.nbytes
    if offset != len(data):
        raise ValueError("wrong full-48 boundary length")
    _validate(u)
    u.install()


class FullStore:
    """Fresh eight-step windows with an isolated, atomic deep HEAD."""

    def __init__(self, export, folder, *, engine, simd="auto"):
        self.export, self.engine, self.simd = Path(export), engine, simd
        self.folder = Path(folder) / ".deep-adapt"
        self.folder.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.folder.mkdir(exist_ok=True, mode=0o700)
        self.update = None
        self.reload()

    @contextmanager
    def _locked(self):
        fd = os.open(self.folder, os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    def _current(self):
        path = self.folder / "HEAD"
        if not path.exists():
            if any(self.folder.glob("*.bin")):
                raise ValueError("missing deep HEAD")
            self._publish(BASE)
        return _check_id(path.read_text("ascii"))

    def _publish(self, key):
        _write(self.folder, "HEAD", _check_id(key).encode(), lambda b: _check_id(b.decode()))

    def _fresh(self, session):
        seed = 1200 + session
        torch.manual_seed(seed)
        return device.load_full(self.export, seed, simd=self.simd, continual=True)[0]

    def _select(self, key, *, publish=False):
        session, state, data = 0, None, None
        if key != BASE:
            path = self.folder / (_check_id(key) + ".bin")
            with path.open("rb") as stream:
                data = stream.read(12 * 1024**2)  # P3b bits + FP32 levels occupy <11 MiB
            session, state = _metadata(data, key)
        u = self._fresh(session + 1)
        if data is not None:
            _install(u, data)
        if data is not None or self.update is not None:
            self.engine.swap_full(u.bits, u.alpha, u.beta)
        if publish:
            try:
                self._publish(key)
            except Exception:
                self._select(self._current())
                raise
        self.head, self.update, self.state_sha256 = key, u, state
        self.step, self.cursor = session * device.STEPS, session * device.TARGETS
        self._pending = None
        return key

    def reload(self):
        with self._locked():
            return self._select(self._current())

    def rollback(self, target=BASE):
        with self._locked():
            if self._current() != self.head:
                raise ValueError("stale parent")
            return self._select(target, publish=True)

    def advance(self, data):
        check_training(self.export, data)
        if self._pending is not None:
            raise ValueError("save or discard the previous window first")
        if self.update.step_n:
            # This owner just completed a window. Reopen its durable bits
            # and levels with new Adam, governor, evidence and random state.
            with self._locked():
                if self._current() != self.head:
                    raise ValueError("stale parent")
                self._select(self.head)
        device.checked_u64(self.cursor, device.TARGETS)
        try:
            train_steps(self.update, data)
            _validate(self.update)
            self._pending = data
            return [row["loss"] for row in self.update.records]
        except Exception:
            self.reload()
            raise

    def _verify(self, path, session):
        u = self.update
        if u.step_n != device.STEPS or len(u.records) != device.STEPS:
            raise ValueError("incomplete full-48 window")
        # A completed optimizer no longer needs the last 340 MB of gradients.
        u.model.zero_grad(set_to_none=True)
        digest = snapshot.save(path, u, self._pending)
        state = snapshot.fingerprint(u)
        restored = self._fresh(session)
        snapshot.restore(path, digest, restored, self._pending)
        if state != snapshot.fingerprint(restored):
            raise ValueError("full-48 reload changed training state")
        _validate(restored)
        return state, _boundary(restored, session, self.head, state, digest)

    def save(self):
        if self._pending is None:
            raise ValueError("no new full-48 window")
        try:
            with tempfile.TemporaryDirectory(dir=self.folder) as tmp:
                path = Path(tmp) / "full.npz"
                session = self.step // device.STEPS + 1
                state, data = self._verify(path, session)
                key = _sha(data)
                with self._locked():
                    if self._current() != self.head:
                        raise ValueError("stale parent")
                    # _write checks exact readback and fsyncs the directory.
                    os.replace(path, self.folder / (key + ".npz"))
                    _write(self.folder, key + ".bin", data, lambda raw: _metadata(raw, key))
                    self.engine.swap_full(self.update.bits, self.update.alpha, self.update.beta)
                    self._publish(key)
                    self.head, self.state_sha256 = key, state
                    self.step += device.STEPS
                    self.cursor += device.TARGETS
                    self._pending = None
                    self._rotate()
                    return key
        except Exception:
            self.reload()
            raise

    def _rotate(self):
        # Keep the latest complete optimizer for audits, and up to HISTORY
        # compact boundaries for exact restart or rollback.
        def previous(ext):
            return (p for p in self.folder.glob("*." + ext)
                    if p.stem != self.head and re.fullmatch("[0-9a-f]{64}", p.stem))

        for path in previous("npz"):
            path.unlink()
        older = sorted(previous("bin"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
        for path in older[HISTORY-1:]:
            path.unlink()
