"""CPU persistence for the opt-in, bit-frozen S-W8b updater."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import io
import json
import math
import threading
import uuid
import zipfile
from functools import wraps
from typing import NamedTuple
import os
from pathlib import Path
import re

import numpy as np
import torch

if __package__:
    from . import ondevice as device, k26
    from .store_io import locked, tempfile, write_atomic
else:
    import ondevice as device
    import k26
    from store_io import locked, tempfile, write_atomic

BASE = device.P3B_HASHES
SCHEMA = "sw9-2"
LEGACY = "sw9-1"
LEGACY_U64 = "sw9-1-u64"
COUNTERS = ("step", "cursor", "replay")
ADAM_CLOCKS = tuple(f"adam_{i}_step" for i in range(45, 48))
UNNUMBERED = str(uuid.UUID(int=0))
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


def _write(folder, name, payload, validate, *, intent=False):
    """Make one name durable. Both the object and HEAD use this ordering."""
    def verify(tmp):
        actual = tmp.read_bytes()
        if actual != payload:
            raise OSError("snapshot readback mismatch")
        validate(actual)
        if intent:
            # Keep a second name for the synced inode through durable HEAD.
            # No extra payload, fsync or rename in the ten-cut protocol.
            os.link(tmp, folder / "INTENT")

    write_atomic(folder / name, lambda stream: stream.write(payload), verify)


class Pending(NamedTuple):
    digest: str
    phase: int
    cursor: int
    tail: bytes


def u64(value):
    return np.array(device.checked_u64(value), dtype="<u8")


def _sync(folder):
    if os.name == "nt":
        return  # store_io publishes with MoveFileExW(WRITE_THROUGH).
    fd = os.open(folder, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _bounded(path, size=MAX_BYTES):
    with path.open("rb") as f:
        data = f.read(size + 1)
    if len(data) > size:
        raise ValueError("overlong store file")
    return data


class _WrongFields(ValueError):
    pass


def _arrays(data, key, template, *, optional=()):
    """Inspect every member and NPY header before allocating any array."""
    if len(data) > MAX_BYTES or _sha(data) != _check_id(key):
        raise ValueError("bad snapshot hash or size")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for name in optional:
                if name + ".npy" in z.namelist():
                    template[name] = np.array(True)
            if sorted(z.namelist()) != sorted(k + ".npy" for k in template):
                raise _WrongFields("wrong snapshot fields")
            if sum(i.file_size for i in z.infolist()) > MAX_BYTES:
                raise ValueError("expanded snapshot too large")
            for name, ref in template.items():
                info = z.getinfo(name + ".npy")
                with z.open(info) as f:
                    if np.lib.format.read_magic(f) != (1, 0):
                        raise ValueError("unsupported npy header")
                    shape, order, dtype = np.lib.format.read_array_header_1_0(f, max_header_size=512)
                    if (shape != ref.shape or dtype != ref.dtype or dtype.hasobject or order
                            or info.file_size - f.tell() != ref.nbytes):
                        raise ValueError(f"bad snapshot shape or dtype: {name}")
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            return {k: z[k] for k in template}
    except (zipfile.BadZipFile, EOFError, OSError) as exc:
        raise ValueError("invalid snapshot") from exc


def compatible_request(method):
    """Support pre-v1 clients only on an implicit, unflagged W13 store.

    Explicitly initialized stores, candidate stores and the CLI always require
    both request arguments. Never infer one argument from the other.
    """
    @wraps(method)
    def call(self, *args, **kwargs):
        if not self.strict and not {"expected_parent", "request_id"}.intersection(kwargs):
            kwargs.update(expected_parent=None, request_id=None)
        elif kwargs.get("expected_parent") is None or kwargs.get("request_id") is None:
            raise TypeError("expected_parent and request_id are required")
        return method(self, *args, **kwargs)
    return call


class _Snapshots:
    """The trainer and the read-only loader share a single strict decoder."""

    @contextmanager
    def transaction(self):
        """Only the outer call takes the platform's interprocess store lock."""
        with self._mutex:
            if self._depth:
                yield
                return
            with locked(self.folder):
                self._depth = 1
                try:
                    if hasattr(self, "_manifest"):
                        self._recover_intent()
                    yield
                finally:
                    self._depth = 0

    def _open_manifest(self, initialize):
        path = self.folder / "MANIFEST"
        identity = dict(schema=SCHEMA, base=BASE, packed=self.packed, flags=self.flags)
        self._numbered_store = self.strict
        if not path.exists():
            # The independent full-48 history and the Win32 lock can predate us.
            entries = {p.name for p in self.folder.iterdir()} - {".deep-adapt", ".lock"}
            if initialize is False or (self.strict and initialize is not True):
                raise ValueError("missing MANIFEST, explicit initialization required")
            if entries:
                # Adopt a pre-manifest W13 store only after authenticating its
                # actual historical head. Never initialize over a lost manifest.
                if self.strict or "HEAD" not in entries or not all(
                        re.fullmatch(r"[0-9a-f]{64}\.(?:npz|sw9-1)", name) for name in entries - {"HEAD"}):
                    raise ValueError("missing MANIFEST, explicit initialization required")
                key = _check_id(_bounded(self.folder / "HEAD", 64).decode("ascii"))
                if key == BASE:
                    raise ValueError("missing MANIFEST, explicit initialization required")
                self._legacy_state(_bounded(self._snapshot_path(key)), key)
            self.folder.chmod(0o700)
            manifest = dict(identity, uuid=str(uuid.uuid4()), strict=self.strict)
            _write(self.folder, "MANIFEST", json.dumps(manifest, sort_keys=True).encode(), json.loads)
            if not entries:
                self._publish(BASE)
            _sync(self.folder.parent)
        elif initialize is True:
            raise ValueError("store already initialized")
        self._manifest = _bounded(path, 1024)
        record = json.loads(self._manifest)
        self.uuid = str(uuid.UUID(record["uuid"]))
        if (record != dict(identity, uuid=self.uuid, strict=record["strict"]) or self.uuid == UNNUMBERED
                or type(record["strict"]) is not bool or (os.name != "nt" and self.folder.stat().st_mode & 0o077)):
            raise ValueError("wrong store permissions, schema, export or feature flags")
        self._numbered_store = record["strict"]
        self.strict |= record["strict"]
        self._recover_intent()

    def _recover_intent(self):
        """Finish cleanup of a strict object-first publication under flock."""
        path = self.folder / "INTENT"
        if not path.exists():
            return
        key = _sha(_bounded(path))
        current = self._current()
        obj = self.folder / (key + ".npz")
        if key != current and obj.exists():
            _, receipt = self._read(key)
            _, previous = self._read(current)
            if (not path.samefile(obj) or receipt["parent"].item() != current or
                    receipt["sequence"].item() != previous["sequence"].item() + 1):
                raise ValueError("invalid publication intent")
            obj.unlink()
            _sync(self.folder)
        path.unlink()
        _sync(self.folder)

    def _current(self):
        if _bounded(self.folder / "MANIFEST", 1024) != self._manifest:
            raise ValueError("MANIFEST changed")
        try:
            return _check_id(_bounded(self.folder / "HEAD", 64).decode("ascii"))
        except FileNotFoundError as exc:
            raise ValueError("missing HEAD") from exc

    def _publish(self, key):
        _write(self.folder, "HEAD", _check_id(key).encode(), lambda b: _check_id(b.decode()))

    def _set_receipt(self, key, meta):
        self.head = key
        self.parent = meta["parent"].item()
        self.sequence = meta["sequence"].item()
        self.restored_from = meta["request_source"].item() if meta["operation"].item() == "rollback" else None
        self._needs_original = "legacy_input" in meta
        self._legacy = meta["operation"].item() == LEGACY

    @property
    def state_key(self):
        """Target of the live rollback, or the publication itself for learned states."""
        return self.restored_from or self.head

    def state(self):
        """Learned state, excluding receipt and transaction ancestry."""
        result = {k: t.detach().numpy().copy() for k, t in self._tensors()}
        result.update({k: gen.get_state().numpy() for k, gen in self._generators().items()})
        result.update(cpu_rng=torch.get_rng_state().numpy(), schema=np.array(SCHEMA),
                      base=np.array(BASE), packed=np.array(self.packed), flags=u64(self.flags),
                      source=np.array(self.source), mode=np.array(self.mode),
                      original=np.frombuffer(self.original, dtype=np.uint8).copy())
        for k in ("step", "cursor", "replay", "start_cursor", "phase"):
            result[k] = u64(getattr(self, k))
        return result

    def pending_session(self):
        if not self.step:
            return None
        if self._needs_original:
            raise ValueError("legacy snapshot requires the original input")
        return Pending(self.source, self.phase, self.cursor, self.original[self.cursor-self.start_cursor:])

    def _receipt(self, parent=BASE, sequence=0, operation="base", source=BASE, losses=(), *, numbered=True):
        values = np.zeros(STEPS, dtype="<f8")
        values[:len(losses)] = losses
        # Unnumbered W13 writes retain deterministic content hashes across
        # stores. They can never acknowledge a numbered client's request.
        owner = self.uuid if numbered else UNNUMBERED
        return dict(parent=np.array(parent), uuid=np.array(owner), sequence=u64(sequence),
                    operation=np.array(operation, dtype="<U8"), request_source=np.array(source),
                    loss_count=u64(len(losses)), losses=values)

    def _validate(self, state, *, guarded=True, legacy_input=False):
        for k, ref in self._base.items():
            v = state[k]
            if v.dtype.kind == "f" and not np.isfinite(v).all():
                raise ValueError(f"nonfinite snapshot: {k}")
            if k.startswith(("blocks.", "alpha_44", "beta_44")) or k in ("schema", "base", "packed", "flags"):
                if v.tobytes() != ref.tobytes():
                    raise ValueError(f"wrong base, schema or frozen parameter: {k}")
        step, cursor, replay, start, phase = (state[k].item() for k in
                                              ("step", "cursor", "replay", "start_cursor", "phase"))
        if not step:
            if any(state[k].tobytes() != v.tobytes() for k, v in self._base.items()):
                raise ValueError("corrupt BASE state")
            return
        prior, index = divmod(step - 1, STEPS)
        old = prior * STEPS - start // WIDTH
        raw = state["original"].tobytes()
        _check_id(state["source"].item())
        if (phase != index + 1 or replay != (2 if prior and state["mode"].item() else 0)
                or start % WIDTH or old % 2 or not 0 <= old <= 2 * max(0, prior - 1)
                or cursor != start + WIDTH * min(phase, STEPS - replay)
                or (any(raw) if legacy_input else _sha(raw) != state["source"].item())):
            raise ValueError("invalid session, stream digest or byte cursor")
        if (not replay and state["pending"].any()) or state["reservoir"][cursor // WIDTH:].any():
            raise ValueError("invalid replay state")
        for k in ("cpu_rng", *self._generators()):
            try:
                torch.Generator().set_state(torch.from_numpy(state[k]))
            except RuntimeError as exc:
                raise ValueError("invalid RNG state") from exc
        self.adapters.validate(state, step)
        lo, hi = device.train.LOCKED["alpha_clamp"]
        for i, (p, a0, b0) in enumerate(self.anchors, 45):
            if state[f"adam_{i}_step"].item() != step or (state[f"adam_{i}_exp_avg_sq"] < 0).any():
                raise ValueError("invalid Adam clock or second moment")
            a, b = (torch.from_numpy(state[f"{k}_{i}"]) for k in ("alpha", "beta"))
            init = self.initial[i-44]
            mean = b0 + p * a0
            floor = torch.maximum(mean / (1 + p), -mean / (2 - p)).minimum(a0)
            expected = (b0 - p * (a - a0)).clamp(min=-2*a, max=a)
            rms = (a - a0).square().mean().sqrt()
            if ((a < torch.maximum(floor, lo * init)).any() or (a > hi * init).any()
                    or not torch.isfinite(a + b).all() or not torch.equal(b.view(torch.int32), expected.view(torch.int32))
                    or (guarded and rms > init[0] * (.125 if self._numbered_store else .125001))):
                raise ValueError("invalid P3b row anchor or radius")

    def _legacy_state(self, data, key, *, original=None, replay=None):
        """Validate the W13 formats before converting clocks or deriving cursors."""
        old = {k: v for k, v in self._base.items()
               if k not in ("flags", "start_cursor", "phase", "original", "mode")}
        old.update(parent=np.array(BASE), schema=np.array(LEGACY_U64))
        try:
            state = _arrays(data, key, old)
            schema = LEGACY_U64
        except _WrongFields:
            raise
        except ValueError:
            schema = LEGACY
            old["schema"] = np.array(schema)
            old.update({k: np.array(0, dtype="<i8") for k in COUNTERS})
            old.update({k: np.array(0., dtype="<f4") for k in ADAM_CLOCKS})
            state = _arrays(data, key, old)
        parent = _check_id(state.pop("parent").item())
        if parent == key or state["schema"].item() != schema:
            raise ValueError("invalid legacy parent or schema")
        step = state["step"].item()
        if (step <= 0 or (schema == LEGACY and step > 2**24)
                or any(state[k].item() != step for k in ADAM_CLOCKS)):
            raise ValueError("unverifiable legacy Adam clock")
        phase = 1 + (step - 1) % STEPS
        draws = state["replay"].item()
        mode = bool(draws) if replay is None else replay
        start = state["cursor"].item() - WIDTH * min(phase, STEPS - draws)
        if type(mode) is not bool or draws not in (0, 2) or start < 0:
            raise ValueError("invalid replay mode or cursor")
        if original is not None and (type(original) is not bytes or len(original) != device.TARGETS + 1
                                     or _sha(original) != state["source"].item()):
            raise ValueError("missing or mismatched legacy input")
        for k in ADAM_CLOCKS + COUNTERS:
            state[k] = u64(int(state[k].item()))
        # W13 did not persist the slice. An implicit rollback must still
        # authenticate its digest before completing a partial old session.
        raw = bytes(device.TARGETS + 1) if original is None else original
        state.update(schema=np.array(SCHEMA), flags=u64(0), phase=u64(phase),
                     start_cursor=u64(start), mode=np.array(mode),
                     original=np.frombuffer(raw, dtype=np.uint8).copy())
        self._validate(state, legacy_input=original is None)
        return state, parent, schema

    def _decode(self, data, key):
        receipt = self._receipt()
        optional = () if self._numbered_store else ("legacy_input", "pre_guard")
        fields = _arrays(data, key, {**self._base, **receipt}, optional=optional)
        meta = {k: fields.pop(k) for k in (*receipt, *optional) if k in fields}
        op = meta["operation"].item()
        n = meta["loss_count"].item()
        owner = meta["uuid"].item()
        if (_check_id(meta["parent"].item()) == key
                or (owner != self.uuid and (self._numbered_store or owner != UNNUMBERED))
                or meta["sequence"].item() == 0 or op not in ("learn", "rollback", "migrate", "w9")
                or (op == "w9" and self._numbered_store) or n > STEPS or not np.isfinite(meta["losses"]).all()
                or any(op != "rollback" or owner != UNNUMBERED or not meta[k].item()
                       for k in optional if k in meta)
                or np.any(meta["losses"][n:]) or (op in ("learn", "w9")) != bool(n)
                or (n and (n > fields["phase"].item() or fields["source"] != meta["request_source"]))):
            raise ValueError("invalid snapshot receipt")
        _check_id(meta["request_source"].item())
        self._validate(fields, guarded=op != "w9" and "pre_guard" not in meta,
                       legacy_input="legacy_input" in meta)
        return fields, meta

    def _snapshot_path(self, key):
        path = self.folder / (_check_id(key) + ".npz")
        backup = self.folder / (key + ".sw9-1")
        return backup if not path.exists() and backup.exists() else path

    def _read(self, key):
        if key == BASE:
            return self._base, self._receipt()
        try:
            data = _bounded(self._snapshot_path(key))
        except FileNotFoundError as exc:
            raise ValueError("missing snapshot") from exc
        try:
            return self._decode(data, key)
        except _WrongFields:
            if self._numbered_store:
                raise
            state, parent, schema = self._legacy_state(data, key)
            op = LEGACY if schema == LEGACY else "history"
            meta = self._receipt(parent, 0, op, key, numbered=False)
            meta["legacy_input"] = np.array(True)
            return state, meta


class OverlayReader(_Snapshots):
    """Authenticate a serving snapshot without allocating the FP32 backbone."""

    def __init__(self, export, folder, engine, *, k20c=False, k24=False, initialize=False):
        self.engine, self.folder = engine, Path(folder)
        self.strict, self.flags = True, int(k20c) | int(k24) << 1
        self._mutex, self._depth = threading.RLock(), 0
        if initialize or not self.folder.is_dir() or self.folder.is_symlink():
            raise ValueError("explicit initialization required")
        layers, shared, manifest = device.load_p3b(export)
        self.packed = _check_id(manifest["packed_sha256"])
        self.overlay = {k: v for k, v in shared.items() if k.startswith("blocks.11.ln")}
        self.anchors, self.initial = [], []
        bits = []
        for i, (raw, a, b) in enumerate(layers[44:], 44):
            self.overlay[f"alpha_{i}"] = a
            self.overlay[f"beta_{i}"] = b
            bit = torch.from_numpy(np.unpackbits(raw, axis=1, bitorder="big"))
            bits.append(bit)
            self.initial.append(torch.full_like(a, math.log(2. / math.sqrt(bit.shape[1]))).exp())
            if i > 44:
                self.anchors.append((bit.float().mean(1), a, b))
        self.adapters = k26.Adapters(shared["tok.weight"], bits, k20c, k24, device._CPUAdamW)
        self.step = self.cursor = self.replay = self.start_cursor = self.phase = self.sequence = 0
        self.mode = False
        self.original, self.source, self.head = bytes(device.TARGETS + 1), BASE, None
        with torch.random.fork_rng(devices=[]):
            # Only the embedding draws consume the global CPU generator
            # when loading Tiny(init_projections=False).
            torch.manual_seed(7)
            device.train.Tiny(layers=0, init_projections=False)
            self._base = self.state()
        with self.transaction():
            self._open_manifest(False)
            self.reload()

    def _generators(self):
        return {"rng": torch.Generator().manual_seed(8), **self.adapters.generators}

    def _tensors(self):
        yield from self.overlay.items()
        for i in range(45, 48):
            yield f"adam_{i}_step", torch.zeros((), dtype=torch.uint64)
            for name in ("exp_avg", "exp_avg_sq"):
                yield f"adam_{i}_{name}", torch.zeros_like(self.overlay[f"alpha_{i}"])
        yield "reservoir", torch.zeros(CAPACITY, WIDTH + 1, dtype=torch.uint8)
        yield "pending", torch.zeros(2, WIDTH + 1, dtype=torch.uint8)
        yield from self.adapters.tensors()

    @torch.no_grad()
    def reload(self):
        with self.transaction():
            key = self._current()
            state, meta = self._read(key)
            for name, t in self.adapters.tensors():
                t.copy_(torch.from_numpy(state[name]))
            if self.adapters.head:
                self.adapters.head.install()
                read = self.adapters.head.serving()
            overlay = {k: state[k] for k in self.overlay} if state["step"].item() else None
            self.engine.swap_last_block(overlay)
            if self.adapters.head:
                self.engine.read = read
            self._set_receipt(key, meta)
            self.step, self.cursor = state["step"].item(), state["cursor"].item()


class UpdateStore(_Snapshots):
    """One staged update, with compare-and-swap publication and durable replay."""

    def __init__(self, export, folder, *, engine=None, rollback_to=None, simd=None, low_ram=True,
                 k20c=False, k24=False, initialize=None):
        self.folder = Path(folder)
        self.flags = (int(k20c) | int(k24) << 1)
        self.strict = bool(self.flags) or initialize is not None
        if initialize is True or not self.strict:
            self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not self.folder.is_dir() or self.folder.is_symlink():
            raise ValueError("explicit initialization required")
        self._mutex = threading.RLock()
        self._depth = 0
        self.engine = engine
        torch.manual_seed(7)
        self.model, self.update, manifest = device.load(
            export, rescue=True, simd=simd, low_ram=low_ram,
            lazy_prefix=simd is not None and not low_ram)
        self.held = (Path(export) / "p3b_eval_slice.bin").read_bytes()
        self.packed = _check_id(manifest["packed_sha256"])
        self.update.bind_base(max_scale_rms=.125)
        self.anchors, self.initial = self.update.anchors, self.update.alpha_0
        self.adapters = k26.Adapters(self.model.tok.weight, self.update.bits, k20c, k24, device._CPUAdamW)
        if self.adapters.head:
            self.model.read_head = self.adapters.head
        self.step = self.cursor = self.replay = self.start_cursor = self.phase = 0
        self.mode = False
        self.pool = torch.zeros(CAPACITY, WIDTH + 1, dtype=torch.uint8)
        self.pending = torch.zeros(2, WIDTH + 1, dtype=torch.uint8)
        self.original = bytes(device.TARGETS + 1)
        self.source = self.head = BASE
        self.sequence = 0
        self._base = self.state()
        with self.transaction():
            self._open_manifest(initialize)
            self.update.strict_radius = self.strict
            if rollback_to is not None:
                if self.strict:
                    raise ValueError("use a numbered rollback")
                self._recover_to(rollback_to)
            else:
                self.reload()

    def _tensors(self):
        yield from device.overlay(self.update).items()
        for i, p in enumerate(self.update.alpha[1:], 45):
            for k, t in self.update.opt.state[p].items():
                yield f"adam_{i}_{k}", t
        yield "reservoir", self.pool
        yield "pending", self.pending
        yield from self.adapters.tensors()

    def _generators(self):
        return {"rng": self.update.rng, **self.adapters.generators}

    @torch.no_grad()
    def _restore(self, key, state, meta):
        for k, t in self._tensors():
            t.copy_(torch.from_numpy(state[k]))
        for k in ("step", "cursor", "replay", "start_cursor", "phase", "mode", "source"):
            setattr(self, k, state[k].item())
        self.original = state["original"].tobytes()
        self.update.step_n = self.step % STEPS
        self.update.install()
        if self.adapters.head:
            self.adapters.head.install()
        torch.set_rng_state(torch.from_numpy(state["cpu_rng"]))
        for name, gen in self._generators().items():
            gen.set_state(torch.from_numpy(state[name]))
        self._saved_step = self.step
        self._set_receipt(key, meta)
        self._request = self._retry = None
        self._losses = []
        self._refresh()

    def _refresh(self):
        if self.engine is not None:
            self.engine.swap_last_block(device.overlay(self.update) if self.step else None)
            if self.adapters.head:
                self.engine.read = self.adapters.head.serving()

    def reload(self):
        with self.transaction():
            self._recover_intent()
            key = self._current()
            self._restore(key, *self._read(key))
            self._gc()
            return key

    def _pins(self):
        path = self.folder / "PINS"
        if not path.exists():
            return set()
        pins = {_check_id(k) for k in json.loads(_bounded(path, 16384))}
        if len(pins) >= HISTORY or any(not (self.folder / (k + ".npz")).is_file() for k in pins):
            raise ValueError("invalid pins")
        return pins

    def pin(self, key, enabled=True):
        with self.transaction():
            self._read(key)
            pins = self._pins()
            if enabled and key != BASE:
                pins.add(key)
            else:
                pins.discard(key)
            if len(pins) >= HISTORY:
                raise ValueError("pin capacity exhausted")
            _write(self.folder, "PINS", json.dumps(sorted(pins)).encode(), json.loads)

    def _gc(self):
        pins = self._pins()
        files = sorted((p for p in self.folder.glob("*.npz") if re.fullmatch("[0-9a-f]{64}", p.stem)),
                       key=lambda p: p.stat().st_mtime_ns, reverse=True)
        keep = pins | {self.head}
        for p in files:
            if p.stem in keep:
                continue
            if len(keep) < HISTORY and self.head != BASE:
                keep.add(p.stem)
            else:
                p.unlink()
        _sync(self.folder)

    def _recover_to(self, target):
        """Explicit W13 recovery may bypass a corrupt object, never a missing HEAD."""
        self.head = self._current()
        try:
            self.sequence = self._read(self.head)[1]["sequence"].item()
        except ValueError:
            # Recover only implicit stores. A numbered store must never
            # reconstruct its request counter from a truncated history.
            for file in self.folder.glob("*.npz"):
                try:
                    _, meta = self._read(file.stem)
                except ValueError:
                    continue
                self.sequence = max(self.sequence, meta["sequence"].item())
        self.rollback(target)

    def _preserve_legacy(self, key):
        # Keep verified FP32-clock sources outside rolling retention, as in W13.
        original = self._snapshot_path(key)
        backup = self.folder / (key + ".sw9-1")
        if not backup.exists():
            os.link(original, backup)
            _sync(self.folder)
        elif not backup.samefile(original):
            raise ValueError("conflicting migration backup")

    def _identify(self, parent, request, operation, source, mode=None, stop=None):
        """Validate before training. Only an exact durable HEAD retry can deduplicate."""
        current = self._current()
        if request is None:
            if current != self.head:
                raise ValueError("stale parent")
            return None
        _check_id(parent)
        if (type(request) is not tuple or len(request) != 2 or request[0] != self.uuid
                or type(request[1]) is not int):
            raise ValueError("wrong request identity")
        seq = device.checked_u64(request[1])
        state, meta = self._read(current)
        if seq == meta["sequence"].item() and current != BASE:
            if (meta["uuid"].item() != self.uuid or meta["parent"].item() != parent
                    or meta["operation"].item() != operation
                    or meta["request_source"].item() != source
                    or operation == "learn" and (state["mode"].item() != mode or state["phase"].item() != stop)):
                raise ValueError("request conflict")
            self._restore(current, state, meta)
            _sync(self.folder)
            return meta["losses"][:meta["loss_count"].item()].tolist()
        if parent != current or current != self.head:
            raise ValueError("stale parent")
        if seq != device.checked_u64(self.sequence, 1):
            raise ValueError("wrong request sequence")
        return None

    def _commit(self, state, meta, evaluate=None):
        parent = meta["parent"].item()
        buf = io.BytesIO()
        np.savez(buf, **state, **meta)
        data = buf.getvalue()
        key = _sha(data)
        self._decode(data, key)
        self._restore(key, state, meta)
        if evaluate is not None:
            if self.engine is None:
                raise ValueError("evaluation requires a staged engine")
            accepted = evaluate(self.engine)
            if not isinstance(accepted, (bool, np.bool_)) or not accepted:
                raise ValueError("evaluation rejected update")
            self._refresh()  # clear the evaluator's KV cache before publication
        if self._current() != parent:
            raise ValueError("stale parent")
        _write(self.folder, key + ".npz", data, lambda raw: self._decode(raw, key), intent=self.strict)
        if self._current() != parent:
            raise ValueError("stale parent")
        self._publish(key)
        if self.strict:
            (self.folder / "INTENT").unlink()
        self._gc()
        return key

    @compatible_request
    def rollback(self, target=BASE, *, expected_parent, request_id):
        """Restore learned bytes under a new publication, even for unnumbered calls."""
        with self.transaction():
            retry = self._identify(expected_parent, request_id, "rollback", _check_id(target))
            if retry is not None:
                return self.head
            state, history = self._read(target)
            seq = request_id[1] if request_id else device.checked_u64(self.sequence, 1)
            meta = self._receipt(self.head, seq, "rollback", target, numbered=request_id is not None)
            if "legacy_input" in history:
                meta["legacy_input"] = np.array(True)
            if history["operation"].item() == "w9" or "pre_guard" in history:
                meta["pre_guard"] = np.array(True)
            if history["operation"].item() == LEGACY:
                self._preserve_legacy(target)
            try:
                return self._commit(state, meta)
            except Exception:
                self.reload()
                raise

    @compatible_request
    def save(self, *, expected_parent, request_id, evaluate=None):
        with self.transaction():
            try:
                if self._current() != self.head:
                    raise ValueError("stale parent")
                if request_id is not None and self._request is None and self.step == self._saved_step:
                    # The caller can retry just save after losing its ACK.
                    retry = self._identify(expected_parent, request_id, "learn",
                                           self.source, self.mode, self.phase)
                    if retry is not None:
                        return self.head
                if self._retry is not None:
                    if self._request != (expected_parent, request_id):
                        raise ValueError("save request mismatch")
                    self._read(self.head)
                    _sync(self.folder)
                    return self.head
                if self.step <= self._saved_step:
                    raise ValueError("no new updates")
                if self._request != (expected_parent, request_id):
                    raise ValueError("save request mismatch")
                if self._legacy:
                    self._read(self.head)
                    self._preserve_legacy(self.head)
                seq = request_id[1] if request_id else device.checked_u64(self.sequence, 1)
                op = "w9" if not self.strict and self.update.max_scale_rms is None else "learn"
                meta = self._receipt(self.head, seq, op, self.source, self._losses,
                                     numbered=request_id is not None)
                return self._commit(self.state(), meta, evaluate)
            except Exception:
                self.reload()
                raise

    def migrate(self, path, digest, original, *, expected_parent, request_id, replay=None):
        """Import a W13 snapshot into an empty, unflagged sw9-2 store.

        Old objects have no slice or mode flag. Require the matching slice for
        complete objects too, so a subsequent stream cannot drop its boundary.
        """
        with self.transaction():
            if self.flags or not self.strict or request_id is None or expected_parent != BASE:
                raise ValueError("migration requires a new bare store")
            if original is None:
                raise ValueError("missing legacy input")
            state, _, _ = self._legacy_state(_bounded(Path(path)), digest, original=original, replay=replay)
            retry = self._identify(expected_parent, request_id, "migrate", digest)
            if retry is not None:
                return self.head
            try:
                return self._commit(state, self._receipt(BASE, request_id[1], "migrate", digest))
            except Exception:
                self.reload()
                raise

    def _remember(self, row):
        n = self.cursor // WIDTH
        slot = n if n < CAPACITY else int(torch.randint(n + 1, (), generator=self.update.rng))
        if slot < CAPACITY:
            self.pool[slot].copy_(row)
        self.cursor = device.checked_u64(self.cursor, WIDTH)

    @compatible_request
    def advance(self, data=None, *, expected_parent, request_id, replay=None, stop=STEPS,
                observe=None, file_boundary=False):
        with self.transaction():
            resume = data is None
            if data is None:
                if not self.step:
                    raise ValueError("no pending input")
                if self._needs_original:
                    raise ValueError("legacy snapshot requires the original input")
                data = self.original
            if (type(data) is not bytes or len(data) != device.TARGETS + 1 or type(stop) is not int
                    or not 1 <= stop <= STEPS or replay is not None and type(replay) is not bool):
                raise ValueError("invalid stream length or stop step")
            source = _sha(data)
            start = self.step % STEPS
            mode = self.mode if replay is None and (start or resume) else bool(replay)
            if request_id is None and self._current() != self.head:
                # Old clients receive conflict on save. Do no stale work.
                return []
            retry = self._identify(expected_parent, request_id, "learn", source, mode, stop)
            if retry is not None:
                self._request = (expected_parent, request_id)
                self._retry = retry
                return retry
            if resume and not start:
                raise ValueError("no pending input")
            if request_id and self.step != self._saved_step:
                raise ValueError("save or reload the staged update first")
            if not start < stop:
                raise ValueError("invalid stop step")
            if start and (source != self.source or mode != self.mode):
                raise ValueError("wrong stream or mode for interrupted session")
            draws = self.replay if start else (2 if mode and self.step else 0)
            # Numbered sessions promise a resumable full intake. W13 also
            # supports a bounded final partial interval at the uint64 limit.
            end = STEPS if request_id else stop
            device.checked_u64(self.step, end - start)
            device.checked_u64(self.cursor, WIDTH * max(0, min(end, STEPS - draws) - start))
            if self.step and not start and (self.strict or self.replay) and not file_boundary:
                if not data.startswith(self.pending_session().tail):
                    raise ValueError("wrong stream overlap")
            if type(file_boundary) is not bool or file_boundary and (start or request_id):
                raise ValueError("invalid file boundary")
            if request_id is not None:
                for p in self.update.alpha[1:]:
                    if self.update.opt.state[p]["step"].item() != self.step:
                        raise ValueError("inconsistent Adam clock")
            self.adapters.reserve(self.step, end - start, device.checked_u64)
            rows = torch.tensor(list(data), dtype=torch.uint8).unfold(0, WIDTH + 1, WIDTH)
            if any(row.numpy().tobytes() in self.held for row in rows):
                raise ValueError("cannot train on the P3b holdout")
            admit = getattr(self.engine, "check_memory", None)
            if admit:
                admit(192 * 1024**2)
            self._request, self._retry = (expected_parent, request_id), None
            if self._needs_original:
                # A partial history reached here only after checking the digest.
                self.original = data
                self._needs_original = False
            if not start:
                self.start_cursor = self.cursor
                self.original, self.mode = data, mode
                self.source, self.update.step_n = source, 0
                self.replay = draws
                self.pending.zero_()
                if draws:
                    count = min(CAPACITY, self.cursor // WIDTH)
                    indices = torch.randperm(count, generator=self.update.rng)[:2]
                    self.pending.copy_(self.pool[indices])

            def completed(model, update):
                index = self.step % STEPS
                if admit:
                    admit(64 * 1024**2)
                self.adapters.learn(update, self.step)
                if index < STEPS - self.replay:
                    self._remember(rows[index])
                self.step = device.checked_u64(self.step, 1)
                self.phase = index + 1
                if observe is not None:
                    observe(self)

            try:
                if self.replay:
                    rows = torch.cat((rows[:-self.replay], self.pending[:self.replay]))
                tokens = rows[start:stop].long()
                self._losses = device.adapt_windows(self.model, self.update, tokens[:, :-1], tokens[:, 1:],
                                                    observe=completed)
                return list(self._losses)
            except Exception:
                self.reload()
                raise

if __name__ == "__main__":
    # Preserve the W13 research CLI. Use standalone.py for numbered v1 requests.
    import argparse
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
