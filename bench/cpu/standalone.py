"""Serve and adapt one local P3b checkpoint. No network or GPU required."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from functools import wraps
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import threading

if sys.platform.startswith("linux"):
    import resource

if __package__:
    from .portable import available_cpus, limit_memory, peak_rss_bytes
else:
    from portable import available_cpus, limit_memory, peak_rss_bytes

DEFAULT_CAP = 2_000_000_000
DEEP_CAP = 2_500_000_000
ADDRESS_LIMIT = 9_500_000_000
CPU = Path(__file__).resolve().parent
EXPERIMENTS = CPU.parents[1] / "training" / "experiments"


def _imports():
    for directory in (CPU, EXPERIMENTS):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))


def _cap(request, deep_adapt):
    ceiling = DEEP_CAP if deep_adapt else DEFAULT_CAP
    if request is None:
        return ceiling
    if type(request) is not int or request <= 0:
        raise ValueError("RAM cap must be a positive byte count")
    return min(request, ceiling)


def limit_process(request=None, *, deep_adapt=False):
    """Set up an isolated worker. An RSS limit is never a virtual address limit.

    With no override Linux retains W13's separate address-space backstop.
    Legacy callers explicitly setting that backstop get its effective value.
    Standalone always clamps its own resident budget independently.
    """
    cap = _cap(request, deep_adapt)
    if sys.platform.startswith("linux"):
        try:
            lines = Path("/proc/self/status").read_text().splitlines()
            rss = next(int(s.split()[1]) * 1024 for s in lines if s.startswith("VmRSS:"))
        except (OSError, StopIteration, ValueError, IndexError):
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        if rss >= cap:
            raise MemoryError("RAM cap exceeded by process")
        if request is None or request >= ADDRESS_LIMIT:
            applied = limit_memory(ADDRESS_LIMIT)
            if request is not None:
                cap = applied
    else:
        cap = limit_memory(cap)
    # Avoid a full scan of the long-lived import graph during first learning.
    threshold, *older = gc.get_threshold()
    if 0 < threshold < 4096:
        gc.set_threshold(4096, *older)
    return cap


def open_engine(export, **options):
    _imports()
    from engine_b import StandaloneEngine
    return StandaloneEngine(export, **options)


def open_trainer(export, folder, **options):
    _imports()
    from update_store import UpdateStore
    return UpdateStore(export, folder, **options)


def open_deep_trainer(export, folder, **options):
    _imports()
    from full48 import FullStore
    return FullStore(export, folder, **options)


def _serialized(method):
    """One sequence owner. Only legacy callers may omit both request arguments."""
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._mutex:
            if not self.strict and not {"expected_parent", "request_id"}.intersection(kwargs):
                kwargs.update(expected_parent=None, request_id=None)
            elif kwargs.get("expected_parent") is None or kwargs.get("request_id") is None:
                raise TypeError("expected_parent and request_id are required")
            elif self.deep_adapt:
                raise ValueError("numbered requests require the last-block store")
            return method(self, *args, **kwargs)
    return call


def _transaction(store):
    return store.transaction() if hasattr(type(store), "transaction") else nullcontext()


def _training_threads(threads, override):
    """An explicit thread count fixes training too. Never inherit a prefill choice."""
    if override is None:
        override = threads
        if not override:
            omp_limit = os.environ.get("OMP_NUM_THREADS", "").split(",")[0].strip()
            limit = min(len(available_cpus()), int(omp_limit) if omp_limit.isdecimal() else 4)
            # Default to one of the measured laptop team sizes.
            override = 4 if limit >= 4 else 2 if limit >= 2 else 1
    if type(override) is not int or not 1 <= override <= 4:
        raise ValueError("training thread count must be in 1..4")
    return override


class Standalone:
    """Own generation, the active prefix and the durable store under one mutex."""

    def __init__(self, export, folder, *, threads=0, backend="auto", simd="auto",
                 cap_bytes=None, engine_factory=open_engine, trainer_factory=open_trainer,
                 deep_adapt=False, k20c=False, k24=False, initialize=None, training_threads=None):
        self.strict = bool(k20c or k24 or initialize is not None)
        if deep_adapt:
            if self.strict or trainer_factory is not open_trainer:
                raise ValueError("deep adaptation requires the guarded full-48 trainer")
            trainer_factory = open_deep_trainer
        self.deep_adapt = deep_adapt
        self._mutex = threading.RLock()
        self.export, self.folder = Path(export), Path(folder)
        self.simd, self.trainer_factory = simd, trainer_factory
        self.options = dict(k20c=k20c, k24=k24, initialize=initialize)
        self.training_threads = _training_threads(threads, training_threads)
        self.cap_bytes = _cap(cap_bytes, deep_adapt)
        # Engine B has its own 2 GB admission ceiling even in a deep worker.
        self.engine = engine_factory(self.export, threads=threads, backend=backend,
                                     cap_bytes=min(self.cap_bytes, DEFAULT_CAP))
        self._store = self.reader = None

    @property
    def store(self):
        # Legacy callers access the trainer explicitly through this attribute.
        return self._store if self.strict else self.attach()

    def _check_peak(self):
        peak = peak_rss_bytes()
        if peak > self.cap_bytes or (not self.deep_adapt and peak == self.cap_bytes):
            raise MemoryError("RAM cap exceeded by process")

    def attach(self):
        """Restore training only on explicit attachment or the first mutation."""
        with self._mutex:
            if self._store is None:
                import torch
                torch.set_num_threads(self.training_threads)
                options = self.options if self.strict else {}
                if self.trainer_factory is open_trainer:
                    self.engine.check_memory(512 * 1024**2)
                self._store = self.trainer_factory(self.export, self.folder, engine=self.engine,
                                                   simd=self.simd, **options)
                self.reader = None
                if self.trainer_factory in (open_trainer, open_deep_trainer):
                    kernels = getattr(self._store.update, "kernels", None)
                    self.engine.plan.update(training_threads=self.training_threads,
                                            training_backend=kernels.backend if kernels else "dense")
            self._check_peak()
            return self._store

    @contextmanager
    def _serving(self):
        with self._mutex:
            if self._store is None and self.reader is None:
                if self.deep_adapt or self.options["initialize"]:
                    self.attach()
                elif self.folder.is_symlink() or (self.folder.exists() and not self.folder.is_dir()):
                    raise ValueError("expected a private store directory")
                elif self.strict or (self.folder.is_dir() and any(
                        p.name not in (".deep-adapt", ".lock") for p in self.folder.iterdir())):
                    _imports()
                    import torch
                    from update_store import OverlayReader
                    torch.set_num_threads(self.training_threads)
                    self.reader = OverlayReader(self.export, self.folder, self.engine, **self.options)
            live = self._store if self._store is not None else self.reader
            with _transaction(live):
                if hasattr(type(live), "_current") and live._current() != live.head:
                    live.reload()
                yield
                self._check_peak()

    def prepare_inference(self):
        """Load durable inference state before a latency measurement."""
        with self._serving():
            return self.status()

    def status(self):
        """Describe the loaded publication without attaching a trainer to a cold read."""
        with self._mutex:
            store = self._store if self._store is not None else self.reader
            if store is None:
                _imports()
                from checkpoint_inputs import P3B_HASHES
                return dict(head=P3B_HASHES, step=0, cursor=0, sequence=0,
                            state_key=P3B_HASHES, restored_from=None)
            result = dict(head=store.head, step=store.step, cursor=store.cursor)
            if not self.deep_adapt:
                result.update(uuid=store.uuid, sequence=store.sequence, parent=store.parent,
                              state_key=store.state_key, restored_from=store.restored_from)
            return result

    def infer(self, data):
        with self._serving():
            return self.engine.forward(data)

    def decode(self, data):
        """Teacher-force a fresh sequence, one byte at a time, for cached parity."""
        if type(data) is not bytes or not 1 <= len(data) <= 512:
            raise ValueError("expected 1..512 bytes")
        import numpy as np
        with self._serving():
            return np.stack([self.engine._append(data[:i], token) for i, token in enumerate(data)])

    def generate(self, prompt, n, *, stop_byte=None):
        """Greedy continuation bytes. Slides and changed histories require prefill."""
        if type(prompt) is not bytes or not 1 <= len(prompt) <= 512 or type(n) is not int or n < 0:
            raise ValueError("expected a 1..512 byte prompt and nonnegative count")
        with self._serving():
            result = bytearray()
            if n:
                scores = self.engine.forward(prompt)[-1]
                for i in range(n):
                    token = int(scores.argmax())
                    result.append(token)
                    if token == stop_byte:
                        break
                    if i + 1 < n:
                        scores = self.engine._append(prompt, token)
                        prompt = (prompt + bytes([token]))[-512:]
            return bytes(result)

    @staticmethod
    def _request(store, parent, request_id):
        if request_id is not None:
            return dict(expected_parent=parent, request_id=request_id)
        if getattr(store, "strict", False) is True:
            raise ValueError("this store requires --expected-parent and --request-id")
        return {}

    @_serialized
    def learn(self, data=None, *, expected_parent, request_id, evaluate=None, **options):
        store = self.attach()
        request = self._request(store, expected_parent, request_id)
        with _transaction(store):
            losses = store.advance(data, **request, **options)
            try:
                self._check_peak()
            except MemoryError:
                store.reload()
                raise
            if evaluate is not None:
                request["evaluate"] = evaluate
            key = store.save(**request)
            self._check_peak()
            return losses if request_id is None else (losses, key)

    @_serialized
    def rollback(self, key=None, *, expected_parent, request_id):
        store = self.attach()
        request = self._request(store, expected_parent, request_id)
        result = store.rollback(**request) if key is None else store.rollback(key, **request)
        self._check_peak()
        return result

    def __enter__(self):
        return self

    def __exit__(self, *args):
        with self._mutex:
            self.engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("store", type=Path)
    parser.add_argument("--threads", type=int, default=0, help="0 tunes decode and prefill independently")
    parser.add_argument("--training-threads", type=int, help="fix the independent training team (1..4)")
    parser.add_argument("--ram-cap-bytes", type=int)
    modes = ("auto", "scalar", "avx512", "avx2", "neon")
    parser.add_argument("--backend", choices=modes, default="auto")
    parser.add_argument("--simd", choices=modes, default="auto")
    parser.add_argument("--deep-adapt", action="store_true",
                        help="use the separate guarded full-48 history")
    parser.add_argument("--k20c", action="store_true", help="enable the learned lagged read")
    parser.add_argument("--k24", action="store_true", help="track signed switch proposals without deploying flips")
    parser.add_argument("--expected-parent", metavar="SHA")
    parser.add_argument("--request-id", metavar="UUID:SEQ")
    parser.add_argument("--replay", action="store_true", default=None)
    parser.add_argument("--stop", type=int, default=8)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--init", action="store_true", help="initialize a numbered private store")
    action.add_argument("--infer", type=Path, help="prompt of 1..512 bytes")
    action.add_argument("--learn", type=Path, help="read 1,025 bytes for eight updates")
    action.add_argument("--resume", action="store_true", help="continue stored input at the next window")
    action.add_argument("--rollback", help="P3b or a retained snapshot digest")
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    if args.deep_adapt and "--deep-adapt" not in sys.argv[1:]:
        parser.error("spell out --deep-adapt to opt in to full-48 learning")
    if args.offset < 0:
        parser.error("negative offset")
    numbered = args.expected_parent is not None or args.request_id is not None
    extended = args.k20c or args.k24 or args.resume or args.replay or args.stop != 8
    if args.deep_adapt and (numbered or extended or args.init):
        parser.error("deep adaptation uses a separate unnumbered full-48 store")
    if (args.replay or args.stop != 8) and not (args.learn or args.resume):
        parser.error("--replay and --stop apply only to learning")
    if numbered and not (args.learn or args.resume or args.rollback is not None):
        parser.error("only mutations take a request ID")
    request = {}
    if numbered or (extended and not (args.init or args.infer)):
        if not args.expected_parent or not args.request_id:
            parser.error("numbered mutations require --expected-parent and --request-id")
        uid, _, seq = args.request_id.partition(":")
        if not seq.isdecimal():
            parser.error("use --request-id UUID:SEQ")
        request = dict(expected_parent=args.expected_parent, request_id=(uid, int(seq)))
    # A plain W13 command can create an implicit store. The manifest still
    # requires numbered mutations for a store created using --init.
    initialize = args.init if (args.init or extended or numbered) else None
    cap = limit_process(args.ram_cap_bytes, deep_adapt=args.deep_adapt)
    with Standalone(args.export, args.store, threads=args.threads, backend=args.backend,
                    simd=args.simd, cap_bytes=cap, deep_adapt=args.deep_adapt,
                    k20c=args.k20c, k24=args.k24, initialize=initialize,
                    training_threads=args.training_threads) as machine:
        result = dict(plan=machine.engine.plan, rss_cap_bytes=machine.cap_bytes)
        if args.rollback is not None:
            machine.rollback(None if args.rollback == "P3b" else args.rollback, **request)
        elif args.init:
            machine.attach()
        else:
            data = None
            if not args.resume:
                with (args.infer or args.learn).open("rb") as stream:
                    stream.seek(args.offset)
                    data = stream.read(513 if args.infer else 1025)
            if args.infer:
                logits = machine.infer(data)
                result.update(next_byte=int(logits[-1].argmax()), logits_sha256=hashlib.sha256(logits).hexdigest())
            elif numbered:
                result["losses"], _ = machine.learn(data, replay=args.replay, stop=args.stop, **request)
            else:
                options = {} if args.deep_adapt else dict(file_boundary=True)
                result["losses"] = machine.learn(data, **options)
        result.update(machine.status(), update_backend=machine.engine.plan["training_backend"])
        print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
