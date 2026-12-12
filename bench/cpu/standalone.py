"""Serve and adapt one P3b checkpoint on a Linux CPU. No network or GPU required."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from functools import wraps
import hashlib
import json
from pathlib import Path
import resource
import sys
import threading

DEFAULT_CAP = 2_000_000_000
CPU = Path(__file__).resolve().parent
EXPERIMENTS = CPU.parents[1] / "training" / "experiments"


def _imports():
    for directory in (CPU, EXPERIMENTS):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))


def limit_process(request=DEFAULT_CAP):
    """Admit by RSS. Do not use an RSS request as a virtual memory limit."""
    if request <= 0:
        raise ValueError("RAM cap must be positive")
    cap = min(request, DEFAULT_CAP)
    rss = next(int(line.split()[1]) * 1024 for line in Path("/proc/self/status").read_text().splitlines()
               if line.startswith("VmRSS:"))
    if rss >= cap:
        raise MemoryError("RAM cap exceeded by process")
    # Preserve the separate W13 address-space backstop for legacy workers
    # explicitly requesting the old multi-GB virtual-memory allowance.
    if request >= 9_500_000_000:
        limits = resource.getrlimit(resource.RLIMIT_AS)
        old = min([9_500_000_000] + [v for v in limits if v != resource.RLIM_INFINITY])
        resource.setrlimit(resource.RLIMIT_AS, (old, old))
    return cap


def open_engine(export, **options):
    _imports()
    from engine_b import StandaloneEngine
    return StandaloneEngine(export, **options)


def open_trainer(export, folder, **options):
    _imports()
    from update_store import UpdateStore
    return UpdateStore(export, folder, **options)


def _serialized(method):
    """One sequence owner. Legacy W13 callers may omit both request arguments."""
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._mutex:
            if not self.strict and not {"expected_parent", "request_id"}.intersection(kwargs):
                kwargs.update(expected_parent=None, request_id=None)
            elif kwargs.get("expected_parent") is None or kwargs.get("request_id") is None:
                raise TypeError("expected_parent and request_id are required")
            return method(self, *args, **kwargs)
    return call


def _transaction(store):
    return store.transaction() if hasattr(type(store), "transaction") else nullcontext()


class Standalone:
    """Own the generation, active prefix and store under one model mutex."""

    def __init__(self, export, folder, *, threads=0, backend="auto", simd="auto",
                 cap_bytes=DEFAULT_CAP, engine_factory=open_engine, trainer_factory=open_trainer,
                 k20c=False, k24=False, initialize=None, training_threads=1):
        if not 1 <= training_threads <= 4:
            raise ValueError("invalid training thread count")
        self._mutex = threading.RLock()
        self.export, self.folder = Path(export), Path(folder)
        self.simd, self.trainer_factory = simd, trainer_factory
        self.strict = bool(k20c or k24 or initialize is not None)
        self.options = dict(k20c=k20c, k24=k24, initialize=initialize)
        self.training_threads = training_threads
        self.cap = limit_process(cap_bytes)
        self.engine = engine_factory(self.export, threads=threads, backend=backend, cap_bytes=self.cap)
        self._store = self.reader = None

    @property
    def store(self):
        # Accessing W13's trainer attribute is an explicit request to attach.
        # Ordinary inference never pays for the trainer.
        return self._store if self.strict else self.attach()

    def attach(self):
        """Restore the trainer only on explicit attachment or the first update."""
        with self._mutex:
            if self._store is None:
                import torch
                torch.set_num_threads(self.training_threads)
                options = self.options if self.strict else {}
                if self.trainer_factory is open_trainer:
                    # Full FP32 backbone, checkpoint conversion and first backward.
                    self.engine.check_memory(512 * 1024**2)
                self._store = self.trainer_factory(self.export, self.folder, engine=self.engine,
                                                   simd=self.simd, **options)
                self.reader = None
                if self.trainer_factory is open_trainer:
                    kernels = self._store.update.kernels
                    self.engine.plan.update(training_threads=self.training_threads,
                                            training_backend=kernels.backend if kernels else "dense")
            return self._store

    @contextmanager
    def _serving(self):
        with self._mutex:
            if self._store is None and self.reader is None:
                if self.options["initialize"]:
                    self.attach()
                elif self.strict or (self.folder / "MANIFEST").exists() or (self.folder / "HEAD").exists():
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

    def infer(self, data):
        with self._serving():
            return self.engine.forward(data)

    def generate(self, prompt, n):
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
                    if i + 1 < n:
                        scores = self.engine._append(prompt, token)
                        prompt = (prompt + bytes([token]))[-512:]
            return bytes(result)

    @_serialized
    def learn(self, data=None, *, expected_parent, request_id, evaluate=None, **options):
        store = self.attach()
        request = {} if request_id is None else dict(expected_parent=expected_parent, request_id=request_id)
        with _transaction(store):
            losses = store.advance(data, **request, **options)
            if evaluate is not None:
                request["evaluate"] = evaluate
            key = store.save(**request)
            return losses if request_id is None else (losses, key)

    @_serialized
    def rollback(self, key=None, *, expected_parent, request_id):
        store = self.attach()
        request = {} if request_id is None else dict(expected_parent=expected_parent, request_id=request_id)
        return store.rollback(**request) if key is None else store.rollback(key, **request)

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
    parser.add_argument("--training-threads", type=int, default=1)
    parser.add_argument("--ram-cap-bytes", type=int, default=DEFAULT_CAP)
    parser.add_argument("--backend", choices=("auto", "scalar", "avx512"), default="auto")
    parser.add_argument("--simd", choices=("auto", "scalar", "avx512", "avx2", "neon"), default="auto")
    parser.add_argument("--k20c", action="store_true", help="enable the learned lagged read")
    parser.add_argument("--k24", action="store_true", help="track signed switch proposals without deploying flips")
    parser.add_argument("--expected-parent", metavar="SHA")
    parser.add_argument("--request-id", metavar="UUID:SEQ")
    parser.add_argument("--replay", action="store_true", default=None)
    parser.add_argument("--stop", type=int, default=8)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--init", action="store_true", help="initialize a private store")
    action.add_argument("--infer", type=Path, help="prompt of 1..512 bytes")
    action.add_argument("--learn", type=Path, help="read 1,025 bytes for eight updates")
    action.add_argument("--resume", action="store_true", help="continue stored input at the next window")
    action.add_argument("--rollback", help="P3b or a retained snapshot digest")
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    if args.offset < 0:
        parser.error("negative offset")
    cap = limit_process(args.ram_cap_bytes)
    if args.learn or args.resume or args.rollback:
        if not args.expected_parent or not args.request_id:
            parser.error("learning and rollback require --expected-parent and --request-id")
        uid, _, seq = args.request_id.partition(":")
        if not seq.isdecimal():
            parser.error("use --request-id UUID:SEQ")
        request = dict(expected_parent=args.expected_parent, request_id=(uid, int(seq)))
    with Standalone(args.export, args.store, threads=args.threads, backend=args.backend,
                    simd=args.simd, cap_bytes=cap, k20c=args.k20c, k24=args.k24,
                    initialize=args.init, training_threads=args.training_threads) as machine:
        result = dict(plan=machine.engine.plan)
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
            else:
                result["losses"], _ = machine.learn(data, replay=args.replay, stop=args.stop, **request)
        store = machine.store or machine.reader
        result.update(head=store.head, step=store.step, cursor=store.cursor,
                      uuid=store.uuid, sequence=store.sequence)
        print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
