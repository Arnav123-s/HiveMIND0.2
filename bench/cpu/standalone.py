"""Serve and adapt one P3b checkpoint on a Linux CPU. No network or GPU required."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import resource
import sys

DEFAULT_CAP = 9_500_000_000


def limit_process(request=DEFAULT_CAP):
    """Set a process-wide ceiling in dedicated workers, including the FP32 trainer."""
    if request <= 0:
        raise ValueError("RAM cap must be positive")
    limits = resource.getrlimit(resource.RLIMIT_AS)
    cap = min(request, DEFAULT_CAP, *(v for v in limits if v != resource.RLIM_INFINITY))
    # Fail before importing tensor libraries if this process already exceeds the cap.
    vm = next(int(line.split()[1]) * 1024 for line in Path("/proc/self/status").read_text().splitlines()
              if line.startswith("VmSize:"))
    if vm >= cap:
        raise MemoryError("RAM cap exceeded by process")
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    # Torch's import graph is long lived. On fresh CPython workers the
    # default nursery can trigger a full graph scan during the first learn.
    # Keep automatic collection and inherited generation ratios intact.
    threshold, *older = gc.get_threshold()
    if 0 < threshold < 4096:
        gc.set_threshold(4096, *older)
    return cap


def open_engine(export, **options):
    from engine_b import EngineB
    return EngineB(export, **options)


def open_trainer(export, folder, **options):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training" / "experiments"))
    from update_store import UpdateStore
    return UpdateStore(export, folder, **options)


def open_deep_trainer(export, folder, **options):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training" / "experiments"))
    from full48 import FullStore
    return FullStore(export, folder, **options)


class Standalone:
    """One owner per live model. Only durable publications change inference."""

    def __init__(self, export, folder, *, threads=0, backend="auto", simd="auto",
                 cap_bytes=DEFAULT_CAP, engine_factory=open_engine, trainer_factory=open_trainer,
                 deep_adapt=False):
        if deep_adapt:
            if trainer_factory is not open_trainer:
                raise ValueError("deep adaptation requires the guarded full-48 trainer")
            trainer_factory = open_deep_trainer
        self.export, self.folder = Path(export), Path(folder)
        self.simd, self.trainer_factory = simd, trainer_factory
        self.engine = engine_factory(self.export, threads=threads, backend=backend, cap_bytes=cap_bytes)
        self.store = None

    def attach(self):
        """Load HEAD and install its overlay before the first inference or update."""
        if self.store is None:
            import torch
            torch.set_num_threads(self.engine.plan["prefill_threads"])
            self.store = self.trainer_factory(self.export, self.folder, engine=self.engine, simd=self.simd)
        return self.store

    def infer(self, data):
        self.attach()
        return self.engine.forward(data)

    def learn(self, data, **options):
        store = self.attach()
        losses = store.advance(data, **options)
        store.save()
        return losses

    def rollback(self, key=None):
        store = self.attach()
        return store.rollback() if key is None else store.rollback(key)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("store", type=Path)
    parser.add_argument("--threads", type=int, default=0, help="0 tunes decode and prefill independently")
    parser.add_argument("--ram-cap-bytes", type=int, default=DEFAULT_CAP)
    parser.add_argument("--backend", choices=("auto", "scalar", "avx512", "avx2", "neon"), default="auto")
    parser.add_argument("--simd", choices=("auto", "scalar", "avx512", "avx2", "neon"), default="auto")
    parser.add_argument("--deep-adapt", action="store_true",
                        help="use guarded full-48 learning and its separate STORE/.deep-adapt history")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--infer", type=Path, help="prompt of 1..512 bytes")
    action.add_argument("--learn", type=Path, help="read 1,025 bytes for eight updates")
    action.add_argument("--rollback", help="P3b or a retained snapshot digest")
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    # Preserve existing argparse shortcuts, but require an explicit mode switch.
    if args.deep_adapt and "--deep-adapt" not in sys.argv[1:]:
        parser.error("spell out --deep-adapt to opt in to full-48 learning")
    if args.offset < 0:
        parser.error("negative offset")
    cap = limit_process(args.ram_cap_bytes)
    with Standalone(args.export, args.store, threads=args.threads, backend=args.backend,
                    simd=args.simd, cap_bytes=cap, deep_adapt=args.deep_adapt) as machine:
        result = dict(plan=machine.engine.plan)
        if args.rollback is not None:
            machine.rollback(None if args.rollback == "P3b" else args.rollback)
        else:
            with (args.infer or args.learn).open("rb") as stream:
                stream.seek(args.offset)
                data = stream.read(513 if args.infer else 1025)
            if args.infer:
                logits = machine.infer(data)
                result.update(next_byte=int(logits[-1].argmax()),
                              logits_sha256=hashlib.sha256(logits).hexdigest())
            else:
                result["losses"] = machine.learn(data)
        store = machine.store
        result.update(head=store.head, step=store.step, cursor=store.cursor,
                      update_backend=store.update.kernels.backend)
        print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
