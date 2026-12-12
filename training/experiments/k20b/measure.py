"""Both arms use identical timing and a crossover to cancel fixed core effects."""
import hashlib
import os
from time import perf_counter_ns

import torch

from .model import update


def digest(*tensors):
    h = hashlib.sha256()
    for x in tensors:
        h.update(x.detach().numpy().tobytes())
    return h.hexdigest()


def identity(model, tr):
    # The experimental projection is appended after all shared matrices.
    n = 4 * len(model.blocks)
    return digest(*(v for k, v in model.state_dict().items() if not k.startswith("memory.")),
                  *tr.bits[:n], *tr.evid[:n], *tr.alpha[:n], *tr.beta[:n], tr.rng.get_state())


class Timer:
    def __init__(self, cpus, barrier):
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        if torch.version.cuda is not None or torch.get_num_threads() != 1:
            raise RuntimeError("requires single-thread CPU-only torch")
        self.first, = os.sched_getaffinity(0)
        self.second, = set(cpus) - {self.first}
        self.barrier = barrier
        self.steps, self.forwards, self.cores = [], [], []

    def pin(self, flip):
        self.barrier.wait()  # neither worker migrates onto its still-timed peer
        cpu = self.second if flip else self.first
        os.sched_setaffinity(0, {cpu})
        if os.sched_getaffinity(0) != {cpu}:
            raise RuntimeError("CPU pin lost")
        self.cores.append(cpu)

    def step(self, model, trainer, row, i):
        self.barrier.wait()
        start = perf_counter_ns()
        loss = update(model, trainer, row, i)
        self.steps.append(perf_counter_ns() - start)
        return loss

    @torch.no_grad()
    def forward(self, model, rows, warm, count):
        # Warm both placements equally. No evaluation, export or updates
        # overlap the peer's last step or any measured forward.
        self.barrier.wait()
        for side in (0, 1):
            self.pin(side)
            for j in range(warm + count // 2):
                x = rows[j, :1, :-1]
                self.barrier.wait()
                start = perf_counter_ns()
                y = model(x)
                ns = perf_counter_ns() - start
                if j >= warm:
                    self.forwards.append(ns)
                if y.shape != (1, 512, 256) or not torch.isfinite(y).all():
                    raise ValueError("invalid 512-byte forward")
        self.barrier.wait()
        self.pin(False)

    def receipt(self):
        return dict(step_ns=self.steps, forward_ns=self.forwards, placements=self.cores)
