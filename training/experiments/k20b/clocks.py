"""CPU BiVote with shared, checked uint64 Adam time and matched vote randomness."""
import struct

import torch

from .. import train


MAX = 2**64 - 1
COUNTERS = struct.Struct("<QQQ")


def check(value, reserve=0):
    if type(value) is not int or not 0 <= value <= MAX - reserve:
        raise OverflowError("uint64 counter")
    return value


class _Adam:
    """Dense CPU AdamW. Every parameter takes every step, including warmup."""

    def __init__(self, groups):
        self.steps, self.param_groups = 0, groups
        self.moments = [(torch.zeros_like(p), torch.zeros_like(p))
                        for group in groups for p in group["params"]]

    def zero_grad(self, *, set_to_none):
        for group in self.param_groups:
            for p in group["params"]:
                p.grad = None

    @torch.no_grad()
    def step(self):
        t = check(self.steps, 1) + 1
        moments = iter(self.moments)
        for group in self.param_groups:
            b1, b2 = group.get("betas", (.9, .95))
            lr, decay = group["lr"], group.get("weight_decay", .01)
            # Both corrections round to exactly one well before 8192 for
            # the locked betas <= .99. Never convert a large clock to float.
            size = lr / (1 - b1**t) if t < 8192 else lr
            scale = (1 - b2**t)**.5 if t < 8192 else 1.
            for p in group["params"]:
                m, v = next(moments)
                if decay:
                    p.mul_(1 - lr * decay)
                m.lerp_(p.grad, 1 - b1)
                v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                p.addcdiv_(m, (v.sqrt() / scale).add_(group.get("eps", 1e-8)), value=-size)
        self.steps = t


class Trainer(train.BiVote):
    def __init__(self, model, *, seed, extra=False, fast_sync=True, fast_ns3=True):
        super().__init__(model, seed=seed, fast_sync=fast_sync, fast_ns3=fast_ns3)
        if len(self.layers) != 4 * len(model.blocks) + int(extra):
            raise ValueError("unexpected switch layout")
        self.extra_rng = torch.Generator().manual_seed(seed ^ 0xA5A5A5A5) if extra else None
        self.capacity = sum(x.numel() for x in self.bits)

    def _optimizer(self, groups):
        return _Adam(groups)

    def clocks(self):
        return dict(step_n=check(self.step_n), flips=check(self.flips), adam=check(self.opt.steps))

    def _admit(self):
        if check(self.step_n, 1) != check(self.opt.steps, 1):
            raise ValueError("Adam time mismatch")
        check(self.flips, self.capacity)  # reserve even an all-switch flip before mutation

    def begin(self):
        self._admit()
        super().begin()

    def _row_gradients(self, i, g):
        super()._row_gradients(i, g)
        # Stock consumes its rounding draws immediately after this hook.
        if self.extra_rng is not None and i == len(self.layers) - 1:
            self.rng = self.extra_rng

    def finish(self, model=None, done=0.):
        self._admit()
        if any(layer.weight.grad is None for layer in self.layers) or any(
                p.grad is None for p in self.opt.param_groups[0]["params"]):
            raise ValueError("shared clock requires a dense update")
        common = self.rng
        try:
            super().finish(model, done)
        finally:
            self.rng = common

    def state_dict(self):
        """For immediate serialization of the local experiment, with both vote streams."""
        return dict(model=self.model.state_dict(), bits=self.bits, evidence=self.evid,
                    alpha=self.alpha, beta=self.beta, eta=self.eta_mult, margin=self.margin_scale,
                    moments=self.opt.moments, counters=COUNTERS.pack(*self.clocks().values()),
                    common=self.rng.get_state(),
                    extra=None if self.extra_rng is None else self.extra_rng.get_state())

    @torch.no_grad()
    def load_state_dict(self, data):
        step, flips, adam = COUNTERS.unpack(data["counters"])
        if step != adam or (data["extra"] is None) != (self.extra_rng is None):
            raise ValueError("clock or arm mismatch")
        self.model.load_state_dict(data["model"])
        tensors = [*self.bits, *self.evid, *self.alpha, *self.beta, *self.opt.moments]
        saved = [*data["bits"], *data["evidence"], *data["alpha"], *data["beta"], *data["moments"]]
        for dst, src in zip(tensors, saved, strict=True):
            if isinstance(dst, tuple):
                for a, b in zip(dst, src, strict=True):
                    a.copy_(b)
            else:
                dst.copy_(src)
        self.eta_mult, self.margin_scale = list(data["eta"]), data["margin"]
        self.rng.set_state(data["common"])
        if self.extra_rng is not None:
            self.extra_rng.set_state(data["extra"])
        self.step_n, self.flips, self.opt.steps = step, flips, adam
        self.install()
