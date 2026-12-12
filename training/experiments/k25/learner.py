"""W13 research path only. The normal tied head and BiVote rules are unchanged."""
import numpy as np
import torch

from .. import train
from . import require
from .bank import Bank, BankFull


MAX = (1 << 64) - 1


def u64(value):
    if not isinstance(value, (int, np.uint64)) or not 0 <= int(value) <= MAX:
        raise OverflowError("uint64 clock")
    return np.uint64(value)


class Adam64(torch.optim.Optimizer):
    """Dense CPU AdamW. One checked uint64 clock for synchronously updated tensors.

    Torch's AdamW initializes FP32 step tensors and its uint64 add is unsupported.
    Keep its single-tensor math, using an exact Python integer for both exponents.
    """
    def __init__(self, groups):
        super().__init__(groups, dict(betas=(.9, .95), eps=1e-8, weight_decay=.01))
        self.clock = u64(0)

    @torch.no_grad()
    def step(self):
        tick = u64(int(self.clock) + 1)
        require(all(p.grad is not None for group in self.param_groups for p in group["params"]),
                "incomplete Adam step")
        for group in self.param_groups:
            a, b = group["betas"]
            lr = group["lr"]
            rate = lr / (1 - a ** int(tick))
            scale = (1 - b ** int(tick)) ** .5
            for p in group["params"]:
                state = self.state[p]
                if not state:
                    state.update(exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
                m, v = state["exp_avg"], state["exp_avg_sq"]
                if group["weight_decay"]:
                    p.mul_(1 - lr * group["weight_decay"])
                m.lerp_(p.grad, 1 - a)
                v.mul_(b).addcmul_(p.grad, p.grad, value=1 - b)
                denom = (v.sqrt() / scale).add_(group["eps"])
                p.addcdiv_(m, denom, value=-rate)
        self.clock = tick


class Vote(train.BiVote):
    """Store even the bounded Schmitt evidence in signed 64-bit lanes between ticks."""
    def _optimizer(self, groups):
        return Adam64(groups)

    def __init__(self, model, seed):
        super().__init__(model, seed=seed, fast=True)
        self.step_n = self.flips = self.targets = u64(0)
        self.evid = [e.long() for e in self.evid]

    def _adam_install(self):
        super()._adam_install()
        self.evid = [e.long() for e in self.evid]


class KeyedTiny(train.Tiny):
    def __init__(self, *, frozen=False):
        super().__init__(3, 64, heads=4)
        self.bank = Bank(frozen=frozen)

    def residual(self, x):
        h = self.tok(x)
        rope = train.rotary_tables(x.shape[1], self.d // self.heads, x.device)
        for block in self.blocks[:-1]:
            h = block(h, rope)
        return h + self.bank.read(x), rope

    def hidden(self, x):
        h, rope = self.residual(x)
        return self.lnf(self.blocks[-1](h, rope))


def make_vote(seed, arm):
    torch.manual_seed(seed)
    model = train.Tiny(3, 64, heads=4) if arm == "S" else KeyedTiny(frozen=arm == "F")
    return Vote(model, seed)


def update(vote, rows):
    x, y = rows[:, :-1], rows[:, 1:]
    model = vote.model
    tick = int(vote.step_n)
    require(int(vote.opt.clock) == tick, "optimizer clock divergence")
    next_tick = u64(tick + 1)
    targets = u64(int(vote.targets) + y.numel())
    u64(int(vote.flips) + sum(b.numel() for b in vote.bits))
    if isinstance(model, KeyedTiny):
        h, rope = model.residual(x)
        if not model.bank.frozen:
            h.retain_grad()
        hidden = model.lnf(model.blocks[-1](h, rope))
    else:
        hidden = model.hidden(x)
    loss, _, vote.margin_scale = train.margin_loss_from_hidden(model, hidden, y)
    vote.step(loss, min(tick / 416, 1.0))
    require(vote.step_n == vote.opt.clock == next_tick, "clock mismatch")
    vote.targets = targets
    if isinstance(model, KeyedTiny):
        # No target or gradient can enter the bank before this batch is finished.
        try:
            model.bank.learn(x, None if model.bank.frozen else h.grad)
        except BankFull:
            pass  # Refuse only the bank write. The minibatch still trains the decoder.
    return loss.detach().item()
