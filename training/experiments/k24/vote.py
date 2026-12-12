"""K24's training-only signed evidence, built on the locked BiVote trainer."""
import copy
import math

import numpy as np
import torch

from ..train import BiVote

COUPLING = 1 / 128
HORIZON = 128
SCALE = 256
MAX_STEPS = 256 + 160 + 32  # Every stock Adam clock remains exactly representable.


class SignedVote(BiVote):
    """Keep the old fast evidence in a second, bounded signed counter.

    In the reset arm only, clear that counter on the *actual* crossing mask.
    In the matched arm keep the same damping and slow work but omit its feedback.
    The model and its prediction API are unchanged.
    """

    def __init__(self, model, seed, *, reset=False, enabled=True, matched=False):
        if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in model.parameters()):
            raise ValueError("K24 requires CPU FP32")
        super().__init__(model, seed=seed, fast=True)
        self.enabled, self.reset, self.matched = enabled, reset, matched
        self.slow = [torch.zeros_like(f, dtype=torch.int16) for f in self.evid] if enabled else []
        self.slow_rng = torch.Generator().manual_seed(seed + 2)

    def finish(self, model=None, done=0.0):
        if not 0 <= self.step_n < MAX_STEPS:
            raise ValueError("outside the K24 training clock")
        super().finish(model, done)

    def _commit_evidence(self, i, val):
        if not self.enabled:
            return super()._commit_evidence(i, val)

        # Both proposals use the OLD f and s, before any fast rounding or reset.
        # q = 256 s. The convex slow update stays within ±127 * 256 and
        # its entire dyadic grid is exact in FP32, including negative values.
        q, f = self.slow[i], self.evid[i]
        delta = q.float().mul_(1 / SCALE).sub_(f)
        if self.matched:
            val = val.add(f, alpha=-COUPLING)
        else:
            val = val.add(delta, alpha=COUPLING)
        raw = delta.mul_(-SCALE / HORIZON).add_(q)
        low = raw.floor()
        draw = torch.rand(q.shape, generator=self.slow_rng)
        q.copy_(low.add_(draw < raw.sub_(low)))

        flipped = super()._commit_evidence(i, val)
        if self.reset:
            q.masked_fill_(flipped, 0)
        return flipped

    def state_bytes(self):
        return super().state_bytes() + sum(q.nbytes for q in self.slow)

    def shuffle(self, seed):
        """Permute only slow evidence within each (matrix, row, bit, sign(f))."""
        if not self.enabled:
            raise ValueError("no slow evidence to shuffle")
        rng = np.random.default_rng(seed + 50000)
        changed = 0
        for q, bits, fast in zip(self.slow, self.bits, self.evid):
            before = q.clone()
            classes = 3 * bits.to(torch.int16) + fast.sign()
            for row, labels in zip(q.numpy(), classes.numpy()):
                for label in np.unique(labels):
                    mask = labels == label
                    row[mask] = rng.permutation(row[mask])
            changed += (q != before).sum().item()
        return changed / sum(q.numel() for q in self.slow)

    def state_dict(self):
        """Detached research snapshot between steps, including both vote streams."""
        return copy.deepcopy({
            "config": (1, self.enabled, self.reset, self.matched, self.model.heads, self.model.rotary),
            "model": self.model.state_dict(), "optimizer": self.opt.state_dict(),
            "step_n": self.step_n, "flips": self.flips,
            "eta_mult": self.eta_mult, "margin_scale": self.margin_scale,
            "bits": self.bits, "evid": self.evid, "slow": self.slow,
            "alpha": [a.detach() for a in self.alpha], "beta": [b.detach() for b in self.beta],
            "rng": self.rng.get_state(), "slow_rng": self.slow_rng.get_state(),
            "torch_rng": torch.get_rng_state(),
        })

    @torch.no_grad()
    def load_state_dict(self, state):
        """Restore a same-build training snapshot without sharing its storage."""
        def check_tensor(saved, dest):
            if (saved.shape != dest.shape or saved.dtype != dest.dtype
                    or saved.device.type != "cpu" or not torch.isfinite(saved).all()):
                raise ValueError("invalid K24 tensor")

        template = self.state_dict()
        if state.keys() != template.keys() or state["config"] != template["config"]:
            raise ValueError("incompatible K24 snapshot")
        step = state["step_n"]
        if type(step) is not int or not 0 <= step <= MAX_STEPS:
            raise ValueError("invalid K24 clock")
        if (type(state["flips"]) is not int or not 0 <= state["flips"] <= step * sum(b.numel() for b in self.bits)
                or len(state["eta_mult"]) != len(self.layers)
                or not all(math.isfinite(x) and x > 0 for x in state["eta_mult"])
                or (state["margin_scale"] is not None and not 0.35 <= state["margin_scale"] <= 1)):
            raise ValueError("invalid K24 governor")

        opt = state["optimizer"]
        if opt["param_groups"] != template["optimizer"]["param_groups"]:
            raise ValueError("incompatible optimizer")
        params = [p for group in self.opt.param_groups for p in group["params"]]
        if set(opt["state"]) != set(range(len(params) if step else 0)):
            raise ValueError("missing optimizer state")
        for i, record in opt["state"].items():
            if record["step"].item() != step:
                raise ValueError("Adam clock mismatch")
            for name in ("exp_avg", "exp_avg_sq"):
                check_tensor(record[name], params[i])
            if (record["exp_avg_sq"] < 0).any():
                raise ValueError("invalid Adam moment")

        for key in ("rng", "slow_rng", "torch_rng"):
            torch.Generator().set_state(state[key])
        if state["model"].keys() != template["model"].keys():
            raise ValueError("incompatible model")
        for name, value in state["model"].items():
            check_tensor(value, template["model"][name])
        for key in ("bits", "evid", "slow", "alpha", "beta"):
            for saved, dest in zip(state[key], getattr(self, key), strict=True):
                check_tensor(saved, dest)
        if (any((b > 1).any() for b in state["bits"])
                or any((f < -127).any() for f in state["evid"])
                or any((q.int().abs() > 127 * SCALE).any() for q in state["slow"])):
            raise ValueError("invalid binary evidence")
        names = {layer: name for name, layer in self.model.named_modules()}
        for i, layer in enumerate(self.layers):
            weight = state["alpha"][i][:, None] * state["bits"][i] + state["beta"][i][:, None]
            if not torch.equal(weight, state["model"][names[layer] + ".weight"]):
                raise ValueError("inconsistent installed weights")

        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(copy.deepcopy(opt))
        self.step_n, self.flips = step, state["flips"]
        self.eta_mult, self.margin_scale = list(state["eta_mult"]), state["margin_scale"]
        for key in ("bits", "evid", "slow", "alpha", "beta"):
            for saved, dest in zip(state[key], getattr(self, key)):
                dest.copy_(saved)
        self.rng.set_state(state["rng"])
        self.slow_rng.set_state(state["slow_rng"])
        torch.set_rng_state(state["torch_rng"])
