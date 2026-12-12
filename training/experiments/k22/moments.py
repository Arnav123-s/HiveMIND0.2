"""Bounded, label-free conditional drift correction for a byte model.

Call observe once after each fresh optimizer batch. Fit once per read burst.
Only the evaluation harness knows where books begin or which one to omit.
"""

import hashlib
import random

from ..k13.data import require
from ..k13.engine import as_windows, torch

WIDTH, VOCAB = 128, 256
DECAY = (4095 / 4096, 31 / 32)
PAYLOAD_BYTES = 835_344


def solve(slow, fast):
    """Remove the shift explained by changing feature frequencies alone."""
    g, c = ((slow + fast) * 0.5).split((WIDTH, VOCAB), dim=1)
    dg, dc = (slow - fast).split((WIDTH, VOCAB), dim=1)
    g.diagonal().add_(0.05)
    factor = torch.linalg.cholesky(g)
    fit = torch.cholesky_solve(c, factor)
    drift = torch.cholesky_solve(dc - dg @ fit, factor)
    require(torch.isfinite(drift).all(), "nonfinite drift")
    return drift


class Contrast:
    """Two exponentially weighted joint moments, with no lifetime clock."""

    __slots__ = ("codes", "sums", "mass")

    def __init__(self):
        rng = random.Random(22001)
        self.codes = tuple(
            torch.tensor(
                [2 * rng.getrandbits(1) - 1 for _ in range(VOCAB * size)],
                dtype=torch.int8,
            ).view(VOCAB, size)
            for size in (63, 64, 64)
        )
        self.sums = torch.zeros(2, WIDTH, WIDTH + VOCAB, dtype=torch.double)
        self.mass = torch.zeros(2, dtype=torch.double)
        require(self.nbytes == PAYLOAD_BYTES, "memory layout")

    @property
    def nbytes(self):
        return sum(t.nbytes for t in (*self.codes, self.sums, self.mass))

    def digest(self):
        h = hashlib.sha256()
        for t in (*self.codes, self.sums, self.mass):
            h.update(t.numpy())
        return h.hexdigest()

    def features(self, x):
        """x is [windows, visible bytes]. Do not roll across a window boundary."""
        a, b, d = self.codes
        z = torch.zeros((*x.shape, WIDTH), dtype=torch.double)
        z[..., 0] = 1
        z[..., 1:64] = a[x]
        z[:, 1:, 64:] = b[x[:, :-1]] * d[x[:, 1:]]
        return z

    @torch.no_grad()
    def observe(self, fresh):
        require(len(fresh) == 64 * 9, "expected one fresh training batch")
        rows = as_windows(fresh)
        x = self.features(rows[:, :-1]).reshape(-1, WIDTH)
        y = rows[:, 1:].reshape(-1, 1)
        labels = x.new_zeros(len(x), VOCAB).scatter_(1, y, 1.0)
        joint = (x.T @ torch.cat((x, labels), dim=1)) / len(x)
        self.decay()
        self.sums.add_(joint)
        self.mass.add_(1)

    def decay(self):
        """A missing observation still consumes one tick in the offline control."""
        for i, rho in enumerate(DECAY):
            self.sums[i].mul_(rho)
            self.mass[i].mul_(rho)

    @torch.no_grad()
    def fit(self):
        if not self.mass.any():
            return self.sums.new_zeros(WIDTH, VOCAB)
        require(
            0 < self.mass[0] <= 4096 and 0 < self.mass[1] <= 32,
            "invalid effective mass",
        )
        return solve(*(self.sums / self.mass[:, None, None]))

    def correction(self, x, drift):
        return (self.features(x) @ drift).mul_(10).tanh_().mul_(0.6)

    def predict(self, x, live_logits, drift):
        """The caller supplies one causal forward and a read-only fitted matrix."""
        require(live_logits.shape == (*x.shape, VOCAB), "logit shape")
        return live_logits.double() + self.correction(x, drift)
