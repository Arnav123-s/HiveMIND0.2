"""Thin QR for one backward through each CPU projection, with no saved graph."""
import torch

if __package__:
    from . import train
else:
    import train


class _Workspace:
    """One shape, owned by a single update session. No saved training state."""

    def __init__(self, left, right):
        tokens, rows = left.shape
        rank = min(tokens, rows)
        # Match linalg.qr's column-major outputs, including for wide inputs.
        self.q = left.new_empty(rank, rows).T
        self.r = left.new_empty(tokens, rank).T
        self.rx = left.new_empty(rank, right.size(1))
        self.product = torch.empty_like(self.rx)
        self.gram = left.new_empty(rank, rank)
        self.square = torch.empty_like(self.gram)
        self.vote = left.new_empty(rows, right.size(1))

    def run(self, left, right):
        torch.linalg.qr(left.T, mode="reduced", out=(self.q, self.r))
        x = torch.mm(self.r, right, out=self.rx)
        # rank <= left width <= right width. This is the non-transposed
        # train.ns3 branch. Preserve every separate FP32 rounding.
        x.div_(x.norm() + 1e-8)
        for _ in range(train.LOCKED["ns_steps"]):
            gram = torch.mm(x, x.T, out=self.gram)
            square = torch.mm(gram, gram, out=self.square)
            gram.mul_(-4.7750).add_(square.mul_(2.0315))
            torch.mm(gram, x, out=self.product)
            x.mul_(3.4445).add_(self.product)
        return torch.mm(self.q, x, out=self.vote)


@torch.no_grad()
def subspace_ns3(x, dy, *, scratch=None):
    """G = dY.T X = Q (R X). NS-3 commutes with the isometry Q.

    Keep the actual weight gradient for Adam. Forming R X here avoids an
    additional projection of the full gradient. Even a rank-deficient dY
    is fine because the thin Q still spans its columns after transposition.
    """
    if (x.ndim != 2 or dy.ndim != 2 or x.size(0) != dy.size(0) or
            not x.size(0) or any(v.device.type != 'cpu' or v.dtype != torch.float32
                                for v in (x, dy))):
        raise ValueError("expected aligned FP32 CPU token matrices")
    # For tall G, factor G.T instead. This also keeps the many zero or
    # tiny dY columns of the pre-GELU projection out of the Householder
    # vectors. Roundoff in those rows gets amplified by BiVote's row RMS.
    # NS-3 commutes with transpose, so the polynomial is unchanged.
    tall = dy.size(1) > x.size(1)
    left, right = (x, dy) if tall else (dy, x)
    if scratch is None:
        q, r = torch.linalg.qr(left.T, mode="reduced")
        vote = q @ train.ns3(r @ right, train.LOCKED["ns_steps"])
    else:
        # The caller consumes this borrowed vote before the next projection.
        key = (left.shape, right.shape)
        if key not in scratch:
            scratch[key] = _Workspace(left, right)
        vote = scratch[key].run(left, right)
    return vote.T if tall else vote


class Projections:
    """Capture on the result of dispatch so the S-W10 autograd path is covered."""

    def __init__(self, kernels, dense=False):
        self.kernels = kernels
        self.dense = dense
        self.inputs = {}
        self.gradients = {}
        self.scratch = {} if kernels.fast_full else None
        kernels.check_forward = True

    def __call__(self, layer, x):
        kernels = self.kernels
        y = kernels.project(layer, x)
        if not self.dense:
            if layer in self.inputs:
                raise RuntimeError("projection reused before consuming its gradient")
            self.inputs[layer] = x.detach().flatten(0, 1)

            def capture(grad):
                if layer in self.gradients:
                    raise RuntimeError("expected one accumulated gradient per projection")
                self.gradients[layer] = grad.detach().flatten(0, 1)

            y.register_hook(capture)
        return y

    def vote(self, layer, g):
        if self.dense:
            return train.ns3(g, train.LOCKED["ns_steps"])
        if layer not in self.gradients:
            raise RuntimeError("missing output gradient")
        return subspace_ns3(self.inputs.pop(layer), self.gradients.pop(layer),
                            scratch=self.scratch)
