"""Opt-in BiVote kernels. RNG generation and the Python governor are caller-owned."""
import torch


def vote(st, evid, gt, rnd, coeff, tau, reset, margin):
    # coeff contains the already-computed Python scalars, rounded to float32
    # exactly as in eager tensor/scalar multiplication. No random ops here.
    if margin:
        gt = gt * coeff[2]
    val = coeff[0] * evid.float() + coeff[1] * gt
    fl = torch.floor(val)
    e = (fl + (rnd < (val - fl)).float()).clamp(-127, 127).to(torch.int8)
    up = (st == 0) & (e >= tau)
    dn = (st == 1) & (e <= -tau)
    bits = torch.where(up, torch.ones_like(st), torch.where(dn, torch.zeros_like(st), st))
    e = torch.where(up, torch.full_like(e, reset), torch.where(dn, torch.full_like(e, -reset), e))
    return bits, e, (up | dn).sum()


def install(weight, bits, alpha, beta):
    weight.copy_(alpha[:, None] * bits.to(weight.dtype) + beta[:, None])


# Compile only pure tensor regions. Fullgraph rejects graph breaks instead of
# silently falling back; separate stage switches allow the T4 comparison.
_compiled_vote = None
_compiled_install = None


def compiled_vote(*args):
    global _compiled_vote
    if _compiled_vote is None:
        _compiled_vote = torch.compile(vote, fullgraph=True, dynamic=True)
    return _compiled_vote(*args)


def compiled_install(*args):
    global _compiled_install
    if _compiled_install is None:
        _compiled_install = torch.compile(install, fullgraph=True, dynamic=True)
    return _compiled_install(*args)
