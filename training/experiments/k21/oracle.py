"""Independent switch transition for preflight. Stock steps supply only gradients and float state."""
import torch
from model import stock


@torch.no_grad()
def predict(tr, done, treatment=True):
    """Read pre-update state, current gradients and a clone of the RNG. Do not mutate tr."""
    rng = torch.Generator().set_state(tr.rng.get_state())
    groups = {}
    for i, layer in enumerate(tr.layers):
        groups.setdefault(layer.weight.shape, []).append(i)
    votes = {}
    for indices in groups.values():
        stack = torch.stack([tr.layers[i].weight.grad for i in indices])
        votes.update(zip(indices, stock.ns3_batched(stack), strict=True))

    bits, evid, multipliers = [], [], []
    flips = tr.flips
    for i, old in enumerate(tr.bits):
        raw = votes[i]
        norm = raw.square().mean(1).sqrt().clamp_min(1e-8)
        v = torch.clip(-raw / norm[:, None], -3., 3.)
        if treatment:
            r = tr.alpha[i] / tr.alpha_0[i]
            u = torch.reciprocal(1. + r*r)
            g = 1. + (2/3) * (u - torch.mean(u))
            v = v * g[:, None]
        scale = tr.margin_scale
        mult = tr.eta_mult[i]
        z = (1. - scale * (1. - .98)) * tr.evid[i].float() + (12. - 10.5*done)*mult * (v*scale)
        whole = z.floor()
        rounded = whole + (torch.rand(old.shape, generator=rng) < z-whole)
        e = rounded.clamp(-127, 127).to(torch.int8)
        # Sign relative to the current bit gives one crossing condition in both directions.
        direction = 1 - 2*old.to(torch.int16)
        crossing = direction*e >= 64
        bits.append(old ^ crossing.byte())
        e[crossing] = (32*direction[crossing]).to(torch.int8)
        evid.append(e)
        count = crossing.sum().item()
        flips += count
        rate = count/old.numel()
        multipliers.append(mult * (.85 if rate > .015 else 1.05 if rate < 1e-5 and done > .2 else 1.))
    return bits, evid, multipliers, flips, rng.get_state()


def reference_step(model, tr, x, y, done, treatment):
    loss, _, tr.margin_scale = stock.chunked_margin_gated_loss(model, x, y)
    tr.begin()
    loss.backward()
    if treatment:
        expected = predict(tr, done)
    # AdamW uses the OLD bits. Its update is independent of the new bit decisions.
    tr.finish(done=done)
    if treatment:
        tr.bits, tr.evid, tr.eta_mult, tr.flips, state = expected
        if not torch.equal(tr.rng.get_state(), state):
            raise ValueError("rounding RNG consumption")
        tr.install()
