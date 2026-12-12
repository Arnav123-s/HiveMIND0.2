"""The only intervention. Run after row normalization and clipping, before accumulation."""


def gains(alpha, initial):
    """One FP32 temporary per row, no carried state. Use pre-AdamW scale."""
    u = (alpha / initial).square_().add_(1.).reciprocal_()
    return u.sub_(u.mean()).mul_(2 / 3).add_(1.)


def redistribute(vote, alpha, initial):
    vote.mul_(gains(alpha, initial)[:, None])
