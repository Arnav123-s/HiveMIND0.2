"""Shared exact-match unit-vote primitive and append-only update engine."""
from dataclasses import dataclass

import numpy as np
import torch

ARMS = ("pyramid", "columns", "stack", "random", "pyramid_reverse")


@dataclass(frozen=True)
class Switch:
    mask: int
    value: int
    label: int
    group: int
    phase: str


def resolve_device(device):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use --device cpu")
    return device


def tensor(a, device):
    return torch.as_tensor(a, dtype=torch.int64, device=device)


def mask_for(wires):
    # Signed bit pattern works even for wire 64 (zero-based 63).
    return int(np.array(sum(1 << int(w) for w in wires), dtype=np.uint64).view(np.int64))


def matches(x, masks, values):
    return (x[:, None].bitwise_and(masks[None, :]) == values[None, :])


def bank_ids(x, selector):
    return ((x >> selector[0]) & 1) + 2 * ((x >> selector[1]) & 1)


def proposal_layout(arm, example, n_train, layer, selector):
    """Legal width profiles and raw-wire support (before guard/budget checks)."""
    stage = min(2, 3 * example // n_train)
    if arm in ("pyramid", "pyramid_reverse"):
        stage = 2 - stage if arm.endswith("reverse") else stage
        # Each layer contains all three scales, but the dominant width changes.
        widths = ((2, 2, 2, 4, 6), (2, 4, 4, 4, 6), (2, 4, 6, 6, 6))[stage]
        group = stage
    elif arm == "stack":
        widths = ((2,), (4,), (4,), (6,), (6,))[layer] if layer < 5 else ()
        group = layer
    else:
        widths = (4,)
        group = 0  # columns filled in the selected input's bank below
    eligible = tuple(w for w in range(64) if arm != "columns" or w not in selector)
    return widths, group, eligible


def missing_raw_wires(arm, example, n_train, layer, selector):
    """Every eligible wire can lead a permutation at any permitted width.

    This measures existence in proposal support, not sampling success or
    guard acceptance. Exhaustion of the shared budget is not architecture loss.
    """
    widths, _, eligible = proposal_layout(arm, example, n_train, layer, selector)
    if not widths or not any(0 < k <= len(eligible) for k in widths):
        return list(range(64))
    return sorted(set(range(64)) - set(eligible))


def proposals(arm, seed, phase_i, example, n_train, count, layer, selector):
    """Common per-example randomness; only the allowed wiring/ordering changes."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 911, phase_i, example]))
    widths, group, eligible = proposal_layout(arm, example, n_train, layer, selector)
    if not widths:
        return [], group  # fully frozen stack has no legal append
    masks = []
    for j in range(count):
        order = rng.permutation(64)
        u = int(rng.integers(0, 15))
        if arm == "columns":
            order = [w for w in order if w in eligible]
        masks.append(mask_for(order[:widths[u % len(widths)]]))
    return masks, group


def winner(votes):
    return votes.argmax(dim=1)  # deterministic lowest-class tie break


def signed_margin(votes, y):
    own = votes.gather(1, y[:, None]).squeeze(1)
    other = votes.clone()
    other.scatter_(1, y[:, None], -1)
    return own - other.max(dim=1).values


class Machine:
    """All organizations use the same unweighted, additive four-class vote pool.
    Columns gate switches before voting; stack skip-votes from every layer.
    """
    def __init__(self, arm, x, y, selector, device, switches=()):
        self.arm, self.x, self.y = arm, tensor(x, device), tensor(y, device)
        self.device, self.selector = device, selector
        self.banks = bank_ids(self.x, selector) if arm == "columns" else None
        self.votes = torch.zeros((len(x), 4), dtype=torch.int64, device=device)
        self.switches = []
        for s in switches:
            self.append(s)

    def fire(self, x, masks, values, group, banks=None):
        firing = matches(x, masks, values)
        if self.arm == "columns":
            if banks is None:
                banks = bank_ids(x, self.selector)
            firing &= banks[:, None] == group
        return firing

    def append(self, s):
        firing = self.fire(self.x, tensor([s.mask], self.device),
                           tensor([s.value], self.device), s.group, self.banks)[:, 0]
        self.votes[:, s.label] += firing
        self.switches.append(s)
        return firing

    def choose(self, masks, at, train, guard, group):
        """Score proposals on the revealed training prefix; reject guard violations.

        A proposed unit vote can only change the winner *to* its target label.
        Candidate ties are broken by original sampling order.
        Returns switch fields (or None), number guard-rejected.
        """
        label = int(self.y[at].item())
        masks = tensor(masks, self.device)
        values = masks & self.x[at]

        def effects(rows):
            votes = self.votes[rows]
            before = winner(votes)
            changed = votes.clone()
            changed[:, label] += 1
            changes_to_label = (before != label) & (winner(changed) == label)
            firing = self.fire(self.x[rows], masks, values, group,
                               None if self.banks is None else self.banks[rows])
            return before, changes_to_label, firing

        old, change, fire = effects(guard)
        protected = (old == self.y[guard]) & change
        rejected = (fire & protected[:, None]).any(dim=0)
        old, change, fire = effects(train)
        correct_label = self.y[train] == label
        sign = torch.where(correct_label, 1, -1)
        gain = ((fire & change[:, None]).to(torch.int64) * sign[:, None]).sum(dim=0)
        margin = (fire.to(torch.int64) * sign[:, None]).sum(dim=0)
        # Accept neutral accuracy moves only if they improve summed target evidence.
        feasible = ~rejected & (gain >= 0) & (margin > 0)
        score = gain * (2 * len(train) + 1) + margin
        score = torch.where(feasible, score, -1)
        i = int(score.argmax().item())
        chosen = (int(masks[i].item()), int(values[i].item()), label, group) if score[i].item() >= 0 else None
        return chosen, int(rejected.sum().item())
