"""T2: exact legal-addition cost, not a stochastic proposal timeout."""
from training.experiments.switch_org.machine import Machine, Switch, winner

CONFIGS = ("unfrozen", "frozen_no_bypass", "frozen_live_bypass",
           "frozen_all_paths", "reachable_over_budget")


def separation(margins, x, eligible):
    """Minimum unit-vote additions to make pair answers (0, 1).

    Legal proposals are nonempty exact matches on subsets of eligible wires.
    A shared match is possible when any eligible bit agrees; private matches
    when any differs. Unit votes can be repeated, as in the chassis. Return an
    explicit witness, or None if no finite sequence can work (before budget).
    """
    a, b = margins  # votes for 1 minus votes for 0; ties choose 0
    shared = next((w for w in eligible if not ((x[0] ^ x[1]) >> w & 1)), None)
    private = next((w for w in eligible if (x[0] ^ x[1]) >> w & 1), None)
    bound = abs(a) + abs(b) + 2
    best = None
    for k in range(-bound, bound+1) if shared is not None else (0,):
        n0, n1 = max(0, a+k), max(0, 1-b-k)
        if private is None and (n0 or n1):
            continue
        cost = abs(k) + n0 + n1
        if best is not None and cost >= len(best):
            continue
        best = []
        if k:
            mask = 1 << shared
            best += [Switch(mask, x[0] & mask, int(k > 0), 0, "phase2")] * abs(k)
        if n0 or n1:
            mask = 1 << private
            best += [Switch(mask, x[0] & mask, 0, 0, "phase2")] * n0
            best += [Switch(mask, x[1] & mask, 1, 0, "phase2")] * n1
    return best


def run(seed, cfg):
    # Rotate physical bit identities over paired seeds. Phase 1 is balanced:
    # the designated bit has both values for each stable label.
    import numpy as np
    raw = list(np.random.default_rng(seed).permutation(4))
    base, designated = int(raw[0]), int(raw[1])
    bm, dm = 1 << base, 1 << designated
    rows = list(range(16))
    labels = [int(bool(r & bm)) for r in rows]
    phase1 = Machine("random", rows, labels, (0, 1), "cpu")
    # One guarded legal switch exactly fits the phase-1 stable rule.
    at = next(i for i,r in enumerate(rows) if r & bm)
    from training.experiments.switch_org.machine import tensor
    choice, _ = phase1.choose([bm], at, tensor(range(16), "cpu"), tensor(range(16), "cpu"), 0)
    phase1.append(Switch(*choice, "phase1"))
    out = []
    for name in CONFIGS:
        relay = name in ("frozen_live_bypass", "frozen_all_paths")
        # Optional existing feature-only relay is a declared structural control,
        # not learned on the future exception. Its output is exact-match(dm,dm).
        pair = [0, dm]
        if relay:
            pair[1] |= 1 << 4
        frozen = set() if name in ("unfrozen", "reachable_over_budget") else {designated}
        if name == "frozen_all_paths":
            frozen.add(4)
        eligible = sorted(set(range(4+int(relay))) - frozen)
        remaining = 0 if name == "reachable_over_budget" else cfg.freeze_budget
        m = Machine("random", pair, [0, 1], (0, 1), "cpu", phase1.switches)
        margins = (m.votes[:, 1] - m.votes[:, 0]).tolist()
        witness = separation(margins, pair, eligible)
        cost = None if witness is None else len(witness)
        status = "UNREACHABLE" if cost is None else "OVER_BUDGET" if cost > remaining else "REACHED"
        if witness is not None:
            for s in witness:
                assert all(w in eligible for w in range(5) if s.mask & (1 << w))
                m.append(s)
            assert winner(m.votes).tolist() == [0, 1]
        out.append({"configuration": name, "designated": designated, "frozen": sorted(frozen),
                    "eligible": eligible, "raw_pair": [0, dm], "tuple_with_relay": pair, "initial_margins": margins,
                    "phase1_accuracy": float((winner(phase1.votes) == phase1.y).double().mean()),
                    "phase1_switches": len(phase1.switches), "remaining": remaining,
                    "status": status, "cost": cost, "witness": None if witness is None else
                    [{"mask": s.mask, "value": s.value, "label": s.label} for s in witness]})
    return out
