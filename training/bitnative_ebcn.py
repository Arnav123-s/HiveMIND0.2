"""Stateless, integer-only EBCN nomination on main-group logical units."""


def nominate(net, state, target):
    """Return a single (cell id, slot) or None; never mutate net or state.

    Sources name rails, but EBCN intentionally uses their logical unit bits.
    Cell IDs index margins; logical IDs index activations and children.
    Raw input bits have no threshold/margin, so their ranking margin is zero.
    """
    offset = net.arch.inputs
    x = state.activations
    r = [x[offset + j] ^ t for j, t in zip(net.output, target)]
    H = sum(r)
    if not H:
        return None

    p = [m + 1 for m in state.margins[:net.arch.main_count]]
    credit = [0] * len(p)
    blast = [0] * len(p)
    for j, error in zip(net.output, r):
        credit[j] = (error << 1) - 1
        blast[j] = 1

    # Read each listener slot separately, including two rails of one parent.
    # Only adjacent main groups participate; no tap credit or blast.
    for group in reversed(net.main_groups[1:]):
        for u in group:
            for src, w in zip(net.cells[u].sources, net.weights[u]):
                parent = src // 2
                if w & (p[u] == x[parent]):
                    i = parent - offset
                    credit[i] += credit[u]
                    blast[i] += blast[u]

    best = None
    best_key = None
    for group in net.main_groups:
        for i in group:
            if credit[i] != H or blast[i] != H or p[i] not in (0, 1):
                continue
            degree = sum(u < net.arch.main_count for u in net.children.get(offset + i, ()))
            for s, (src, w) in enumerate(zip(net.cells[i].sources, net.weights[i])):
                j = src // 2
                if x[j] & (p[i] == w):
                    margin = state.margins[j - offset] if j >= offset else 0
                    key = (-degree, -margin, -i, -s)
                    if best_key is None or key > best_key:
                        best, best_key = (i, s), key
    return best
