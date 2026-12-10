"""Exact outcome DP for round-10 menus with one-time frozen-table charges.

An outcome includes score, the round-9 noisy-parity tie-break, and which
shared probability tables are actually used.  The latter prevents a table
being charged per record (or charged when no selected record needs it).
Each state retains the minimum serialized record length and, on a tie,
the lexicographically first plan in the supplied candidate menu order.
"""
from __future__ import annotations

TABLE_ENTRIES = {"Frozen3": 3, "Frozen24": 24}
TABLE_MASKS = {name: 1 << i for i, name in enumerate(TABLE_ENTRIES)}


def solve(rows, labels, tables, budget=2560, full_score=5):
    """Return the minimum-cost score-at-least frontier and best feasible plan.

    Tables (mode -> sequence of five-bit integers) describe one candidate
    outer-optimization scenario.  All options that use a table must use
    that same table; different scenarios must be evaluated separately.
    The frontier is unbudgeted, exact over the offered records, and includes
    shared table bits iff the plan uses the corresponding mode.  The chosen
    feasible plan, like round 9's, maximizes score, then noisy-parity full
    retention, then minimizes total bits, then option indices.  If even
    retaining one scale per pattern is infeasible, return the frontier and
    None for the allocation/outcome fields, rather than suppressing it.

    External frame lengths follow round 9's indexed-slot contract.  A
    caller charging fixed transport overhead can subtract it from budget
    (and add it to frontier charges) before/after this DP.
    """
    rows, labels = tuple(tuple(row) for row in rows), tuple(labels)
    if len(rows) != len(labels) or not rows or any(not row for row in rows):
        raise ValueError("need one nonempty option row per pattern")
    if budget < 0 or full_score < 1:
        raise ValueError("invalid budget or number of scales")
    tables = {name: tuple(entries) for name, entries in tables.items()}
    for name, entries in tables.items():
        if (name not in TABLE_ENTRIES or len(entries) != TABLE_ENTRIES[name]
                or any(type(q) is not int or not 0 <= q < 32 for q in entries)):
            raise ValueError("invalid five-bit table")

    table_bits_for_mask = {
        mask: sum(5 * n for name, n in TABLE_ENTRIES.items()
                  if mask & TABLE_MASKS[name])
        for mask in range(1 << len(TABLE_ENTRIES))
    }
    # (score, noisy full, table mask) -> (record bits, option indices).
    dp = {(0, 0, 0): (0, ())}
    for row, label in zip(rows, labels):
        # Within a slot, only the cheapest option for a given (score,
        # table mask) can be optimal; the noisy flag depends on score.
        reduced = {}
        for index, option in enumerate(row):
            if not 1 <= option.score <= full_score or option.bits < 1:
                raise ValueError("invalid candidate score or framed bit length")
            mask = TABLE_MASKS.get(option.name, 0)
            if mask and option.name not in tables:
                raise ValueError(f"{option.name} candidate needs a shared table")
            key = option.score, mask
            value = option.bits, index
            if key not in reduced or value < reduced[key]:
                reduced[key] = value
        choices = tuple((score, int(label == "noisy_parity" and score == full_score),
                         mask, cost, index)
                        for (score, mask), (cost, index) in reduced.items())
        nxt = {}
        for (score, noisy, mask), (bits, indices) in dp.items():
            for ds, dn, dm, db, index in choices:
                key = score + ds, noisy + dn, mask | dm
                cost = bits + db
                old = nxt.get(key)
                if old is None or cost <= old[0]:
                    plan = cost, indices + (index,)
                    if old is None or plan < old:
                        nxt[key] = plan
        dp = nxt

    # Minimize charged bits independently of the noisy tie-break for C(s).
    cost_by_score = {}
    best = None
    for (score, noisy, mask), (bits, indices) in dp.items():
        total = bits + table_bits_for_mask[mask]
        if score not in cost_by_score or total < cost_by_score[score]:
            cost_by_score[score] = total
        if total <= budget:
            key = -score, -noisy, total, indices
            if best is None or key < best[0]:
                best = key, mask, bits
    # Suffix minimum makes this score *at least*, including skipped scores.
    frontier = {}
    cheapest = None
    for score in range(max(cost_by_score), -1, -1):
        cost = cost_by_score.get(score)
        if cost is not None and (cheapest is None or cost < cheapest):
            cheapest = cost
        frontier[score] = cheapest
    frontier = dict(sorted(frontier.items()))
    result = {
        "budget": budget,
        "frontier": frontier,
        "allocation": None,
        "choice_indices": None,
        "score": None,
        "noisy_full": None,
        "used": None,
        "record_bits": None,
        "table_bits": None,
        "tables_used": (),
    }
    if best is not None:
        (neg_score, neg_noisy, total, indices), mask, bits = best
        allocation = tuple(row[i] for row, i in zip(rows, indices))
        result.update(allocation=allocation, choice_indices=indices,
                      score=-neg_score, noisy_full=-neg_noisy, used=total,
                      record_bits=bits, table_bits=table_bits_for_mask[mask],
                      tables_used=tuple(name for name, bit in TABLE_MASKS.items() if mask & bit))
    return result
