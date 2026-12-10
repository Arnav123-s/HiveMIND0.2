"""Stateful extension of the round-10 indexed allocator.

A counting record updates the stream's 24 KT contexts (and the optional
persistent boundary pair); another record type leaves them alone. Consequently a counting candidate's length is not a
constant per slot: it depends on the subset of earlier *counting* records.
This module enumerates that subset state exactly, with no beam or ideal
likelihood estimates. It retains round 10's score/noisy-full/cost/menu-order
objective, one-time table fees, and the indexed bit-length contract.

The pinned experiment already has a feasible score of 156. Only outcomes
with score >= min_score are enumerated; this yields an exact high-score
frontier (including the full-retention minimum) and budget optimum if the
old feasible score remains in the menu. This is exponential in the number
of counting-eligible jagged slots, not a general large-stream algorithm.
"""
from __future__ import annotations

from .round6_part_b import Option
from .round10_allocate import TABLE_ENTRIES, TABLE_MASKS
from . import round10_codec, round7_codec

# Round-11 boundary-coded records can reference the unchanged frozen tables.
OPTION_TABLE = {"Frozen3": "Frozen3", "Frozen24": "Frozen24",
                "CodedFrozen3": "Frozen3", "CodedFrozen24": "Frozen24"}
COUNTING_MODE = "StreamKT24"


class CountingCandidates:
    """The wire options for every slot and earlier counting-subset mask.

    Rows outside the jagged family are empty. Missing eligible entries are
    candidates outside the existing physical slot-frame range. Cache only
    tiny solved frontiers, not dynamic programming states: identical static
    prices can recur across frozen-table fit scenarios.
    """

    def __init__(self, rows):
        self.rows = tuple(rows)
        self.cache = {}

    def __getitem__(self, index):
        return self.rows[index]

    def __len__(self):
        return len(self.rows)


def counting_candidates(stream, *, persistent_boundary=False, force_single=False):
    """Precompute actual cheapest wire records, conditioned on each history.

    Masks use bits in jagged-slot order, not absolute slot order. The KT
    integer prior weights are 2*n+1; counts add regardless of the order of
    previous records, so they are exactly determined by the history mask.
    Source-derived counts are used *only* to construct priced candidates;
    the stream decoder instead replays selected records from bytes. With
    force_single, only interior context 0 receives visits; the boundary pair
    still advances identically for every selected counting record.
    """
    from . import round11_codec

    # Each entry is a flattened (zero, one) weight vector: 48 interior
    # weights, optionally followed by two boundary weights. Every counting
    # variant has the same next state. Appending the updated weights doubles
    # the subset table as each eligible jagged slot arrives.
    histories = [tuple([1] * (50 if persistent_boundary else 48))]
    stream = tuple(stream)
    remaining = sum(label == "jagged" for label, _ in stream)
    rows = []
    for label, grid in stream:
        if label != "jagged":
            rows.append({})
            continue
        remaining -= 1
        symbols = tuple(round10_codec.context_symbols(grid, 24, force_single=force_single))
        boundary, _ = round7_codec.transform(grid)
        chain_interval = round11_codec.boundary_interval(boundary)
        counts = [0] * 48
        for context, bit in symbols:
            counts[2 * context + bit] += 2
        if persistent_boundary:
            counts.extend(2 * boundary[1:].count(b) for b in (0, 1))
        options = {}
        updated = []
        for mask, weights in enumerate(histories):
            state = [list(weights[i:i+2]) for i in range(0, 48, 2)]
            bw = list(weights[48:]) if persistent_boundary else None
            record = round11_codec.counting_candidate(
                boundary, symbols, state, chain_interval=chain_interval,
                persistent_boundary_weights=bw, force_single=force_single)
            # An out-of-range record cannot be serialized by the unchanged
            # one-byte directory. Do not mistake it for a zero-bit option.
            if 3 <= len(record) <= 258:
                name = (round11_codec.PERSISTENT_MODE if record.startswith(round11_codec.PERSISTENT_TAG)
                        else COUNTING_MODE)
                options[mask] = Option(name, record, tuple(range(5)))
            if remaining:
                updated.append(tuple(a + b for a, b in zip(weights, counts)))
        rows.append(options)
        histories.extend(updated)
    return CountingCandidates(rows)


def _mask(option):
    return TABLE_MASKS.get(OPTION_TABLE.get(option.name), 0)


def _fixed_table_dp(choices, labels, rows, counting, full_score, max_loss, width):
    """Optimize for an allowed (prepaid) subset of tables.

    Noneligible slots commute with the counting-history DP (they can never
    change its state). Solve them separately, while storing menu indices in
    a fixed-width integer at their original slot positions; its numeric
    ordering is the round-10 lexicographic tie break. In the counting DP,
    for each history and loss keep the least (record bits, menu indices).
    """
    def shifted(index, slot):
        return index << (width * (len(rows) - 1 - slot))

    static = {(0, 0): (0, 0)}  # (loss, noisy full) -> (cost, index code)
    dp = [[(0, 0)] + [None] * max_loss]  # history mask -> losses
    for slot, (label, menu) in enumerate(zip(labels, choices)):
        opts = [(ds, cost, shifted(index, slot)) for ds, cost, index in menu]
        if counting is None or label != "jagged":
            nxt = {}
            for (loss, noisy), (cost, code) in static.items():
                for ds, db, dc in opts:
                    if loss + ds > max_loss:
                        continue
                    key = loss + ds, noisy + int(label == "noisy_parity" and ds == 0)
                    value = cost + db, code | dc
                    if key not in nxt or value < nxt[key]:
                        nxt[key] = value
            static = nxt
            continue

        states = len(dp)
        uncounted, counted = [], []
        for history, by_loss in enumerate(dp):
            # Static records do not touch shared counts, regardless of
            # whether their boundary and interior were coded or raw.
            keep = [None] * (max_loss + 1)
            for loss, previous in enumerate(by_loss):
                if previous is None:
                    continue
                cost, code = previous
                for ds, db, dc in opts:
                    target = loss + ds
                    if target > max_loss:
                        continue
                    candidate = cost + db, code | dc
                    if keep[target] is None or candidate < keep[target]:
                        keep[target] = candidate
            uncounted.append(keep)

            # All boundary variants update precisely the same shared weights.
            # Hence only the cheapest serialized variant is needed.
            option = counting[slot].get(history)
            if option is None:
                counted.append([None] * (max_loss + 1))
            else:
                dc = shifted(len(rows[slot]), slot)  # appended after static menu
                db = option.bits
                counted.append([None if old is None else (old[0] + db, old[1] | dc)
                                for old in by_loss])
        # Next history bit is unset for static, set for counting.
        dp = uncounted + counted

    # For a fixed allowed table subset, future counts no longer matter.
    jagged = [None] * (max_loss + 1)
    for by_loss in dp:
        for loss, value in enumerate(by_loss):
            if value is not None and (jagged[loss] is None or value < jagged[loss]):
                jagged[loss] = value
    result = {}
    for (static_loss, noisy), (static_cost, static_code) in static.items():
        for loss, value in enumerate(jagged):
            if value is None or loss + static_loss > max_loss:
                continue
            key = loss + static_loss, noisy
            candidate = static_cost + value[0], static_code | value[1]
            if key not in result or candidate < result[key]:
                result[key] = candidate
    return result


def solve(rows, labels, tables, budget=2560, *, counting=None, min_score=156, full_score=5):
    """Return a round-10-style allocation and exact high-score frontier.

    ``full`` is the minimum-charge all-scales solution, even over budget.
    ``frontier`` is exact only for scores >= min_score, by construction. The
    budget solution maximizes score, then noisy full, then minimizes charge
    and menu indices, just as round10_allocate.solve. A counting option is
    conceptually appended to the corresponding row, with its actual bits
    determined by the earlier chosen subset, not by an assumed training pass.

    Table availability is handled by enumerating prepaid subsets (at most
    four). For any legal plan with actual-used table mask M, the DP under
    allowance M finds a plan with no greater record cost for the same
    outcome. If that plan uses fewer tables its actual charge is even lower.
    Thus taking the exact actual charge of those winners is equivalent to
    the used-mask DP, without multiplying every subset state by four.
    """
    rows, labels = tuple(tuple(row) for row in rows), tuple(labels)
    if len(rows) != len(labels) or not rows or any(not row for row in rows):
        raise ValueError("need one nonempty static option row per pattern")
    if budget < 0 or full_score < 1 or not 0 <= min_score <= full_score * len(rows):
        raise ValueError("invalid budget or score range")
    if counting is not None and (full_score != 5 or len(counting) != len(rows)):
        raise ValueError("counting options require the five-scale stream geometry")
    tables = {name: tuple(entries) for name, entries in tables.items()}
    for name, entries in tables.items():
        if (name not in TABLE_ENTRIES or len(entries) != TABLE_ENTRIES[name]
                or any(type(q) is not int or not 0 <= q < 32 for q in entries)):
            raise ValueError("invalid five-bit table")
    for row in rows:
        for option in row:
            if not 1 <= option.score <= full_score or option.bits < 1:
                raise ValueError("invalid candidate score or record bits")
            if option.name in (COUNTING_MODE, "StreamKT24Boundary"):
                raise ValueError("counting records must be supplied by history")
            if _mask(option) and OPTION_TABLE[option.name] not in tables:
                raise ValueError("frozen candidate needs a shared table")
    full = full_score * len(rows)
    max_loss = full - min_score
    width = max(len(row) for row in rows).bit_length()
    mask_available = sum(TABLE_MASKS[name] for name in tables)
    best_outcomes = {}  # (loss, noisy) -> (charged bits, index code, record bits, actual mask)

    def unpack(code):
        indices = tuple((code >> (width * (len(rows) - 1 - i))) & ((1 << width) - 1)
                        for i in range(len(rows)))
        allocation = []
        history = 0
        bit = 1
        actual_mask = 0
        for slot, (label, row, index) in enumerate(zip(labels, rows, indices)):
            if index == len(row):
                if counting is None or label != "jagged":
                    raise AssertionError("invalid decoded counting choice")
                option = counting[slot][history]
                history |= bit
            else:
                option = row[index]
            if label == "jagged":
                bit <<= 1
            actual_mask |= _mask(option)
            allocation.append(option)
        return indices, tuple(allocation), actual_mask

    for allowance in range(1 << len(TABLE_ENTRIES)):
        if allowance & ~mask_available:
            continue
        # Under this allowed table set, the cheapest static option per score
        # dominates all others with the same score and next counting state.
        choices = []
        for row in rows:
            reduced = {}
            for index, option in enumerate(row):
                if _mask(option) & ~allowance:
                    continue
                loss = full_score - option.score
                value = option.bits, index
                if loss <= max_loss and (loss not in reduced or value < reduced[loss]):
                    reduced[loss] = value
            choices.append(tuple((loss, cost, index) for loss, (cost, index) in sorted(reduced.items())))
        choices = tuple(choices)
        key = choices, labels, full_score, max_loss, width, tuple(map(len, rows))
        cache = counting.cache if isinstance(counting, CountingCandidates) else None
        if cache is not None and key in cache:
            outcomes = cache[key]
        else:
            outcomes = _fixed_table_dp(choices, labels, rows, counting, full_score, max_loss, width)
            if cache is not None:
                cache[key] = outcomes
        for outcome, (bits, code) in outcomes.items():
            _, allocation, actual_mask = unpack(code)
            assert bits == sum(o.bits for o in allocation)
            fee = sum(5 * n for name, n in TABLE_ENTRIES.items() if actual_mask & TABLE_MASKS[name])
            value = bits + fee, code, bits, actual_mask
            if outcome not in best_outcomes or value < best_outcomes[outcome]:
                best_outcomes[outcome] = value

    def result(outcome, value):
        if outcome is None:
            return {"allocation": None, "choice_indices": None, "score": None, "noisy_full": None,
                    "used": None, "record_bits": None, "table_bits": None, "tables_used": ()}
        loss, noisy = outcome
        total, code, bits, actual_mask = value
        indices, allocation, decoded_mask = unpack(code)
        assert actual_mask == decoded_mask
        assert sum(o.score for o in allocation) == full - loss
        return {"allocation": allocation, "choice_indices": indices, "score": full-loss,
                "noisy_full": noisy, "used": total, "record_bits": bits, "table_bits": total-bits,
                "tables_used": tuple(name for name, mask in TABLE_MASKS.items() if actual_mask & mask)}

    costs = {}
    best = None
    cheapest_full = None
    for outcome, value in best_outcomes.items():
        loss, noisy = outcome
        score = full - loss
        total, code, _, _ = value
        if score not in costs or total < costs[score]:
            costs[score] = total
        key = -score, -noisy, total, code
        if total <= budget and (best is None or key < best[0]):
            best = key, outcome, value
        if loss == 0 and (cheapest_full is None or key < cheapest_full[0]):
            cheapest_full = key, outcome, value
    frontier = {}
    cheapest = None
    for score in range(full, min_score-1, -1):
        if score in costs and (cheapest is None or costs[score] < cheapest):
            cheapest = costs[score]
        frontier[score] = cheapest
    return {"budget": budget, "frontier": dict(sorted(frontier.items())),
            **(result(best[1], best[2]) if best else result(None, None)),
            "full": result(cheapest_full[1], cheapest_full[2]) if cheapest_full else result(None, None)}
