"""Round-5 A2: fixed-total messages in an 8x8 quadtree of strict votes.

The root count T is public, and messages are addressed by their positions in a
fixed tree. Neither T nor message framing contributes to the message-bit cost.
Every internal node constructs its message from its four child messages and T,
never from the underlying cells.
"""

from __future__ import annotations

from itertools import product

ROOT_LEVEL = 3
CELLS = 4 ** ROOT_LEVEL


def capacity(level: int) -> int:
    if not 0 <= level <= ROOT_LEVEL:
        raise ValueError("invalid tower level")
    return 4 ** level


def count_bounds(level: int, total: int) -> tuple[int, int]:
    """The remaining cells can supply between zero and their full capacity."""
    n = capacity(level)
    if not 0 <= total <= CELLS:
        raise ValueError("public total outside 0..64")
    return max(0, total - (CELLS - n)), min(n, total)


def majority(level: int, count: int) -> int:
    """Strict majority: even-size ties are zero."""
    return int(2 * count > capacity(level))


def majority_varies(level: int, total: int) -> bool:
    lo, hi = count_bounds(level, total)
    return majority(level, lo) != majority(level, hi)


def message_width(level: int, total: int) -> int:
    if level == ROOT_LEVEL:
        # T determines the root vote and is already public.
        count_bounds(level, total)
        return 0
    if majority_varies(level + 1, total):
        return 2 * level + 1
    return int(majority_varies(level, total))


def leaf_message(bit: int, total: int) -> str:
    if bit not in (0, 1):
        raise ValueError("expected a single binary cell")
    return str(bit) if message_width(0, total) else ""


def combine(level: int, total: int, children: tuple[str, ...]) -> str:
    """Build the parent message using only public T and four child messages."""
    if not 1 <= level <= ROOT_LEVEL or len(children) != 4:
        raise ValueError("expected four child messages at a noncell node")
    child_width = message_width(level - 1, total)
    if any(len(msg) != child_width or set(msg) - {"0", "1"} for msg in children):
        raise ValueError("malformed child message")
    width = message_width(level, total)
    if not width:
        return ""
    # In this tower a node whose message must contain information about
    # its count or majority has children carrying full counts.
    if child_width != 2 * (level - 1) + 1:
        raise ValueError("child messages do not carry counts")
    count = sum(int(msg, 2) for msg in children)
    if width == 1:
        return str(majority(level, count))
    return format(count, f"0{width}b")


def decode_majority(level: int, total: int, message: str) -> int:
    if len(message) != message_width(level, total):
        raise ValueError("wrong message width")
    if not message:
        lo, hi = count_bounds(level, total)
        vote = majority(level, lo)
        if vote != majority(level, hi):
            raise ValueError("ambiguous absent message")
        return vote
    if len(message) == 1:
        return int(message, 2)
    return majority(level, int(message, 2))


def decode_count(level: int, total: int, message: str) -> int | None:
    """Return a full count if carried, or if it is already fixed by T."""
    if len(message) != message_width(level, total):
        raise ValueError("wrong message width")
    if len(message) == 2 * level + 1:
        return int(message, 2)
    lo, hi = count_bounds(level, total)
    return lo if lo == hi else None


def local_configurations() -> dict:
    """Exhaust all feasible ordered child-count quadruples, once per level.

    Every feasible quadruple is realizable: the four child counts can be
    assigned independently within their disjoint blocks, and the outstanding
    T - sum(counts) ones can be placed among the cells outside the parent.
    Positions need not be tested separately because their geometry, capacity,
    and message rules are identical.
    """
    # Independent oracle: enumerate every full-grid attainable pair (local
    # count, outside count). Do not use the message builder's interval rules.
    attainable = {
        (j, t): {
            k for k in range(4 ** j + 1)
            if t - k in range(CELLS - 4 ** j + 1)
        }
        for j in range(ROOT_LEVEL + 1) for t in range(CELLS + 1)
    }
    votes = {
        (j, t): {int(k > (4 ** j) // 2) for k in counts}
        for (j, t), counts in attainable.items()
    }
    widths = {
        (j, t): (0 if j == ROOT_LEVEL else
                 (4 ** j).bit_length() if len(votes[j + 1, t]) == 2 else
                 int(len(votes[j, t]) == 2))
        for j in range(ROOT_LEVEL + 1) for t in range(CELLS + 1)
    }

    def oracle_message(j, t, k):
        width = widths[j, t]
        if not width:
            return ""
        if width == 1:
            return str(int(k > (4 ** j) // 2))
        return f"{k:0{width}b}"

    checked_by_level = {}
    incorrect = {"majorities": 0, "counts": 0, "widths": 0}
    first_error = None
    for j in range(1, ROOT_LEVEL + 1):
        checked = 0
        # Enumerate ordered configurations, not just their summed counts.
        combinations = tuple(product(range(4 ** (j - 1) + 1), repeat=4))
        for t in range(CELLS + 1):
            possible = attainable[j, t]
            width = widths[j, t]
            for ks in combinations:
                k = sum(ks)
                if k not in possible:
                    continue
                checked += 1
                children = tuple(
                    leaf_message(c, t) if j == 1 else oracle_message(j - 1, t, c)
                    for c in ks
                )
                msg = combine(j, t, children)
                bad_width = (len(msg) != width or
                             any(len(child) != widths[j - 1, t] for child in children))
                bad_vote = (decode_majority(j, t, msg) != int(k > 4 ** j // 2) or
                            any(decode_majority(j - 1, t, child) != int(c > 4 ** (j - 1) // 2)
                                for child, c in zip(children, ks)))
                # A message carrying the prescribed full count, or a count
                # uniquely implied by T, must decode to exactly that count.
                actual_count = decode_count(j, t, msg)
                expected_count = k if width == (4 ** j).bit_length() or len(possible) == 1 else None
                bad_count = actual_count != expected_count
                for child, c in zip(children, ks):
                    child_has_count = (widths[j - 1, t] == (4 ** (j - 1)).bit_length() or
                                       len(attainable[j - 1, t]) == 1)
                    if decode_count(j - 1, t, child) != (c if child_has_count else None):
                        bad_count = True
                incorrect["widths"] += bad_width
                incorrect["majorities"] += bad_vote
                incorrect["counts"] += bad_count
                if first_error is None and (bad_width or bad_vote or bad_count):
                    first_error = {"level": j, "T": t, "child_counts": list(ks),
                                   "message": msg, "child_messages": list(children),
                                   "wrong_width": bad_width, "wrong_vote": bad_vote,
                                   "wrong_count": bad_count}
        checked_by_level[str(j)] = checked
    return {
        "local_configurations_checked": sum(checked_by_level.values()),
        "local_configurations_by_level": checked_by_level,
        "incorrect_majorities": incorrect["majorities"],
        "incorrect_counts": incorrect["counts"],
        "incorrect_widths": incorrect["widths"],
        "first_local_error": first_error,
    }


def tower_messages(grid: tuple[tuple[int, ...], ...]) -> dict[tuple[int, int, int], str]:
    """Encode a concrete 8x8 array, with a fixed address for every nonroot node.

    Keys index (level, block row, block column). Only leaf encoders see cells.
    """
    side = 2 ** ROOT_LEVEL
    if len(grid) != side or any(len(row) != side for row in grid):
        raise ValueError("expected an 8x8 array")
    total = sum(map(sum, grid))
    messages = {}
    for r, row in enumerate(grid):
        for c, bit in enumerate(row):
            messages[0, r, c] = leaf_message(bit, total)
    for j in range(1, ROOT_LEVEL):
        for r in range(side >> j):
            for c in range(side >> j):
                children = tuple(messages[j - 1, 2 * r + dr, 2 * c + dc]
                                 for dr, dc in product(range(2), repeat=2))
                messages[j, r, c] = combine(j, total, children)
    return messages


def prefix_grid(total: int) -> tuple[tuple[int, ...], ...]:
    """A deterministic concrete grid of the given total, for bit accounting."""
    count_bounds(ROOT_LEVEL, total)
    return tuple(tuple(int(8 * r + c < total) for c in range(8)) for r in range(8))


def transition_cost(before, after) -> dict:
    """Compare actual messages; resize replaces and retires the whole message.

    For same-width messages only changed bit positions are written. Public T
    is not a tower message.
    """
    old, new = tower_messages(before), tower_messages(after)
    by_level = [{"level": j, "writes": 0, "retires": 0} for j in range(ROOT_LEVEL)]
    for key, previous in old.items():
        current = new[key]
        record = by_level[key[0]]
        if len(previous) != len(current):
            record["writes"] += len(current)
            record["retires"] += len(previous)
        else:
            record["writes"] += sum(a != b for a, b in zip(previous, current))
    return {
        "from_total": sum(map(sum, before)),
        "to_total": sum(map(sum, after)),
        "writes": sum(row["writes"] for row in by_level),
        "retires": sum(row["retires"] for row in by_level),
        "by_level": by_level,
    }


def run() -> dict:
    """Reproduce fixed pass lines without using them to construct messages."""
    result = {
        "setup": {
            "grid_side": 8, "root_level": ROOT_LEVEL,
            "majority": "strict; ties zero",
            "public_exact_total": True, "root_message_bits": 0,
            "configuration": "ordered child counts feasible given T; counted once per level",
            "transition": "row-major prefix of eight ones; flip the ninth cell",
            "transition_accounting": "resize retires old payload and writes new payload; same width writes changed bits only",
        },
        "required": {
            "local_configurations_checked": 115122,
            "incorrect_majorities": 0, "incorrect_counts": 0, "incorrect_widths": 0,
            "transition_writes": 53, "transition_retires": 16,
            "naive_full_count_bits": 132,
            "T_9_to_56_bits": [116], "T_3_to_8_bits": [80],
            "T_1_to_2_bits": [64], "T_0_and_64_bits": [0],
        },
        "pass_lines": {},
        "mismatches": [],
        "passed": False,
    }

    def check(key, actual, required):
        equal = actual == required
        result["pass_lines"][key] = equal
        if not equal:
            result["mismatches"].append({"metric": key, "actual": actual, "required": required})
        return equal

    result.update(local_configurations())
    for key, required in (("local_configurations_checked", 115122),
                          ("incorrect_majorities", 0), ("incorrect_counts", 0), ("incorrect_widths", 0)):
        check(key, result[key], required)
    if result["mismatches"]:
        return result

    result["transition"] = transition_cost(prefix_grid(8), prefix_grid(9))
    check("transition_writes", result["transition"]["writes"], 53)
    check("transition_retires", result["transition"]["retires"], 16)
    if result["mismatches"]:
        return result

    result["naive_full_count_bits"] = sum((CELLS // capacity(j)) * (2 * j + 1)
                                          for j in range(ROOT_LEVEL))
    check("naive_full_count_bits", result["naive_full_count_bits"], 132)
    if result["mismatches"]:
        return result

    # Do not reflect the low-end ranges around 32: ties vote zero,
    # so the upper tail is 57..62 at 80 bits and 63 at 64 bits.
    totals = {str(t): sum(map(len, tower_messages(prefix_grid(t)).values()))
              for t in range(CELLS + 1)}
    result["tower_message_totals"] = totals
    for key, ts, required in (
        ("T_9_to_56_bits", range(9, 57), 116),
        ("T_3_to_8_bits", range(3, 9), 80),
        ("T_1_to_2_bits", range(1, 3), 64),
        ("T_0_and_64_bits", (0, 64), 0),
    ):
        # Check every T in each range, not just its first member or mean.
        check(key, sorted({totals[str(t)] for t in ts}), [required])
        if result["mismatches"]:
            break
    result["passed"] = not result["mismatches"]
    return result
