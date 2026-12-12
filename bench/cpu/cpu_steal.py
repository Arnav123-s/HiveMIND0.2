"""CPU steal on the aggregate Linux /proc/stat line, in scheduler ticks."""
from pathlib import Path
import sys

LIMIT_PCT = 5


def snapshot(path=None):
    """Read user through steal. Guest and guest_nice are already in user/nice."""
    if path is None:
        if not sys.platform.startswith("linux"):
            return None
        path = "/proc/stat"
    try:
        with Path(path).open("rb") as stat:
            fields = stat.readline().split()
        if len(fields) < 9 or fields[0] != b"cpu":
            return None
        ticks = tuple(map(int, fields[1:9]))
        if min(ticks) < 0:
            return None
        return sum(ticks), ticks[-1]
    except (OSError, ValueError):
        return None


def elapsed(before, after=None):
    """Do not call unmeasurable, reset or sub-tick intervals quiet."""
    if after is None:
        after = snapshot()
    total = steal = pct = noisy = None
    if before is not None and after is not None:
        total, steal = after[0] - before[0], after[1] - before[1]
        if total > 0 and 0 <= steal <= total:
            pct = 100 * steal / total
            noisy = pct >= LIMIT_PCT
    return dict(total_ticks=total, steal_ticks=steal, steal_pct=pct, host_noisy=noisy)


def quiet(row):
    pct = row.get("steal_pct")
    return pct is not None and 0 <= pct < LIMIT_PCT and row.get("host_noisy") is False
