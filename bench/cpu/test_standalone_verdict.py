"""Exercise the release decision at both timing boundaries."""
import pytest

from cpu_steal import elapsed
from standalone_verdict import cycle_result


def trial(session, wall, ticks):
    return dict(session=session, wall_s=wall, **elapsed((0, 0), (1000, ticks)))


def test_worst_quiet_cycle_is_inclusive():
    rows = [trial(1, 1.5, 49), trial(2, 7.5, 50), trial(3, 1.1, 0)]
    result = cycle_result(rows)
    assert result["passed"] and result["slowest_quiet_session"] == 1
    assert result["noisy_sessions"] == 1 and result["quiet_sessions"] == 2
    assert not cycle_result(rows + [trial(4, 1.50001, 3)])["passed"]


def test_no_quiet_cycle_is_inconclusive():
    unknown = dict(session=1, wall_s=.1, **elapsed((0, 0), (0, 0)))
    assert cycle_result([unknown, trial(2, 2, 51)])["passed"] is None


def test_misclassified_cycle_is_rejected():
    row = trial(1, 1.8, 0)
    row["host_noisy"] = True
    with pytest.raises(ValueError, match="inconsistent"):
        cycle_result([row])


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 0, -1])
def test_invalid_duration_even_during_noisy_sample(value):
    with pytest.raises(ValueError, match="cycle"):
        cycle_result([trial(1, 1.20, 0), trial(2, value, 60)])
