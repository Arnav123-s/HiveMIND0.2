"""Tests for A2, including every frozen numerical pass line."""

import random

from training.fractal import round5_tower as tower


def test_frozen_local_and_message_cost_lines():
    result = tower.run()
    assert result["mismatches"] == []
    assert result["passed"]
    assert all(result["pass_lines"].values())
    assert result["local_configurations_checked"] == 115_122
    assert result["local_configurations_by_level"] == {"1": 976, "2": 30_625, "3": 83_521}
    assert result["incorrect_majorities"] == result["incorrect_counts"] == result["incorrect_widths"] == 0
    assert result["naive_full_count_bits"] == 132
    assert result["transition"]["writes"] == 53
    assert result["transition"]["retires"] == 16
    totals = result["tower_message_totals"]
    expected = [
        0, 64, 64, *([80] * 6), *([116] * 48), *([80] * 6), 64, 0
    ]
    assert len(expected) == 65
    assert [totals[str(t)] for t in range(65)] == expected


def test_strict_majority_and_full_count_precedence():
    assert tower.majority(0, 0) == 0
    assert tower.majority(0, 1) == 1
    assert tower.majority(1, 2) == 0
    assert tower.majority(2, 8) == 0
    assert tower.majority(3, 32) == 0
    assert tower.majority(1, 3) == 1
    assert tower.message_width(1, 8) == 1
    assert tower.message_width(1, 9) == 3
    assert tower.message_width(2, 8) == 0
    assert tower.message_width(2, 9) == 1
    assert tower.message_width(2, 56) == 1
    assert tower.message_width(2, 57) == 0
    assert tower.message_width(1, 62) == 1
    assert tower.message_width(1, 63) == 0
    assert tower.decode_majority(2, 57, "") == 1
    assert tower.decode_majority(3, 32, "") == 0
    assert tower.decode_count(3, 32, "") == 32


def test_concrete_grids_match_direct_majority_and_counts():
    # Exercise the actual bottom-up encoder end to end. Random placements
    # (fixed seed) differ from the prefix-grid transition fixture.
    rng = random.Random(709)
    for total in range(65):
        ones = set(rng.sample(range(64), total))
        grid = tuple(tuple(int(8 * r + c in ones) for c in range(8)) for r in range(8))
        messages = tower.tower_messages(grid)
        assert len(messages) == 84  # excludes public-total root
        for (level, br, bc), message in messages.items():
            side = 2 ** level
            count = sum(grid[r][c] for r in range(br * side, (br + 1) * side)
                        for c in range(bc * side, (bc + 1) * side))
            assert len(message) == tower.message_width(level, total)
            assert tower.decode_majority(level, total, message) == int(count > side * side // 2)
            decoded = tower.decode_count(level, total, message)
            if decoded is not None:
                assert decoded == count


def test_transition_accounting_does_not_depend_on_flip_placement():
    before = tower.prefix_grid(8)
    for r in range(1, 8):
        for c in range(8):
            after = tuple(tuple(1 if (rr, cc) == (r, c) else bit
                                for cc, bit in enumerate(row))
                          for rr, row in enumerate(before))
            transition = tower.transition_cost(before, after)
            assert transition["writes"] == 53
            assert transition["retires"] == 16
            assert transition["by_level"] == [
                {"level": 0, "writes": 1, "retires": 0},
                {"level": 1, "writes": 48, "retires": 16},
                {"level": 2, "writes": 4, "retires": 0},
            ]


def test_mismatch_stops_subpart(monkeypatch):
    monkeypatch.setattr(tower, "local_configurations", lambda: {
        "local_configurations_checked": 1,
        "incorrect_majorities": 0, "incorrect_counts": 0, "incorrect_widths": 0,
    })
    result = tower.run()
    assert not result["passed"]
    assert result["mismatches"] == [
        {"metric": "local_configurations_checked", "actual": 1, "required": 115_122},
    ]
    assert "transition" not in result
    assert "tower_message_totals" not in result
