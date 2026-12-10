"""Re-read the committed measured streams without encoder/allocator state."""
import hashlib
import json
from pathlib import Path

from training.fractal import round9, round10, round11, round11_stream


def test_round11_pinned_measurement_decodes_and_reconciles():
    path = Path(__file__).resolve().parents[1] / "training/reports/fractal_round11.json"
    measured = json.loads(path.read_text())
    fixture = round9.streams()["S1"]
    assert round10.digest(fixture) == measured["fixture_sha256"] == round11.FIXTURE_SHA256
    for arm in measured["results"].values():
        for result in arm.values():
            acc = result["accounting"]
            data = bytes.fromhex(acc["hex"])
            assert hashlib.sha256(data).hexdigest() == acc["sha256"]
            decoded = round11_stream.decode_stream(data)
            assert decoded.accounting == acc
            actual = round11_stream.evaluate(decoded, fixture)
            assert actual["exact_pattern_scales"] == result["exact_pattern_scales"]
            assert sum(r.grid is not None for r in decoded.records) == result["exact_grids"]
            assert sum(sum(row["fields"].values()) for row in result["record_fields"]) == acc["record_bits"]
    full = measured["results"]["combined"]["full"]
    budget = measured["results"]["combined"]["budget"]
    assert full["exact_grids"] == 32
    assert full["accounting"] == budget["accounting"]
    assert full["accounting"]["indexed_bits"] == 2528
    assert full["accounting"]["table_bits"] == 0
    assert full["accounting"]["counting"]["total_visits"] == 3600
    assert full["accounting"]["counting"]["visited_contexts"] == 24
    assert measured["score_at_budget"] == 160
    assert sum(measured["saving_split"]["saving"].values()) == 170
    assert measured["bits_above_2450"] == 78
    assert measured["verdict"] == "pass"
