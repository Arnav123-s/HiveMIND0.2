"""Data-only and synthetic gate checks. No worker, learner or record run."""
import sys

import numpy as np

from . import protocol as p
from .decision import choose_grid, decide, learning_gate
from .fixture import generate, rule_layout, split_hashes


def check_fixture():
    # Unregistered seeds only. Decode the raw bits independently of kind/y.
    for seed in (5001, 5002, 5003):
        assert seed not in (p.PILOT_SEED, *p.SEEDS_8)
        data = generate(seed)
        assert split_hashes(data) == split_hashes(generate(seed))
        _, motifs, patterns = rule_layout(seed)
        for name, count in (("train", 160), ("guard", 30), ("test", 60)):
            b = data["B"][name]
            bits = (b.x[:, None, None] >> motifs) & 1
            hits = (bits == patterns).all(axis=2)
            base = hits[:, :4].argmax(axis=1)
            assert (hits[:, :4].sum(axis=1) == 1).all() and not hits[:, 8:].any()
            assert np.array_equal(hits[:, 4:8], hits[:, :4] & (b.kind[:, None] == 1))
            assert np.array_equal(b.y, (base + b.kind) % 4)
            assert b.kind.sum() == count
            if name == "train":
                assert np.array_equal(np.bincount(base[b.kind == 1]), [40] * 4)
                assert np.array_equal(np.bincount(base[b.kind == 0]), [210] * 4)
    print("PASS deterministic data, B motifs and labels, 160/30/60 exceptions, balanced training")


def synthetic_record(seed, wall=100):
    """Fabricated counts for exact boundary and decision tests only."""
    provenance = {"seed": seed, "data_sha256": "a" * 64, "a_state_sha256": "b" * 64,
                  "split_sha256": {f"{phase}/{s}": "c" * 64 for phase in p.PHASES
                                   for s in ("train", "guard", "test")}}

    def score(correct, total=200):
        return {"correct": correct, "total": total}

    def entry(arm):
        gain = 1 if arm == "P" else 0
        phases = {}
        for phase, target, total in (("B", "B-exception", 60), ("C", "C", 200)):
            end = (60 + 5 * gain) * total // 100
            checks = {str(i): {target: score(end if i else total // 4, total)}
                      for i in (0, *p.CHECKPOINTS)}
            phases[phase] = {"complete": True, "rows_processed": 1000, "checkpoints": checks}
        ready = {"seed": seed, "arm": arm, "provenance": provenance}
        result = {**ready, "complete": True, "A_end": score(120), "phases": phases,
                  "retention": {k: score(150 - 4 * gain) for k in p.RETENTION_ENDPOINTS},
                  "switches": [], "votes_total": 0}
        return {"ready": ready, "result": result, "status": "complete", "peak_rss_bytes": 1000,
                "charged_wall_seconds": wall, "charged_training_seconds": 10}

    return {"seed": seed, "A": entry("A"), "arms": {arm: entry(arm) for arm in p.ARMS}}


def check_decisions():
    pilot = synthetic_record(p.PILOT_SEED, 120)
    assert choose_grid(pilot, 288)["selected_seeds"] == list(p.SEEDS_8)
    assert not choose_grid(pilot, 289)["selected_seeds"]
    assert choose_grid(synthetic_record(p.PILOT_SEED, 121), 288)["selected_seeds"] == list(p.SEEDS_6)
    assert not choose_grid(synthetic_record(p.PILOT_SEED, 170), 288)["selected_seeds"]
    r = pilot["arms"]["R"]["result"]
    b = r["phases"]["B"]["checkpoints"]
    for start, end, expected in ((21, 24, True), (22, 24, False), (10, 23, False),
                                 (15, 54, True), (15, 55, False)):
        b["0"]["B-exception"]["correct"] = start
        b["1000"]["B-exception"]["correct"] = end
        assert learning_gate(r)["pass"] is expected
    assert not choose_grid(pilot, 288)["selected_seeds"]
    print("PASS synthetic pilot, projection, fallback, stop and exact B validity boundaries")

    for seeds in (p.SEEDS_6, p.SEEDS_8):
        records = [synthetic_record(s) for s in seeds]
        # +5 pp on both phases and -2 pp retention against both controls.
        assert decide(seeds, records)["verdict"] == "PASS"
        for record in records:
            record["arms"]["P"]["charged_training_seconds"] = 12
        assert decide(seeds, records)["verdict"] == "KILL"
        for i in range(2):
            r = records[i]["arms"]["R"]["result"]
            r["phases"]["B"]["checkpoints"]["1000"]["B-exception"]["correct"] = 55
            verdict = decide(seeds, records)
            if i == 0:
                assert verdict["comparisons"]["P-R"]["intervals"]["primary"]["n"] == len(seeds)
            else:
                assert verdict["verdict"] == "UNRESOLVED" and not verdict["comparisons"]
    print("PASS synthetic decisions, both grid sizes, full intervals or validity stop")


if __name__ == "__main__":
    p.assert_frozen()
    check_fixture()
    check_decisions()
    assert "torch" not in sys.modules and f"{__package__}.worker" not in sys.modules
