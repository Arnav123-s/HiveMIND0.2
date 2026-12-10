"""Round-9 composed record menu, two independent allocators and reproducibility."""
from itertools import product
from random import Random

import pytest

from training.fractal import round2_sieve as repo
from training.fractal import round8
from training.fractal import round9
from training.fractal import round9_codec as codec


def test_whole_budget_dp_against_exhaustive_real_records():
    rng = Random(91)
    stream = (("noisy_parity", repo.parity_grid(rng)),
              ("dense", repo.random_grid(rng)),
              ("noisy_parity", repo.random_grid(rng)))
    labels = [label for label, _ in stream]
    rows = [round9.candidate_options(grid) for _, grid in stream]
    for budget in (30, 70, 110, 165, 255, 400, 540, 800):
        valid = []
        for ids in product(range(len(round9.MODES)), repeat=len(rows)):
            selected = [row[i] for row, i in zip(rows, ids)]
            bits = sum(o.bits for o in selected)
            score = sum(o.score for o in selected)
            noisy_full = sum(label == "noisy_parity" and o.score == 5
                             for label, o in zip(labels, selected))
            if bits <= budget:
                valid.append((-score, -noisy_full, bits, ids))
        _, _, _, expected = min(valid)
        assert round9.allocate(rows, labels, budget) == tuple(row[i] for row, i in zip(rows, expected))
        m = round9.measure_stream(stream, budget=budget)
        assert tuple(row["option"] for row in m["allocation"]) == tuple(round9.MODES[i] for i in expected)
    with pytest.raises(ValueError):
        round9.allocate(rows, labels, 29)


@pytest.fixture(scope="module")
def measured():
    return round9.measure()


def test_every_fixture_candidate_exact_charge_and_decoder(measured):
    assert round9.streams() == round8.streams()
    for name, stream in round9.streams().items():
        result = measured["streams"][name]
        rows = result["allocation"]
        assert len(rows) == len(stream) == 32
        score = bits = noisy_full = full_bits = 0
        for (label, grid), row in zip(stream, rows):
            assert row["family"] == label
            candidates = row["candidates"]
            assert tuple(candidates) == round9.MODES
            for mode, cand in candidates.items():
                record = cand["record"]
                assert len(record) == cand["bits"]
                assert codec.mode(record, 16) == mode
                if mode in round9.LOSSLESS:
                    assert cand["score"] == 5
                    assert codec.decode_lossless(record, 16) == grid
                    assert round8._counts(codec.decode_lossless(record, 16)) == round8._counts(grid)
                else:
                    scale = int(mode[-1])
                    assert len(record) == (10, 29, 81, 151)[scale]
                    assert cand["score"] == scale + 1
                    nominal, extra = codec.verify_fallback(grid, record)
                    assert tuple(cand["exact_scales"]) == nominal
                    assert tuple(cand["fallback_extra_complete_scales"]) == extra
            full_bits += min(candidates[m]["bits"] for m in round9.LOSSLESS)
            chosen = candidates[row["option"]]
            assert row["bits"] == chosen["bits"]
            assert row["score"] == chosen["score"]
            score += chosen["score"]
            bits += chosen["bits"]
            noisy_full += label == "noisy_parity" and chosen["score"] == 5
        cert = result["certificate"]
        assert full_bits == result["all_exact_min_candidate_bits"] == cert["minimum_full_bits"]
        assert bits == result["total_bits"] <= 2560
        assert score == result["exact_pattern_scales"] == cert["optimum_score"]
        assert noisy_full == result["noisy_full"] == cert["max_noisy_full_at_optimum"]
        assert bits == cert["minimum_bits_at_score_and_noisy_optimum"]
        assert cert["minimum_next_score_bits"] is None or cert["minimum_next_score_bits"] > 2560
        assert sum(result["choices_by_type"].values()) == 32
        assert sum(r["bits"] for r in result["totals_by_type"].values()) == bits
        assert sum(r["score"] for r in result["totals_by_type"].values()) == score
        if name == "S1":
            assert result["verdict"] == ("PASS" if score >= 150 else "FORMAT-BOUND")
            assert cert["pass_line_feasible"] == (score >= 150)
        elif name == "S2":
            assert result["verdict"] == ("PASS" if noisy_full >= 12 else "FORMAT-BOUND")
            assert cert["pass_line_feasible"] == (noisy_full >= 12)
        else:
            assert score == 160 and result["verdict"] == "PASS"


def test_round9_fixed_fixture_numbers_and_format_bound_certificate(measured):
    results = measured["streams"]
    assert [(results[name]["all_exact_min_candidate_bits"], results[name]["exact_pattern_scales"],
             results[name]["total_bits"]) for name in ("S1", "S2", "S3")] == [
                 (3340, 147, 2555), (2740, 153, 2551), (1480, 160, 1480)]
    assert results["S1"]["certificate"]["minimum_pass_bits"] == 2715
    assert results["S1"]["verdict"] == "FORMAT-BOUND"
    assert results["S1"]["format_bound_scope"] == "all_flip_sets"
    assert results["S1"]["format_bound_certificate_bits"] > 2560
    all_f = measured["all_flip_set_cost_certificates"]["S1"]
    assert all_f["pass_line_impossible_under_format"]
    assert 147 <= all_f["maximum_score_upper_bound"] < 150
    assert results["S2"]["noisy_full"] == 14


def test_crossover_includes_every_pair_and_unfiltered_observation(measured):
    cross = measured["crossover"]
    assert cross["B1_count"] == cross["B2_count"] == 96
    assert cross["observation_count"] == len(cross["observations"]) == 192
    assert cross["lossless_candidate_records_verified"] == 3 * 192
    assert cross["fallback_candidate_records_verified"] == 4 * 192
    from itertools import combinations
    rows = cross["observations"]
    for left, right in combinations(round9.MODES, 2):
        pair = cross["pairwise_crossovers"][f"{left}_vs_{right}"]
        costs = [(row[f"{left}_bits"], row[f"{right}_bits"]) for row in rows]
        assert pair["left_cheaper"] == sum(a < b for a, b in costs)
        assert pair["tie"] == sum(a == b for a, b in costs)
        assert pair["right_cheaper"] == sum(a > b for a, b in costs)
    for group in cross["observations_by_D"]:
        matching = [r for r in rows if r["D_ones"] == group["D_ones"]]
        for mode in round9.MODES:
            costs = [r[f"{mode}_bits"] for r in matching]
            assert group[mode]["min"] == min(costs)
            assert group[mode]["max"] == max(costs)


def test_reproducibility_mismatch_refuses_report(monkeypatch, tmp_path):
    runs = iter([({"different": 1}, 0.1), ({"different": 2}, 0.2)])
    monkeypatch.setattr(round9, "fresh_measurement", lambda: next(runs))
    with pytest.raises(RuntimeError, match="Non-runtime results differ"):
        round9.main(["--output-dir", str(tmp_path)])
    assert not list(tmp_path.iterdir())


def test_negative_decode_even_losing_candidate(monkeypatch):
    grid = repo.random_grid(Random(553))
    round9._candidate_data.cache_clear()
    original = codec.decode_lossless

    def wrong(record, side):
        decoded = original(record, side)
        if codec.mode(record, side) == "hybrid":
            return ((decoded[0][0] ^ 1,) + decoded[0][1:],) + decoded[1:]
        return decoded

    with monkeypatch.context() as mp:
        mp.setattr(codec, "decode_lossless", wrong)
        with pytest.raises(AssertionError, match="failed exact reconstruction"):
            round9.measure_stream([("dense", grid)], budget=10)
    round9._candidate_data.cache_clear()
