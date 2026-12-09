"""Independent checks for the exact rule + exceptions measurement."""

import itertools
import math
import unittest
from bisect import bisect_left
from random import Random

from training.fractal.round4_codec import (
    decode_addressed,
    decode_rule,
    decode_streamed,
    encode_addressed,
    encode_rule,
    encode_streamed,
    gamma_encode,
    reconstruct,
)
from training.fractal.round4_recursion import run as recursion_probe


def make_grid(rows, cols):
    return tuple(tuple(r ^ c for c in cols) for r in rows)


def flip_cells(grid, indices):
    size = len(grid)
    indices = set(indices)
    return tuple(tuple(value ^ int(i * size + j in indices)
                       for j, value in enumerate(row))
                 for i, row in enumerate(grid))


def entries_for(grid, indices):
    size = len(grid)
    return tuple((index, grid[index // size][index % size]) for index in sorted(indices))


def independent_stream_cost(indices):
    # Elias gamma for positive gaps has floor(log2(gap)) leading zeros,
    # floor(log2(gap)) + 1 binary digits, then the stored replacement bit.
    return sum(2 * math.floor(math.log2(b - a)) + 2
               for a, b in zip((-1, *indices), indices))


class TestRound4Codec(unittest.TestCase):
    def test_fixed_pass_line_lengths_and_rule_only_exactness(self):
        rng = Random(3192026)
        for size, rule_bits, address_bits in ((16, 32, 9), (32, 64, 11), (64, 128, 13)):
            with self.subTest(size=size):
                # The redundant gauge is not assumed zero on the input grid.
                rows = (1,) + tuple(rng.getrandbits(1) for _ in range(size - 1))
                cols = tuple(rng.getrandbits(1) for _ in range(size))
                grid = make_grid(rows, cols)
                rule = encode_rule(grid)
                self.assertEqual(len(rule), rule_bits)
                self.assertEqual(decode_rule(size, rule), grid)
                self.assertEqual(encode_rule(make_grid(tuple(r ^ 1 for r in rows),
                                                       tuple(c ^ 1 for c in cols))), rule)
                self.assertEqual(encode_addressed(size, ()), "")
                self.assertEqual(encode_streamed(size, ()), "")
                for mode in ("addressed", "streamed"):
                    self.assertEqual(reconstruct(size, rule, "", mode), grid)
                # Width must not shrink when an index or a value starts with zeros.
                payload = encode_addressed(size, ((0, 0), (size * size - 1, 1)))
                self.assertEqual(len(payload), 2 * address_bits)
                self.assertEqual(decode_addressed(size, payload), ((0, 0), (size * size - 1, 1)))

    def test_exhaustive_tiny_rule_and_exception_roundtrips(self):
        # All eight distinct parity 2x2 grids crossed with every exception mask.
        for r, c0, c1 in itertools.product((0, 1), repeat=3):
            base = make_grid((0, r), (c0, c1))
            rule = encode_rule(base)
            self.assertEqual(len(rule), 4)
            for mask in range(16):
                indices = [i for i in range(4) if mask & (1 << i)]
                target = flip_cells(base, indices)
                entries = entries_for(target, indices)
                addressed = encode_addressed(2, entries)
                streamed = encode_streamed(2, entries)
                self.assertEqual(len(addressed), 3 * len(indices))
                self.assertEqual(len(streamed), independent_stream_cost(indices))
                self.assertEqual(decode_addressed(2, addressed), entries)
                self.assertEqual(decode_streamed(2, streamed), entries)
                self.assertEqual(reconstruct(2, rule, addressed, "addressed"), target)
                self.assertEqual(reconstruct(2, rule, streamed, "streamed"), target)

    def test_gamma_golden_code_and_gaps_at_power_of_two_boundaries(self):
        entries = ((0, 1), (2, 0), (6, 1), (11, 0))
        # Gaps = 1,2,4,5 from the initial previous index of -1.
        expected = "11" "0100" "001001" "001010"
        self.assertEqual(encode_streamed(16, entries), expected)
        self.assertEqual(decode_streamed(16, expected), entries)
        for gap in (1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64,
                    65, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025, 4095, 4096):
            with self.subTest(gap=gap):
                entry = ((gap - 1, 0),)
                payload = encode_streamed(64, entry)
                self.assertEqual(len(payload), 2 * math.floor(math.log2(gap)) + 2)
                self.assertEqual(payload[:-1], "0" * (gap.bit_length() - 1) + bin(gap)[2:])
                self.assertEqual(decode_streamed(64, payload), entry)

    def test_stream_cost_monotonic_when_inserting_exception(self):
        # A nesting-based crossover search is only valid if adding one cell
        # never lowers the total bits. Exhaustively check all splits of a
        # gap up to 256 against the actual codec, not only the formula.
        for gap in range(2, 257):
            single = len(encode_streamed(16, ((gap - 1, 0),)))
            for split in range(1, gap):
                double = len(encode_streamed(16, ((split - 1, 0), (gap - 1, 1))))
                self.assertGreaterEqual(double, single, (gap, split))

    def test_randomized_requested_sizes_and_counts(self):
        rng = Random(17922026)
        for size in (16, 32, 64):
            n = size * size
            for k in (0, 1, 2, 4, 8, 16, 32, 64, 128):
                if k > n // 4:
                    continue
                with self.subTest(size=size, k=k):
                    rows = tuple(rng.getrandbits(1) for _ in range(size))
                    cols = tuple(rng.getrandbits(1) for _ in range(size))
                    base = make_grid(rows, cols)
                    indices = sorted(rng.sample(range(n), k))
                    target = flip_cells(base, indices)
                    entries = entries_for(target, indices)
                    rule = encode_rule(base)
                    self.assertEqual(len(rule), 2 * size)
                    addressed = encode_addressed(size, entries)
                    streamed = encode_streamed(size, entries)
                    self.assertEqual(len(addressed), k * (math.ceil(math.log2(n)) + 1))
                    self.assertEqual(len(streamed), independent_stream_cost(indices))
                    self.assertEqual(decode_addressed(size, addressed), entries)
                    self.assertEqual(decode_streamed(size, streamed), entries)
                    self.assertEqual(reconstruct(size, rule, addressed, "addressed"), target)
                    self.assertEqual(reconstruct(size, rule, streamed, "streamed"), target)

    def test_reconstruct_uses_replacement_value_not_an_unconditional_flip(self):
        # Exception records are cell index + replacement value, not a mask.
        grid = make_grid((0,) * 16, (0,) * 16)
        rule = encode_rule(grid)
        entries = ((0, 0), (1, 1), (255, 0))
        expected = flip_cells(grid, (1,))
        self.assertEqual(reconstruct(16, rule, encode_addressed(16, entries), "addressed"), expected)
        self.assertEqual(reconstruct(16, rule, encode_streamed(16, entries), "streamed"), expected)

    def test_canonical_order_and_single_cell(self):
        base = ((1, 0), (0, 1))
        # Tag 1, canonical row 1, then columns 1,0.
        self.assertEqual(encode_rule(base), "1110")
        self.assertEqual(encode_rule(((0,),)), "10")
        self.assertEqual(encode_rule(((1,),)), "11")
        self.assertEqual(encode_addressed(1, ((0, 1),)), "1")
        self.assertEqual(encode_streamed(1, ((0, 1),)), "11")
        self.assertEqual(reconstruct(1, "10", "1", "addressed"), ((1,),))
        self.assertEqual(reconstruct(1, "10", "11", "streamed"), ((1,),))
        entries = ((15, 1), (0, 0), (9, 1))
        for encode, decode in ((encode_addressed, decode_addressed),
                               (encode_streamed, decode_streamed)):
            self.assertEqual(encode(4, entries), encode(4, sorted(entries)))
            self.assertEqual(decode(4, encode(4, entries)), tuple(sorted(entries)))

    def test_malformed_records_rejected(self):
        with self.assertRaises(ValueError):
            encode_rule(((0, 0), (0, 1)))  # violates 2x2 parity
        with self.assertRaises(ValueError):
            decode_rule(16, "0" * 31)
        with self.assertRaises(ValueError):
            decode_rule(16, "0" * 32)  # wrong mode tag
        with self.assertRaises(ValueError):
            decode_rule(16, "1" + "0" * 30 + "x")
        with self.assertRaises(ValueError):
            reconstruct(16, "1" + "0" * 31, "", "unknown")
        with self.assertRaises(ValueError):
            gamma_encode(0)
        for encoder in (encode_addressed, encode_streamed):
            for entries in (((-1, 0),), ((256, 0),), ((0, 2),), ((0, 0), (0, 1))):
                with self.subTest(encoder=encoder.__name__, entries=entries), self.assertRaises(ValueError):
                    encoder(16, entries)
        for bits in ("0", "00x000000", "0" * 8, "0" * 18):
            with self.subTest(bits=bits), self.assertRaises(ValueError):
                decode_addressed(16, bits)
        for bits in ("0", "01", "010", "x", "000000001000000010"):
            # Unterminated prefix, truncated gamma, truncated value, nonbinary,
            # or (last case) gap 257 and value 0 -> cell 256 is out of bounds.
            with self.subTest(bits=bits), self.assertRaises(ValueError):
                decode_streamed(16, bits)


class TestRound4Recursion(unittest.TestCase):
    def test_structured_indicator_sieve_and_flat_costs(self):
        probe = recursion_probe()
        self.assertEqual(probe, recursion_probe())
        self.assertEqual((probe["L"], probe["N"], probe["block_size"]), (32, 1024, 16))
        # Regenerate the known independent block, drawing the same number of
        # canonical generator bits for the base first. Do not call the sieve
        # or implementation codec to determine the expected costs.
        rng = Random(probe["seed"])
        for _ in range(63):
            rng.getrandbits(1)
        rows = (0,) + tuple(rng.getrandbits(1) for _ in range(15))
        cols = tuple(rng.getrandbits(1) for _ in range(16))
        r0, c0 = probe["block_origin"]
        indices = [(r0 + i) * 32 + c0 + j for i, r in enumerate(rows)
                   for j, c in enumerate(cols) if r ^ c]
        self.assertEqual(probe["k"], len(indices))
        self.assertGreater(len(indices), 0)
        self.assertTrue(probe["sieve_certifies_structured_block"])
        self.assertEqual(len(probe["sieve_blocks"]), 4)
        for block in probe["sieve_blocks"]:
            expected_ones = len(indices) if block["origin"] == [r0, c0] else 0
            self.assertEqual(block["ones"], expected_ones)
            self.assertTrue(block["certified"])  # even empty blocks are parity
        self.assertEqual(probe["block_rule_bits"], 32)
        self.assertEqual(probe["flat_addressed_bits"], len(indices) * 11)
        self.assertEqual(probe["saving_bits"], len(indices) * 11 - 32)
        self.assertEqual(probe["flat_addressed_local_bits"], len(indices) * 9)
        self.assertEqual(probe["saving_local_bits"], len(indices) * 9 - 32)
        self.assertEqual(probe["flat_streamed_bits"], independent_stream_cost(indices))
        self.assertEqual(probe["saving_streamed_bits"], independent_stream_cost(indices) - 32)
        self.assertEqual(probe["base_rule_bits"], 64)
        self.assertEqual(probe["recursive_total_bits"], 96)
        self.assertEqual(probe["flat_addressed_total_bits"], 64 + len(indices) * 11)
        self.assertEqual(probe["flat_streamed_total_bits"], 64 + independent_stream_cost(indices))
        self.assertEqual(probe["block_location_bits"], 0)
        self.assertEqual(probe["location_bits_if_unknown"], 2)
        for name in ("reconstruction_exact", "addressed_reconstruction_exact",
                     "streamed_reconstruction_exact", "indicator_reconstruction_exact",
                     "local_addressed_entries_exact"):
            self.assertTrue(probe[name], name)


class TestRound4Measurement(unittest.TestCase):
    def test_smaller_measurement_and_crossover_against_full_integer_scan(self):
        from training.fractal.round4 import K_VALUES, TRIALS, measure_size

        measured = measure_size(16)
        self.assertEqual((measured["L"], measured["N"], measured["rule_bits"],
                          measured["raw_bits"]), (16, 256, 32, 257))
        self.assertGreaterEqual(TRIALS, 20)
        self.assertEqual(measured["trial_count_per_point"], TRIALS)
        self.assertEqual([row["k"] for row in measured["curve"]],
                         [k for k in K_VALUES if k <= 64])
        self.assertEqual(len(set(measured["seeds"])), TRIALS)

        # Independently recreate the uniformly shuffled nested sets from the
        # recorded per-trial seeds. The first 31 RNG draws are generator bits.
        orders = {}
        for seed in measured["seeds"]:
            rng = Random(seed)
            for _ in range(31):
                rng.getrandbits(1)
            order = list(range(256))
            rng.shuffle(order)
            orders[seed] = order
        totals_by_k = {}
        for k in range(65):
            totals_by_k[k] = [32 + independent_stream_cost(sorted(order[:k]))
                              for order in orders.values()]
        rows = measured["curve"] + measured["crossover_probes"]
        self.assertEqual(len({row["k"] for row in rows}), len(rows))
        self.assertTrue(measured["crossover_probes"])
        for row in rows:
            k = row["k"]
            self.assertEqual(row["trial_count"], TRIALS)
            self.assertEqual(row["exact_trials"], TRIALS)
            self.assertEqual(row["exact_reconstructions"], 2 * TRIALS)
            self.assertEqual([trial["seed"] for trial in row["trials"]], measured["seeds"])
            for trial, expected in zip(row["trials"], totals_by_k[k]):
                self.assertEqual(trial["distinct_flips"], k)
                self.assertEqual(trial["rule_bits"], 32)
                self.assertEqual(trial["addressed_exception_bits"], k * 9)
                self.assertEqual(trial["addressed_total_bits"], 32 + k * 9)
                self.assertEqual(trial["streamed_exception_bits"], expected - 32)
                self.assertEqual(trial["streamed_total_bits"], expected)
                for check in ("rule_only_line_met", "addressed_line_met",
                              "addressed_exact", "streamed_exact"):
                    self.assertTrue(trial[check], check)
            expected_stream_total = sum(totals_by_k[k])
            self.assertEqual(row["mean_addressed_total_bits"], 32 + k * 9)
            self.assertEqual(row["mean_streamed_total_bits"], expected_stream_total / TRIALS)
            self.assertEqual(row["min_streamed_total_bits"], min(totals_by_k[k]))
            self.assertEqual(row["max_streamed_total_bits"], max(totals_by_k[k]))
            self.assertEqual(row["addressed_bits_per_exception"], 9 if k else None)
            expected_payload_bits = expected_stream_total - 32 * TRIALS
            self.assertEqual(row["streamed_bits_per_exception"],
                             expected_payload_bits / (TRIALS * k) if k else None)
        addressed = measured["crossovers"]["addressed"]
        self.assertEqual(addressed["k_star"], 25)
        self.assertEqual(addressed["predicted_k_star"], 25)
        self.assertEqual(addressed["preceding_total_bits"], 248)
        self.assertEqual(addressed["at_total_bits"], 257)
        streamed = measured["crossovers"]["streamed"]
        for crossing, statistic in ((streamed, lambda values: sum(values) / len(values)),
                                    (streamed["earliest_trial_crossing"], max),
                                    (streamed["latest_trial_crossing"], min)):
            expected_star = next((k for k in range(65)
                                  if statistic(totals_by_k[k]) >= 257), None)
            self.assertEqual(crossing["k_star"], expected_star)
            if expected_star is not None:
                self.assertEqual(crossing["preceding_total_bits"],
                                 statistic(totals_by_k[expected_star - 1]))
                self.assertEqual(crossing["at_total_bits"], statistic(totals_by_k[expected_star]))

    def test_larger_crossovers_against_incremental_integer_scan(self):
        from training.fractal.round4 import K_VALUES, TRIALS, measure_size

        for size, addressed_star in ((32, 88), (64, 306)):
            with self.subTest(size=size):
                measured = measure_size(size)
                n = size * size
                cap, raw, rule = n // 4, n + 1, 2 * size
                self.assertEqual([r["k"] for r in measured["curve"]], list(K_VALUES))
                totals = []
                for seed in measured["seeds"]:
                    rng = Random(seed)
                    for _ in range(2 * size - 1):
                        rng.getrandbits(1)
                    order = list(range(n))
                    rng.shuffle(order)
                    # Compute every integer k by updating the old gap cost
                    # with the two newly split gaps (or appending one gap).
                    # This does not call the codec or binary-search routine.
                    positions = [-1]
                    trajectory = [rule]
                    gap_cost = lambda d: 2 * d.bit_length()
                    for index in order[:cap]:
                        at = bisect_left(positions, index)
                        delta = gap_cost(index - positions[at - 1])
                        if at < len(positions):
                            delta += (gap_cost(positions[at] - index)
                                      - gap_cost(positions[at] - positions[at - 1]))
                        positions.insert(at, index)
                        trajectory.append(trajectory[-1] + delta)
                    totals.append(trajectory)
                totals_by_k = list(zip(*totals))
                for row in measured["curve"] + measured["crossover_probes"]:
                    k = row["k"]
                    self.assertEqual(row["trial_count"], TRIALS)
                    self.assertEqual(row["exact_reconstructions"], 2 * TRIALS)
                    self.assertEqual([t["streamed_total_bits"] for t in row["trials"]],
                                     list(totals_by_k[k]))
                    self.assertTrue(all(t["addressed_total_bits"] == rule + k * (n.bit_length())
                                        for t in row["trials"]))
                addressed = measured["crossovers"]["addressed"]
                self.assertEqual(addressed["k_star"], addressed_star)
                self.assertEqual(addressed["predicted_k_star"], addressed_star)
                streamed = measured["crossovers"]["streamed"]
                for crossing, statistic in ((streamed, lambda v: sum(v) / len(v)),
                                            (streamed["earliest_trial_crossing"], max),
                                            (streamed["latest_trial_crossing"], min)):
                    expected_star = next(k for k, v in enumerate(totals_by_k)
                                         if statistic(v) >= raw)
                    self.assertEqual(crossing["k_star"], expected_star)
                    self.assertEqual(crossing["preceding_total_bits"],
                                     statistic(totals_by_k[expected_star - 1]))
                    self.assertEqual(crossing["at_total_bits"], statistic(totals_by_k[expected_star]))

    def test_trial_generation_and_independent_trial_seed_uniqueness(self):
        from training.fractal.round4 import make_trials

        all_seeds = []
        for size in (16, 32, 64):
            trials = make_trials(size, 3)
            self.assertEqual(trials, make_trials(size, 3))
            all_seeds.extend(t.seed for t in trials)
            for trial in trials:
                self.assertEqual(sorted(trial.order), list(range(size ** 2)))
                self.assertEqual(decode_rule(size, trial.rule), trial.base)
                self.assertEqual(len(trial.rule), size * 2)
        self.assertEqual(len(set(all_seeds)), len(all_seeds))


if __name__ == "__main__":
    unittest.main()
