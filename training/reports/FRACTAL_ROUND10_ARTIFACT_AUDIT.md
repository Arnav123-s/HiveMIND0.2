# Round 10 — pinned S1 artifact audit

**Scope.** Read-only measurement of `codex/fractal-round10` (`a1df97f185f1f2aed3acd49356c2654d47f0d082`) and `codex/fractal-round10-context-attribution` (`bf21dc9565f2b7f59c7178a821cff3ea8a7c6c36`), the latter directly descended from the former. Their changes are only `docs/AGENTS.md` and the context-attribution Markdown; code and JSON are identical. All paths below are repository-relative (abbreviate `training/fractal/` as **F/** and `training/reports/fractal_round10.json` as **J**). Regenerated `round9.streams()["S1"]`: 32 × 16×16 grids, 16 parity and 16 jagged, with 7,200 interior sites and 626 defect ones. Its `round10.digest` equals J:`measurement.fixture_sha256.S1`, `b3723d759bb05a7ea85da38bb2705b2dd3a0f096a2e0b3a92441ae6e8f340b93`.

## 1. What the reported gain actually prices

At interior cell (i,j), take incoming edge bits `h = north XOR northwest`, `v = west XOR northwest`, and defect `D = current XOR north XOR west XOR northwest`. The reported G is **per-pattern KT1 minus per-pattern KT3 ideal defect likelihood**, not Frozen24 and not a difference of serialized record lengths. KT1 uses one Bernoulli predictor, KT3 uses three (`h+v` = 0,1,2; states 01 and 10 share one). Both reset for each pattern. For counts `(n0,n1)`, each occupied predictor costs `-log2[B(n0+1/2,n1+1/2)/B(1/2,1/2)]`; empty predictors cost zero. This is equivalent to sequential half-count prediction, implicitly integrating a separate probability for each predictor rather than sending fitted parameters.

Exact source, F/`round10_stats.py:92–96`:

```python
def kt_ideal_bits(counts):
    """Exact KT negative log2 marginal likelihood (evaluated in double precision)."""
    return sum((lgamma(n0 + n1 + 1) - lgamma(n0 + 0.5) - lgamma(n1 + 0.5)
                + log(pi)) / log(2)
               for n0, n1 in counts if n0 + n1)
```

The arms and subtraction are computed at `:179–182,193` (intervening frozen-table calculations omitted):

```python
    k1 = sum(kt_ideal_bits(c["KT1"]) for c in counts_by_pattern)
    k3 = sum(kt_ideal_bits(c["KT3"]) for c in counts_by_pattern)
```

The first returned entry is exactly `return {"KT1_minus_KT3": k1 - k3,` (additional entries follow). J:`measurement.stage1_diagnostic.pooled.sum_pattern_ideal_kt_bits`: KT1 = 2,495.9610744728443; KT3 = 1,856.948206934471; difference = **639.0128675383733 bits**.

| Charged field | KT1 arm | KT3 arm |
|---|---|---|
| All 225 D symbols per pattern (including zeros) | Ideal KT marginal | Ideal KT marginal over 3 causal contexts |
| Explicit per-pattern defect-count field | None | None |
| Shared/explicit probability table | 0 bits | 0 bits |
| Boundary, record tags/selectors/flags, dyadic-cell termination, framing/padding | Excluded | Excluded |

Count information is **implicit** in the unconditional likelihood on each side, not a separately billed count. E.g., KT1's price includes `log2(binomial(225,k))` plus the negative log of its beta-binomial count probability (summed over patterns, 2,291.642676 positional + 204.318398 implicit count bits, invariant in the null). KT3 integrates its three conditional predictors. Neither is explicitly normalized conditional on *known* k. Conditioning the **shuffle design** on k does not make it free decoder side information or a count-conditioned coding law.

The same accounting is used for each null stream. Source F/`round10_stats.py:202–214`:

```python
def _shuffle_null(grids, real, seed, trials):
    rng = Random(seed)
    transforms = [(*_boundary_and_defects(grid), len(grid)) for grid in grids]
    gains = _gains(real)
    null = {key: [] for key in gains}
    for _ in range(trials):
        shuffled_count_rows = []
        for boundary, defects, n in transforms:
            new_defects = rng.sample(range((n - 1) ** 2), len(defects))
            shuffled = _reconstruct(boundary, new_defects, n)
            shuffled_count_rows.append(context_counts(shuffled))
        for key, g in _gains(shuffled_count_rows).items():
            null[key].append(g)
```

Seed 10,147,160 and trials 999 (`:21–22`). Keep each pattern's boundary and D cardinality, sample a uniform k-subset without replacement, reconstruct the grid and recompute causal contexts (`:25–89`). KT1 is consequently invariant; KT3 is recomputed. Parity (k=0) stays fixed. J:`measurement.stage1_diagnostic.shuffle.tests.KT1_minus_KT3` stores all 999 `null_gains_bits`, mean **−178.55453873955855**, max **−151.43738561281089**, min −192.63480252850695, 0 shuffles ≥ real, `p_value=0.001` (`(1+exceed)/(999+1)`, `:218–226`). No table or record flags are added on real or on null.

The separate frozen statistics in `_gains` are not G: `_frozen_price` at `:174–176` adds 5 bits to each quantized context's fitted negative log-likelihood, so Frozen1/3/24 charge 5/15/120 bits on their respective arms, on **every** draw. See J:`…shuffle.tests.{pooled,nonzero_D}_Frozen1_minus_Frozen24` and other frozen tests. These still omit count fields, tags, boundaries and termination.

## 2. Nested, symmetric replay and position effect

The original Bernoulli families are already nested (tie the three probabilities to get one), with identical per-pattern KT priors/accounting on real and shuffled data. KT *marginals* integrate over different numbers of parameters and can favor the simpler arm. No additional metadata correction is called for. Replayed all 999 draws in the source order using `Random(10147160)`, verified the D count of each shuffled grid, and reproduced the stored KT null vector within 4.55e−13 bits (floating summation order).

For an explicitly fitted nested likelihood sensitivity check, independently fit each pattern's KT1-like MLE `p=k/225` and each of its three KT3-like MLEs `p_c=k_c/n_c` on the real stream **and again on every shuffle**. For each occupied predictor use `L(n0,n1) = -sum(n_d * log2(n_d/(n0+n1)) for n_d > 0)`. Empty/constant predictors cost zero. No parameter/count fields or record metadata on **either** arm (adding identical count charges to the arms cancels). In-sample MLE is descriptive, not a decodable code. Refit against the same reconstructed count rows, not the original context labels. Real MLE arm prices are 2,352.4629124367984 and 1,523.3285207686333 bits.

| Nested statistic | Real gain | Null mean | Null max | Real − mean (position effect) | Real − max |
|---|---:|---:|---:|---:|---:|
| Per-pattern KT1 vs KT3 (original symmetric code-length diagnostic) | 639.012868 | −178.554539 | −151.437386 | **817.567406** | 790.450253 |
| Per-pattern MLE1 vs MLE3 (both refit, no charges) | 829.134392 | 23.753068 | 50.516790 | **805.381324** | 778.617602 |
| Pooled Frozen1 vs Frozen24, all 32 (5 vs 120 bits) | 582.638032 | −38.324919 | 10.343571 | 620.962951 | 572.294461 |
| Pooled Frozen1 vs Frozen24, nonzero-D 16 (5 vs 120 bits) | 845.429682 | −98.466652 | −77.481622 | 943.896335 | 922.911304 |

All four tests: 999 shuffles, 0 ≥ real, Monte Carlo p=0.001. Position effect here is observed gain **minus null mean**, not physical saving: KT 0.113551 and MLE 0.111859 bit per interior visit (7,200). KT null SD 6.124155; MLE null SD 6.060647 (sample SD). Frozen comparisons also replay exactly: both quantized tables refit via F/`round10_stats.py:145–199` each draw, charged 5 and 120 respectively; nonzero-D membership is invariant under the null. Real charged arm costs all-pattern 3,078.977606 → 2,496.339574; nonzero-D 2,404.560375 → 1,559.130692 (contextual likelihood 1,439.130692 + 120). Never subtract the wire 120 from the KT G. A negative null for KT is expected from parameter integration; MLE's positive null shows the small fitting benefit even on shuffled data. Neither effect is a null test of the outer allocator or its selected wire savings.

Reproduction of MLE row: for each `rows` from the exact loop in §1 (including real), calculate `sum(L(*c['KT1'][0]) - sum(L(*pair) for pair in c['KT3']) for c in rows)` with `L` defined above; `_gains(rows)` reproduces the original KT/frozen rows. No source edits.

## 3. Gain by incoming state

To attribute **the 639-bit G** rather than actual Frozen24 wire costs, replay F/`round10_codec.py:29–57,76–84,110–125` in raster order. At each pattern reset `a=[1,1]`, `b=[[1,1] for _ in range(3)]`. For state `s=2*h+v`, `c=h+v`, add `log2((b[c][D]/sum(b[c]))/(a[D]/sum(a)))` to bucket s **before** incrementing `a[D]` and `b[c][D]` by 2. Each arm totals the source `kt_ideal_bits` per pattern. Counts agree with J:`measurement.stage1_diagnostic.pooled.contexts.KT4` (KT4 is a count label here, not the comparator).

| (h,v) | D=0 | D=1 | Visits | KT1 bits | KT3 bits | KT gain | Nested MLE gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| (0,0) | 3,432 | 146 | 3,578 | 1,155.805887 | 931.898825 | **223.907062** | 255.086718 |
| (0,1) | 1,054 | 164 | 1,218 | 483.540478 | 422.796326 | **60.744152** | 101.845482 |
| (1,0) | 1,075 | 166 | 1,241 | 473.669647 | 373.999289 | **99.670358** | 132.146146 |
| (1,1) | 1,013 | 150 | 1,163 | 382.945062 | 128.253767 | **254.691295** | 340.056046 |
| Total | 6,574 | 626 | 7,200 | 2,495.961074 | 1,856.948207 | **639.012868** | 829.134392 |

KT contribution from jagged = +747.133063, parity = −108.120195; under MLE parity is zero. The MLE column allocates each pattern's fitted log-likelihood ratio to its observed state/symbol counts. The KT raster attribution is a defined convention, not a unique split of the shared KT3 predictor or order-free state costs. Total is invariant. The companion `FRACTAL_ROUND10_CONTEXT_ATTRIBUTION.md`'s state 11 **36.103074 actual arithmetic bits** and **609.295575 pooled counterfactual excess** are different quantities, not parts of G.

## 4. What the 120 bits physically contain

F/`round10_stream.py:23,66–75,92–101,129–136,156–173` sends exactly **24 × 5-bit unsigned integers** `q ∈ [0,31]`, each `format(q, "05b")`. Each is a Bernoulli probability code: `P(D=1)=(2q+1)/64`, `P(D=0)=(63-2q)/64` (32 odd midpoint levels, spacing 1/32, no zero/one probability; F/`round10_codec.py:76–91`). Context index is `8*(h+v)+4*upper_right+2*north_west+previous_D` (`:29–57`); upper_right is the next horizontal edge on the previous row, missing flags zero and previous_D reset per interior row. The three binary contextual inputs are **not transmitted flags**. No counts, indices, mode tags, presence flags or fit-population IDs are inside the table. Required table(s) inferred by record tags in fixed order; Frozen3 would cost 15, both 135. The Frozen24 table chosen for S1 full retention is:

`0 1 2 2 6 4 6 3 15 15 15 16 13 3 18 14 30 29 30 31 31 31 31 24`

J:`measurement.streams.S1.table_candidates.Frozen24` (population `nonzero_D_population`) and `measurement.stage1_diagnostic.pooled.frozen_fit_tables.nonzero_D_patterns.Frozen24`. J:`measurement.streams.S1.menus.augmented.indexed.frontier.160` = **2,698**; `frontier_scenario.160` = `kt_both/Frozen3:all/Frozen24:nonzero_D_population`; only Frozen24 is actually used in full retention. It is *not* the budget-limited best (156/160, 15 table bits). Independently re-encoded 16 flat parity and 16 Frozen24 jagged records with the stored table and decoded all 32 grids exactly, 160/160. Got 2,578 record bits = 961 boundary (incl. origins) + 16 boundary presence flags + 144 mode/base prefixes + 1,457 arithmetic (including termination). Add 120 table = 2,698 indexed; add 256 directory + 6 padding = 2,960 physical bits (370 bytes), SHA-256 `81da1858b76c3f72c8bc64f275299de04e73671ec2cd96b230ecf8b8dfe90cad`, matching attribution branch. Thus flags/tags are separate real wire charges, but outside ideal G.

## 5. Fixture and boundary statistics

**Parity.** F/`round10.py:265–268` calls `round9.streams`, aliased to `round8.streams` (`round9.py:36`). F/`round2_sieve.py:24–28,44–48,64–71` creates the standard stream by shuffling 16 parity and 16 clumped labels with `Random(20261212)`, then calling the appropriate generator in that order. Parity code:

```python
    r = (0,) + tuple(rng.getrandbits(1) for _ in range(size - 1))
    c = tuple(rng.getrandbits(1) for _ in range(size))
    return tuple(tuple(x ^ y for y in c) for x in r)
```

Thus 31 fair free bits per grid in the generative model; fixed `r[0]=0` removes the redundant XOR gauge. No deliberate runs or repeated/shared vectors: new pseudorandom draws on each pattern from the same seeded RNG (clumped draws also advance it). Top edge = `c`; left edge = `r XOR c[0]`. Recover `r[i]=grid[i][0] XOR grid[0][0]`, `c[j]=grid[0][j]`. On this fixture, all 16 r and all 16 c vectors are distinct, all 32 distinct even modulo complement, and all 32 boundary-difference lines distinct.

| Parity boundary sample | Ones / symbols | Empirical H0 (bit/symbol) | Lag-1 Pearson r | Pooled mean run length |
|---|---:|---:|---:|---:|
| Free r[1:] | 134 / 240 | 0.990159 | −0.019659 | 1.8605 |
| c | 124 / 256 | 0.999295 | −0.067788 | 1.7778 |
| Combined free bits | 258 / 496 | 0.998827 | −0.039840 | 1.8168 |
| Actual raw top + left lines (origin twice) | 260 / 512 | 0.999824 | −0.050148 | 1.8028 |
| Actual XOR differences along the two lines | 252 / 480 | 0.998196 | 0.069767 | 2.0000 |

Combined free-bit max run length is 7; parity difference H1 = 0.995782. Packed parity boundary including one origin per grid: 261/496 ones, H0 = 0.998017. Observed entropy and short runs are consistent with the independent fair draws, not evidence for a shared low-entropy vector dictionary.

**Jagged (sponge).** F/`round8.py:47–62` leaves parity slots intact and substitutes `walk_blob(next(paths), 5)` for clumped slots. F/`round7_part_b.py:16–25,28–59` generates 16 independent-draw walks using a separate `Random(20261215)`, uniform start and 256 uniform cardinal steps clipped to grid bounds. Roughness 5 means brush radius 0, so only visited cells are marked; occupancy is not fixed. F/`round7_codec.py:35–50` defines the packed boundary as origin, 15 adjacent XORs along top, 15 along left. Measure on the 32 jagged boundary lines separately, no joins and no origin included as a difference.

| Jagged boundary differences | Ones / symbols | H0 (bit/symbol) | H1 (bit/next symbol) |
|---|---:|---:|---:|
| Top | 25 / 240 | 0.482066 | 0.485909 |
| Left | 18 / 240 | 0.384312 | 0.387276 |
| Pooled | 43 / 480 | **0.435078** | **0.439485** |

Definitions: H0 = binary plug-in entropy `h2(k/n)`; H1 = sum over previous values `a` of `(n_a/N)*h2(n_a1/n_a)` using adjacent pairs strictly within a line. Pooled jagged difference pair counts 00=367, 01=39, 10=40, 11=2 (448 pairs), lag-1 r=−0.048967. The matching second-symbol marginal H0 is 0.441516, so H1 ≤ that H0 (all-symbol H0 has more leading zeros). Thus empirical difference entropy is about **0.44 bit/symbol vs 1 bit/symbol raw width**. H2 using 416 within-line triples is 0.459003; these are sparse finite-sample order-specific estimates, not a converged entropy rate. Including one origin per pattern gives 48/496 ones, H0=0.458686, with one all-zero boundary. For comparison, undifferenced jagged top + left lines have H0=0.846354, H1=0.410960, lag-1 r=0.776159, mean run length 6.8267. Differences retain the predictable runs as a low one-density. All statistics computed from the digest-matched fixture, using `zip(line,line[1:])` for differences/pairs and maximal equal-bit runs within each line (mean = total symbols / total runs). No new generator or coder was used.

**Checks.** Regenerated S1, replayed all 999 null vectors as in §2, independently reconciled state gains to both arm totals and decoded the full-retention envelope as in §4. Ran `PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider tests/test_fractal_round10_*.py` using the checkout's available virtual environment: `24 passed in 1.22s`, exit 0. No coding, allocation, fixture, or JSON changes. Did not rerun the entire project suite (prior reports record unrelated missing pinned-base fixtures).

## Disclaimer

This is a fixed-fixture read-and-measure audit, not a new codec, a statistically validated hardware saving, or a proof of an optimum beyond the stored menu. The null fixes each boundary/cardinality; it does not test an unconditional generator, held-out populations, or the allocator's adaptive menu/table selection. KT and MLE compare unconditional causal likelihoods on the fixed-count shuffle design, not a normalized contextual likelihood conditional on a supplied count (which would need a count-constrained normalization); MLE omits parameter transmission. Neither the ~805–818-bit position effect nor the ~0.44-bit boundary estimate is directly bankable wire savings. State splits depend on the specified attribution convention, and entropy/run/correlation estimates are descriptive of this finite seed rather than a verified asymptotic source rate. I did not verify independent new seeds, actual physical storage hardware/metadata, an alternative count-conditioned coder, or the full-project suite. Changes in the fixture/seed, prior, context grouping, shuffle design, model or table charges, wire format, held-out fitting or framing contract could change these answers; a failing replay, digest mismatch or incorrectly decoded cell would overturn the relevant pinned-artifact finding.
