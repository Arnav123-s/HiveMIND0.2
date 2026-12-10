# Fractal claims verification

Base: `codex/fractal-round9` at `51e865867e298e5abb88cff2ec5a156ebee6df8c`. Branch: `codex/fractal-claims-verify`.

Independent offline claims audit; no generation-path wiring, codec changes, approximations, or learned judges. Results are exact computations for the specified inputs and interpretations. A mathematically false claim is reported as FAIL even when the tests validating the audit itself pass.

| Check | Verdict | Evidence |
| --- | --- | --- |
| 1. Order + addition | PASS | 0 contradictions; exhaustive basis; P⁴E₁₁=P⁸E₁₁=E₁₁ at L=4 |
| 2. P² | PASS under zero-padding | 0 mismatches |
| 3. Completability | FAIL unrestricted | 14,384 of 19,683 mismatch cases |
| 4. Rank + addition | PASS for matrix dimensions | 0/25,600 substantive mismatches; original vacuous; 621 equal-tiling failures under alternate labels |
| 5. Touch | PASS with raw-model qualification | 0 mismatches; max 4 total logical touches |

Full machine-readable results, including all mismatch records and reconstructible inputs, are in [`fractal_claims_verify.json`](fractal_claims_verify.json). All coordinates are zero-based.

## 1. Order of P — PASS

Pack the boundary and interior back into an L×L field at their natural coordinates. Use zero outside the top and left edges: P(X)[i,j] = X[i,j] ⊕ X[i−1,j] ⊕ X[i,j−1] ⊕ X[i−1,j−1]. This is the user's boundary definition at i=0 or j=0. It is an endomorphism over GF(2), not a permutation of serialized codec bits.

Exact enumeration of all L^2 one-hot arrays and literal repeated P. P is GF(2)-linear, so identity on this basis implies identity on all 2^(L^2) arrays. If a power of two is the identity, the order divides it; ruling out smaller powers of two establishes the order.

Enumerated **1,495** basis vectors across every L=2,…,16, 7,239 basis/power comparisons and 22,172 literal P applications. Identity-claim/repo-check mismatches: **0**.

| L | Basis vectors | Expected order | Observed order | Nonidentity basis counts (power: count) |
| --- | --- | --- | --- | --- |
| 2 | 4 | 2 | 2 | 1: 3, 2: 0 |
| 3 | 9 | 4 | 4 | 1: 8, 2: 5, 4: 0 |
| 4 | 16 | 4 | 4 | 1: 15, 2: 12, 4: 0 |
| 5 | 25 | 8 | 8 | 1: 24, 2: 21, 4: 9, 8: 0 |
| 6 | 36 | 8 | 8 | 1: 35, 2: 32, 4: 20, 8: 0 |
| 7 | 49 | 8 | 8 | 1: 48, 2: 45, 4: 33, 8: 0 |
| 8 | 64 | 8 | 8 | 1: 63, 2: 60, 4: 48, 8: 0 |
| 9 | 81 | 16 | 16 | 1: 80, 2: 77, 4: 65, 8: 17, 16: 0 |
| 10 | 100 | 16 | 16 | 1: 99, 2: 96, 4: 84, 8: 36, 16: 0 |
| 11 | 121 | 16 | 16 | 1: 120, 2: 117, 4: 105, 8: 57, 16: 0 |
| 12 | 144 | 16 | 16 | 1: 143, 2: 140, 4: 128, 8: 80, 16: 0 |
| 13 | 169 | 16 | 16 | 1: 168, 2: 165, 4: 153, 8: 105, 16: 0 |
| 14 | 196 | 16 | 16 | 1: 195, 2: 192, 4: 180, 8: 132, 16: 0 |
| 15 | 225 | 16 | 16 | 1: 224, 2: 221, 4: 209, 8: 161, 16: 0 |
| 16 | 256 | 16 | 16 | 1: 255, 2: 252, 4: 240, 8: 192, 16: 0 |

Cross-check against the pinned `round6_part_b.transform`: 256 L=16 basis vectors, 0 mismatches after converting the dense field to boundary bits and sorted interior-one positions.

The nonzero counts at smaller powers are required counterexamples to premature identity, not failures. For example, at L=16 the one at (0,0) gives the following one-valued support (all other entries zero):

| Power | Input one positions | Output one positions |
| --- | --- | --- |
| 1 | (0,0) | (0,0), (0,1), (1,0), (1,1) |
| 2 | (0,0) | (0,0), (0,2), (2,0), (2,2) |
| 4 | (0,0) | (0,0), (0,4), (4,0), (4,4) |
| 8 | (0,0) | (0,0), (0,8), (8,0), (8,8) |

The JSON records the first witness at every nonidentity power for every L, plus all unexpected basis mismatches if any. Since the target power is the identity, the order must divide that power; excluding every smaller power of two determines the exact order, not merely an upper bound.

### Addition 1. Convention discriminator — L=4, E₁₁

Two independent literal eight-step P compositions on E_11 using the respective index conventions; record the fourth and eighth iterates. Row strings and zero-based supports fully specify each array.

The brief uses zero-based indexing (primary), so E_34 and E_43 lie outside L=4. If the candidate uses one-based indexing instead, E_11 is the top-left array cell and E_34, E_43 are the zero-based cells (2,3), (3,2).

The extra checks use 16 literal P applications. Under the brief's zero-based indexing, the input has a single one in the second row and second column. Here are the full arrays:

**P^4 E₁₁**:

```text
0000
0100
0000
0000
```

**P^8 E₁₁**:

```text
0000
0100
0000
0000
```

Both outputs are exactly **E₁₁ alone**. As zero-based arrays, E₃₄ and E₄₃ do not exist at L=4. If the competing expression was intended in one-based indexing, we also evaluated that interpretation without changing the operator:

| One-based convention | Explicit array (rows separated by /) |
| --- | --- |
| Input E₁₁ | 1000 / 0000 / 0000 / 0000 |
| P^4 E₁₁ | 1000 / 0000 / 0000 / 0000 |
| P^8 E₁₁ | 1000 / 0000 / 0000 / 0000 |
| E₁₁ + E₃₄ + E₄₃ (competing candidate) | 1000 / 0000 / 0001 / 0010 |

The one-based competing candidate differs from each output at zero-based positions (2,3), (3,2). Thus the stated boundary convention gives identity at both exponents, not the three-cell candidate. The result follows from the operator actually used; no alternative boundary was silently imposed.

## 2. P squared — PASS (specified zero-padding)

S2[i,j] = X[i,j] XOR X[i-2,j] XOR X[i,j-2] XOR X[i-2,j-2]; any negative index gives zero, never wrapping. Top-left 2x2 is unchanged; top two rows and left two columns outside that corner use lag-two one-axis differences.

Compare literal P(P(X)) to an independently coded four-corner S2 for every basis vector and seeded random arrays. Both maps are linear, so the basis comparisons establish equality for all arrays at these sizes.

Python random.Random(seed).getrandbits(1) per cell, row-major; independent generator per L.

Total 384 random arrays and 336 basis vectors; **0 mismatches** with the chosen rule.

| L | Seed | Random tested | Random mismatches | Basis tested | Basis mismatches | Alt rim: random mismatches | Alt rim: basis mismatches |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 20261214 | 128 | 0 | 16 | 0 | 128 | 10 |
| 8 | 20261218 | 128 | 0 | 64 | 0 | 128 | 26 |
| 16 | 20261226 | 128 | 0 | 256 | 0 | 128 | 58 |

**Boundary ambiguity.** Span 2 needs a two-cell top/left boundary. Keeping lag-one values on that rim while applying span-two interior corners is a different rule; all of its disagreement records are reported separately, not counted as mismatches against the chosen zero-padding convention. Retaining lag-one only on row 0/column 0 and using zero padding for the remaining rim is yet another convention, not equal to P^2 (e.g. the same anchor witness differs at (0,1)). A periodic or clipped-without-padding convention would also change the boundary or output shape.

Explicit L=4 counterexample to the mixed rim interpretation, with each array shown row by row:

- X: `1000 / 0000 / 0000 / 0000`
- P²(X): `1010 / 0000 / 1010 / 0000`
- Alternative rim: `1100 / 1100 / 0010 / 0000`
- Differing positions: (0,1), (0,2), (1,0), (1,1), (2,0).

The agreement is exact on the tested bases, not merely statistical agreement on random inputs. The algebra explains the result: writing row/column shifts as Sᵣ and S꜀, P=(I+Sᵣ)(I+S꜀); the shifts commute and all cross terms cancel upon squaring over GF(2).

## 3. Deciding test — FAIL for all 512 full arrays

**Universe:** All 512 unrestricted binary 3x3 arrays; no condition on D. For every observation mask (512 subsets) and every assignment of its observed bits, the program visited every one of the 512 full arrays, checking `(full & observation_mask) == observed_one_mask`. This is 19,683 partial configurations and **10,077,696** matching comparisons, not a sampling run.

For each actual nonempty solution set, translate by one completion, calculate the GF(2) rank of all translated arrays, and check cardinality equals 2^rank; this proves that the set equals its affine span. Assess codimension in the nine-dimensional raw array space. Independently rank the observed-edge incidence vectors in GF(2)^6 and enumerate all nonempty observed edge subsets of even degree at every vertex (all cycle-space elements, including six-cycles, not just observed 2×2 squares). Compare actual existence with even XOR around each of these subsets. Incidence rank r=6−c is also cross-checked by connected components c, including all isolated vertices. No separate definition of β is supplied: the concrete rank claim is what is tested. If β denotes the component count, β−1 would be the dimension of the nonempty solution space *within* the additive model, not its codimension.

**Expected:** 0 mismatches. **Actual union of mismatching partial configurations: 14,384 of 19,683.**

| Assertion | Count |
| --- | --- |
| Unrestricted completable cases | 19,683 |
| Unrestricted noncompletable cases | 0 |
| Affine (nonempty) solution sets | 19,683 |
| Affine mismatches | 0 |
| Incidence-codimension mismatches | 14,384 |
| Assignments satisfying every observed cycle constraint | 10,155 |
| Cycle-completability equivalence mismatches | 9,528 |
| Union of mismatches (not sum; predicates overlap) | 14,384 |
| Observation patterns with cycles | 184/512 |
| Incidence rank vs components cross-check mismatches | 0 |
| Cycle-space dimension cross-check mismatches | 0 |
| Completion-count formula cross-check mismatches | 0 |

Breakdown by number k of observed cells:

| k | Patterns | Cyclic patterns | Assignments | Completable | Cycle-satisfying | Affine mismatches | Codim mismatches | Cycle mismatches | Any mismatch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | 0 | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| 1 | 9 | 0 | 18 | 18 | 18 | 0 | 0 | 0 | 0 |
| 2 | 36 | 0 | 144 | 144 | 144 | 0 | 0 | 0 | 0 |
| 3 | 84 | 0 | 672 | 672 | 672 | 0 | 0 | 0 | 0 |
| 4 | 126 | 9 | 2016 | 2016 | 1944 | 0 | 144 | 72 | 144 |
| 5 | 126 | 45 | 4032 | 4032 | 3312 | 0 | 1440 | 720 | 1440 |
| 6 | 84 | 84 | 5376 | 5376 | 2592 | 0 | 5376 | 2784 | 5376 |
| 7 | 36 | 36 | 4608 | 4608 | 1152 | 0 | 4608 | 3456 | 4608 |
| 8 | 9 | 9 | 2304 | 2304 | 288 | 0 | 2304 | 2016 | 2304 |
| 9 | 1 | 1 | 512 | 512 | 32 | 0 | 512 | 480 | 512 |

### Codimension counterexample (cycle parity even)

Partial (rows separated by `/`, `?` unobserved): `00? / 00? / ???`. Observation mask 27, observed-one mask 0, graph rank 3, component count 3, cycle masks `[27]`, violated masks `[]`.

Brute force found 32 unrestricted solutions, including `000 / 000 / 000`. Actual affine dimension 5, codimension **4** versus claim **3**. Complete list of full-array masks: `[0, 4, 32, 36, 64, 68, 96, 100, 128, 132, 160, 164, 192, 196, 224, 228, 256, 260, 288, 292, 320, 324, 352, 356, 384, 388, 416, 420, 448, 452, 480, 484]`. Under the *different* D=0 restriction there are 4 completions.

### Completability counterexample (cycle parity odd)

Partial (rows separated by `/`, `?` unobserved): `10? / 00? / ???`. Observation mask 27, observed-one mask 1, graph rank 3, component count 3, cycle masks `[27]`, violated masks `[27]`.

Brute force found 32 unrestricted solutions, including `100 / 000 / 000`. Actual affine dimension 5, codimension **4** versus claim **3**. Complete list of full-array masks: `[1, 5, 33, 37, 65, 69, 97, 101, 129, 133, 161, 165, 193, 197, 225, 229, 257, 261, 289, 293, 321, 325, 353, 357, 385, 389, 417, 421, 449, 453, 481, 485]`. Under the *different* D=0 restriction there are 0 completions.

Every raw observation fixes one independent bit; the actual dimension is 9−k regardless of graph cycles. All assignments extend (unobserved bits are free), even those with odd cycle parity. On any cyclic graph, incidence rank r<k, so all assignments on it falsify the claimed codimension. Thus all cycle-predicate mismatches are also codimension mismatches; adding these counts would double-count.

**Complete mismatch ledger:** `checks.3_completability.mismatch_patterns` in the JSON contains 184 records. bit 3*i+j denotes cell (i,j); observation mask has 1 for known cells; observed-one mask has 1 for observed cells with value 1. Each listed observation mask groups its complete failing assignments. The value 'all' denotes every submask v satisfying v & mask == v; otherwise the listed observed-one masks are exact. The full completion set is {x in [0,511] : x & mask == v}. All parity-violating cycles can be recovered by testing odd popcount(v & cycle_mask). Each record also records the actual solution cardinality, affine dimension, codimension, connected components, predicted incidence rank, and all parity-subset masks. The shorthand is lossless, not a sample of failures.

### Separate restricted model (D=0) — PASS

Do not substitute this for the requested 512-array test. The repository's `parity.py` requires X[i,j]=u[i] XOR v[j]. Directly filter all 512 arrays on the four interior plaquettes; independently enumerate 64 assignments of six row/column potentials, quotienting the global simultaneous flip. Both methods give the same 32 arrays (equality: True), an affine space of dimension 5.

Re-evaluating all 19,683 partial configurations gives 10,155 completable or affine subsets and 9,528 noncompletable cases. Codimension measured **inside dimension 5** is the incidence rank. Using ambient dimension 9 instead gives 10,155 codimension mismatches even here.

| Restricted audit | Mismatches |
| --- | --- |
| Affine solution-set property | 0 |
| Incidence codimension in dimension 5 | 0 |
| Cycle constraints iff completable | 0 |
| Exact solution sets vs independently enumerated potentials | 0 |
| Union | 0 |

The distinction is structural: if D is unconstrained, arbitrary values are legal. If a fixed nonzero D were supplied (not tested), subtracting a particular solution would give a translate of the D=0 space; cycle constraints would have offsets, not necessarily zero parity.

## 4. Rank bound — PASS (clarified p,q = count matrix dimensions)

The addition confirms p,q mean the numbers of block rows and block columns, so the original rank(C)≤2+min(p,q) is vacuous. We retain the block-cell-size interpretation as a separate ambiguity audit; its failures are not failures of the clarified claim.

Earlier alternative block-cell-size diagnostic: C[a,b] = sum(X[i,j] for a*p <= i < (a+1)*p and b*q <= j < (b+1)*q). p,q denote block height,width in cells. Origin is (0,0); p and q divide L; C has (L/p) rows and (L/q) columns. This extends the repository's aligned equal-square direct-count convention (round2_sieve.FlatCountArray/direct_count) to rectangles.

Rank over Q (equivalently R for integer counts), not GF(2), using exact integer row elimination with gcd reduction. Every block count is a direct integer sum; no floating-point tolerance or numerical rank estimate is used.

### L=8

Seed `20261218`, 16 structured arrays and 64 random binary arrays; identical sample pool for all partitions. All 16 divisor pairs, 1,280 total checks, **207 mismatches under the block-cell-size labels**. All 48 additional edge-clipped pairs, 3,840 checks, **0 mismatches** (separate alternative).

Alternate labels (block dimensions in cells): maximum observed rank for every equal tiling.

| p | q | Count matrix | Bound | Max rank | First max sample | Mismatches / cases |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 8×8 | 3 | 8 | identity | 69/80 |
| 1 | 2 | 8×4 | 3 | 4 | identity | 69/80 |
| 1 | 4 | 8×2 | 3 | 2 | identity | 0/80 |
| 1 | 8 | 8×1 | 3 | 1 | ones | 0/80 |
| 2 | 1 | 4×8 | 3 | 4 | identity | 69/80 |
| 2 | 2 | 4×4 | 4 | 4 | identity | 0/80 |
| 2 | 4 | 4×2 | 4 | 2 | identity | 0/80 |
| 2 | 8 | 4×1 | 4 | 1 | ones | 0/80 |
| 4 | 1 | 2×8 | 3 | 2 | identity | 0/80 |
| 4 | 2 | 2×4 | 4 | 2 | identity | 0/80 |
| 4 | 4 | 2×2 | 6 | 2 | identity | 0/80 |
| 4 | 8 | 2×1 | 6 | 1 | ones | 0/80 |
| 8 | 1 | 1×8 | 3 | 1 | ones | 0/80 |
| 8 | 2 | 1×4 | 4 | 1 | ones | 0/80 |
| 8 | 4 | 1×2 | 6 | 1 | ones | 0/80 |
| 8 | 8 | 1×1 | 10 | 1 | ones | 0/80 |

**Counterexample under block-cell-size labels:** X=I_8, p=q=1, so C=X and rank=8 > 3. Exact count matrix (row strings): `10000000 / 01000000 / 00100000 / 00010000 / 00001000 / 00000100 / 00000010 / 00000001`.

Extra clipped-edge cases. Each entry is **max rank / mismatch count** out of the same sample pool; — marks a divisor pair already included in the preceding table.

| p \ q | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | — | — | 3/0 | — | 2/0 | 2/0 | 2/0 | — |
| 2 | — | — | 3/0 | — | 2/0 | 2/0 | 2/0 | — |
| 3 | 3/0 | 3/0 | 3/0 | 2/0 | 2/0 | 2/0 | 2/0 | 1/0 |
| 4 | — | — | 2/0 | — | 2/0 | 2/0 | 2/0 | — |
| 5 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 1/0 |
| 6 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 1/0 |
| 7 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 1/0 |
| 8 | — | — | 1/0 | — | 1/0 | 1/0 | 1/0 | — |

Clarified p,q = number of block rows/columns: 1,280 relabelled checks, 0 mismatches. This bound is weaker than the dimension bound rank(C)≤min(p,q); it is tautological regardless of the sample. Maxima for each alternative pair:

| p | q | Count matrix | Bound | Max rank | First max sample | Mismatches / cases |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1×1 | 3 | 1 | ones | 0/80 |
| 1 | 2 | 1×2 | 3 | 1 | ones | 0/80 |
| 1 | 4 | 1×4 | 3 | 1 | ones | 0/80 |
| 1 | 8 | 1×8 | 3 | 1 | ones | 0/80 |
| 2 | 1 | 2×1 | 3 | 1 | ones | 0/80 |
| 2 | 2 | 2×2 | 4 | 2 | identity | 0/80 |
| 2 | 4 | 2×4 | 4 | 2 | identity | 0/80 |
| 2 | 8 | 2×8 | 4 | 2 | identity | 0/80 |
| 4 | 1 | 4×1 | 3 | 1 | ones | 0/80 |
| 4 | 2 | 4×2 | 4 | 2 | identity | 0/80 |
| 4 | 4 | 4×4 | 6 | 4 | identity | 0/80 |
| 4 | 8 | 4×8 | 6 | 4 | identity | 0/80 |
| 8 | 1 | 8×1 | 3 | 1 | ones | 0/80 |
| 8 | 2 | 8×2 | 4 | 2 | identity | 0/80 |
| 8 | 4 | 8×4 | 6 | 4 | identity | 0/80 |
| 8 | 8 | 8×8 | 10 | 8 | identity | 0/80 |

### L=16

Seed `20261226`, 16 structured arrays and 64 random binary arrays; identical sample pool for all partitions. All 25 divisor pairs, 2,000 total checks, **414 mismatches under the block-cell-size labels**. All 231 additional edge-clipped pairs, 18,480 checks, **483 mismatches** (separate alternative).

Alternate labels (block dimensions in cells): maximum observed rank for every equal tiling.

| p | q | Count matrix | Bound | Max rank | First max sample | Mismatches / cases |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 16×16 | 3 | 16 | identity | 69/80 |
| 1 | 2 | 16×8 | 3 | 8 | identity | 69/80 |
| 1 | 4 | 16×4 | 3 | 4 | identity | 69/80 |
| 1 | 8 | 16×2 | 3 | 2 | identity | 0/80 |
| 1 | 16 | 16×1 | 3 | 1 | ones | 0/80 |
| 2 | 1 | 8×16 | 3 | 8 | identity | 69/80 |
| 2 | 2 | 8×8 | 4 | 8 | identity | 69/80 |
| 2 | 4 | 8×4 | 4 | 4 | identity | 0/80 |
| 2 | 8 | 8×2 | 4 | 2 | identity | 0/80 |
| 2 | 16 | 8×1 | 4 | 1 | ones | 0/80 |
| 4 | 1 | 4×16 | 3 | 4 | identity | 69/80 |
| 4 | 2 | 4×8 | 4 | 4 | identity | 0/80 |
| 4 | 4 | 4×4 | 6 | 4 | identity | 0/80 |
| 4 | 8 | 4×2 | 6 | 2 | identity | 0/80 |
| 4 | 16 | 4×1 | 6 | 1 | ones | 0/80 |
| 8 | 1 | 2×16 | 3 | 2 | identity | 0/80 |
| 8 | 2 | 2×8 | 4 | 2 | identity | 0/80 |
| 8 | 4 | 2×4 | 6 | 2 | identity | 0/80 |
| 8 | 8 | 2×2 | 10 | 2 | identity | 0/80 |
| 8 | 16 | 2×1 | 10 | 1 | ones | 0/80 |
| 16 | 1 | 1×16 | 3 | 1 | ones | 0/80 |
| 16 | 2 | 1×8 | 4 | 1 | ones | 0/80 |
| 16 | 4 | 1×4 | 6 | 1 | ones | 0/80 |
| 16 | 8 | 1×2 | 10 | 1 | ones | 0/80 |
| 16 | 16 | 1×1 | 18 | 1 | ones | 0/80 |

**Counterexample under block-cell-size labels:** X=I_16, p=q=1, so C=X and rank=16 > 3. Exact count matrix (row strings): `1000000000000000 / 0100000000000000 / 0010000000000000 / 0001000000000000 / 0000100000000000 / 0000010000000000 / 0000001000000000 / 0000000100000000 / 0000000010000000 / 0000000001000000 / 0000000000100000 / 0000000000010000 / 0000000000001000 / 0000000000000100 / 0000000000000010 / 0000000000000001`.

Extra clipped-edge cases. Each entry is **max rank / mismatch count** out of the same sample pool; — marks a divisor pair already included in the preceding table.

| p \ q | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | — | — | 6/69 | — | 4/69 | 3/0 | 3/0 | — | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | — |
| 2 | — | — | 6/69 | — | 4/0 | 3/0 | 3/0 | — | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | — |
| 3 | 6/69 | 6/69 | 6/69 | 4/0 | 4/0 | 3/0 | 3/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 1/0 |
| 4 | — | — | 4/0 | — | 4/0 | 3/0 | 3/0 | — | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | — |
| 5 | 4/69 | 4/0 | 4/0 | 4/0 | 4/0 | 3/0 | 3/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 1/0 |
| 6 | 3/0 | 3/0 | 3/0 | 3/0 | 3/0 | 3/0 | 3/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 1/0 |
| 7 | 3/0 | 3/0 | 3/0 | 3/0 | 3/0 | 3/0 | 3/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 1/0 |
| 8 | — | — | 2/0 | — | 2/0 | 2/0 | 2/0 | — | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | — |
| 9 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 1/0 |
| 10 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 1/0 |
| 11 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 1/0 |
| 12 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 1/0 |
| 13 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 1/0 |
| 14 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 1/0 |
| 15 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 | 1/0 |
| 16 | — | — | 1/0 | — | 1/0 | 1/0 | 1/0 | — | 1/0 | 1/0 | 1/0 | 1/0 | 1/0 | 1/0 | 1/0 | — |

Clarified p,q = number of block rows/columns: 2,000 relabelled checks, 0 mismatches. This bound is weaker than the dimension bound rank(C)≤min(p,q); it is tautological regardless of the sample. Maxima for each alternative pair:

| p | q | Count matrix | Bound | Max rank | First max sample | Mismatches / cases |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1×1 | 3 | 1 | ones | 0/80 |
| 1 | 2 | 1×2 | 3 | 1 | ones | 0/80 |
| 1 | 4 | 1×4 | 3 | 1 | ones | 0/80 |
| 1 | 8 | 1×8 | 3 | 1 | ones | 0/80 |
| 1 | 16 | 1×16 | 3 | 1 | ones | 0/80 |
| 2 | 1 | 2×1 | 3 | 1 | ones | 0/80 |
| 2 | 2 | 2×2 | 4 | 2 | identity | 0/80 |
| 2 | 4 | 2×4 | 4 | 2 | identity | 0/80 |
| 2 | 8 | 2×8 | 4 | 2 | identity | 0/80 |
| 2 | 16 | 2×16 | 4 | 2 | identity | 0/80 |
| 4 | 1 | 4×1 | 3 | 1 | ones | 0/80 |
| 4 | 2 | 4×2 | 4 | 2 | identity | 0/80 |
| 4 | 4 | 4×4 | 6 | 4 | identity | 0/80 |
| 4 | 8 | 4×8 | 6 | 4 | identity | 0/80 |
| 4 | 16 | 4×16 | 6 | 4 | identity | 0/80 |
| 8 | 1 | 8×1 | 3 | 1 | ones | 0/80 |
| 8 | 2 | 8×2 | 4 | 2 | identity | 0/80 |
| 8 | 4 | 8×4 | 6 | 4 | identity | 0/80 |
| 8 | 8 | 8×8 | 10 | 8 | identity | 0/80 |
| 8 | 16 | 8×16 | 10 | 8 | identity | 0/80 |
| 16 | 1 | 16×1 | 3 | 1 | ones | 0/80 |
| 16 | 2 | 16×2 | 4 | 2 | identity | 0/80 |
| 16 | 4 | 16×4 | 6 | 4 | identity | 0/80 |
| 16 | 8 | 16×8 | 10 | 8 | identity | 0/80 |
| 16 | 16 | 16×16 | 18 | 16 | identity | 0/80 |

Every tested matrix's rank (in sample order), all original arrays, and **every** rank-bound mismatch with its complete count matrix, sample ID, block dimensions, exact rank and asserted bound are in the JSON.

Clipping variant: All additional pairs 1<=p,q<=L where p or q does not divide L. Same grid origin and sum, but intervals stop at L: edge blocks may be shorter; C has ceil(L/p) rows and ceil(L/q) columns.

Clarified labels: The original vacuous bound, tested on equal-size tilings: Relabel each equal-size tiling by p=L/block_height and q=L/block_width, i.e. p,q denote the numbers of block rows and columns; bound is tautological by matrix shape. No assertion of enumeration of arbitrary nonuniform row/column cuts.

Scope not enumerated: All binary grids at L=8 or L=16; overlapping/sliding windows (not partitions); unaligned or arbitrary nonuniform cuts (not equal p-by-q blocks or the defined edge-clipped tiling).

### Addition 2. Substantive defect-rank bound — PASS

p,q are the actual numbers of block rows and columns in C. k is the number of nonzero interior plaquettes D(i,j), computed by XORing the four adjacent corners for every 1<=i,j<L, excluding all boundary entries. Check rank(C) <= min(p,q,k+2) on every tested equal or clipped block partition. The earlier rank(C) <= 2+min(p,q) is vacuous by matrix dimensions.

All equal and edge-clipped partitions evaluated above are reused, with the identical arrays and exact computed count-matrix ranks. For each array independently enumerate all (L−1)² interior corners and count the nonzero D entries, then compare the measured rank against min(p,q,k+2). For every tiling we also check the original vacuous 2+min(p,q) bound with the correct dimension labels.

| L | Partitions | Matrix shapes | Cases | Vacuous mismatches | Defect-bound mismatches | Tight cases | Defect cap active | Active and tight |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 64 | 25 | 5120 | 0 | 0 | 4625 | 70 | 22 |
| 16 | 256 | 49 | 20480 | 0 | 0 | 18560 | 385 | 101 |

‘Defect cap active’ counts cases with k+2 < min(p,q), rather than counting shape-only checks as evidence for the substantive bound. ‘Active and tight’ additionally means rank(C)=k+2. The JSON retains each source array's k and all defect coordinates and every individual tiling's per-sample ranks, k values, bounds and mismatch records. Because different clipped block sizes can produce the same dimensions, the tables below aggregate every such tiling by its actual (p,q); bound ranges reflect different k values, not an approximate rank.

#### L=8 — maximum observed rank by actual count matrix shape

| p | q | Tilings | Cases | Max rank | Min–max bound | Defect cap active | Tight active | Mismatches |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 | 80 | 1 | 1–1 | 0 | 0 | 0 |
| 1 | 2 | 4 | 320 | 1 | 1–1 | 0 | 0 | 0 |
| 1 | 3 | 1 | 80 | 1 | 1–1 | 0 | 0 | 0 |
| 1 | 4 | 1 | 80 | 1 | 1–1 | 0 | 0 | 0 |
| 1 | 8 | 1 | 80 | 1 | 1–1 | 0 | 0 | 0 |
| 2 | 1 | 4 | 320 | 1 | 1–1 | 0 | 0 | 0 |
| 2 | 2 | 16 | 1280 | 2 | 2–2 | 0 | 0 | 0 |
| 2 | 3 | 4 | 320 | 2 | 2–2 | 0 | 0 | 0 |
| 2 | 4 | 4 | 320 | 2 | 2–2 | 0 | 0 | 0 |
| 2 | 8 | 4 | 320 | 2 | 2–2 | 0 | 0 | 0 |
| 3 | 1 | 1 | 80 | 1 | 1–1 | 0 | 0 | 0 |
| 3 | 2 | 4 | 320 | 2 | 2–2 | 0 | 0 | 0 |
| 3 | 3 | 1 | 80 | 3 | 2–3 | 7 | 3 | 0 |
| 3 | 4 | 1 | 80 | 3 | 2–3 | 7 | 2 | 0 |
| 3 | 8 | 1 | 80 | 3 | 2–3 | 7 | 3 | 0 |
| 4 | 1 | 1 | 80 | 1 | 1–1 | 0 | 0 | 0 |
| 4 | 2 | 4 | 320 | 2 | 2–2 | 0 | 0 | 0 |
| 4 | 3 | 1 | 80 | 3 | 2–3 | 7 | 2 | 0 |
| 4 | 4 | 1 | 80 | 4 | 2–4 | 8 | 2 | 0 |
| 4 | 8 | 1 | 80 | 4 | 2–4 | 8 | 2 | 0 |
| 8 | 1 | 1 | 80 | 1 | 1–1 | 0 | 0 | 0 |
| 8 | 2 | 4 | 320 | 2 | 2–2 | 0 | 0 | 0 |
| 8 | 3 | 1 | 80 | 3 | 2–3 | 7 | 3 | 0 |
| 8 | 4 | 1 | 80 | 4 | 2–4 | 8 | 2 | 0 |
| 8 | 8 | 1 | 80 | 8 | 2–8 | 11 | 3 | 0 |

#### L=16 — maximum observed rank by actual count matrix shape

| p | q | Tilings | Cases | Max rank | Min–max bound | Defect cap active | Tight active | Mismatches |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 | 80 | 1 | 1–1 | 0 | 0 | 0 |
| 1 | 2 | 8 | 640 | 1 | 1–1 | 0 | 0 | 0 |
| 1 | 3 | 2 | 160 | 1 | 1–1 | 0 | 0 | 0 |
| 1 | 4 | 2 | 160 | 1 | 1–1 | 0 | 0 | 0 |
| 1 | 6 | 1 | 80 | 1 | 1–1 | 0 | 0 | 0 |
| 1 | 8 | 1 | 80 | 1 | 1–1 | 0 | 0 | 0 |
| 1 | 16 | 1 | 80 | 1 | 1–1 | 0 | 0 | 0 |
| 2 | 1 | 8 | 640 | 1 | 1–1 | 0 | 0 | 0 |
| 2 | 2 | 64 | 5120 | 2 | 2–2 | 0 | 0 | 0 |
| 2 | 3 | 16 | 1280 | 2 | 2–2 | 0 | 0 | 0 |
| 2 | 4 | 16 | 1280 | 2 | 2–2 | 0 | 0 | 0 |
| 2 | 6 | 8 | 640 | 2 | 2–2 | 0 | 0 | 0 |
| 2 | 8 | 8 | 640 | 2 | 2–2 | 0 | 0 | 0 |
| 2 | 16 | 8 | 640 | 2 | 2–2 | 0 | 0 | 0 |
| 3 | 1 | 2 | 160 | 1 | 1–1 | 0 | 0 | 0 |
| 3 | 2 | 16 | 1280 | 2 | 2–2 | 0 | 0 | 0 |
| 3 | 3 | 4 | 320 | 3 | 2–3 | 28 | 9 | 0 |
| 3 | 4 | 4 | 320 | 3 | 2–3 | 28 | 7 | 0 |
| 3 | 6 | 2 | 160 | 3 | 2–3 | 14 | 5 | 0 |
| 3 | 8 | 2 | 160 | 3 | 2–3 | 14 | 4 | 0 |
| 3 | 16 | 2 | 160 | 3 | 2–3 | 14 | 5 | 0 |
| 4 | 1 | 2 | 160 | 1 | 1–1 | 0 | 0 | 0 |
| 4 | 2 | 16 | 1280 | 2 | 2–2 | 0 | 0 | 0 |
| 4 | 3 | 4 | 320 | 3 | 2–3 | 28 | 7 | 0 |
| 4 | 4 | 4 | 320 | 4 | 2–4 | 32 | 6 | 0 |
| 4 | 6 | 2 | 160 | 4 | 2–4 | 16 | 4 | 0 |
| 4 | 8 | 2 | 160 | 4 | 2–4 | 16 | 3 | 0 |
| 4 | 16 | 2 | 160 | 4 | 2–4 | 16 | 4 | 0 |
| 6 | 1 | 1 | 80 | 1 | 1–1 | 0 | 0 | 0 |
| 6 | 2 | 8 | 640 | 2 | 2–2 | 0 | 0 | 0 |
| 6 | 3 | 2 | 160 | 3 | 2–3 | 14 | 5 | 0 |
| 6 | 4 | 2 | 160 | 4 | 2–4 | 16 | 4 | 0 |
| 6 | 6 | 1 | 80 | 6 | 2–6 | 9 | 3 | 0 |
| 6 | 8 | 1 | 80 | 6 | 2–6 | 9 | 2 | 0 |
| 6 | 16 | 1 | 80 | 6 | 2–6 | 9 | 3 | 0 |
| 8 | 1 | 1 | 80 | 1 | 1–1 | 0 | 0 | 0 |
| 8 | 2 | 8 | 640 | 2 | 2–2 | 0 | 0 | 0 |
| 8 | 3 | 2 | 160 | 3 | 2–3 | 14 | 4 | 0 |
| 8 | 4 | 2 | 160 | 4 | 2–4 | 16 | 3 | 0 |
| 8 | 6 | 1 | 80 | 6 | 2–6 | 9 | 2 | 0 |
| 8 | 8 | 1 | 80 | 8 | 2–8 | 11 | 2 | 0 |
| 8 | 16 | 1 | 80 | 8 | 2–8 | 11 | 2 | 0 |
| 16 | 1 | 1 | 80 | 1 | 1–1 | 0 | 0 | 0 |
| 16 | 2 | 8 | 640 | 2 | 2–2 | 0 | 0 | 0 |
| 16 | 3 | 2 | 160 | 3 | 2–3 | 14 | 5 | 0 |
| 16 | 4 | 2 | 160 | 4 | 2–4 | 16 | 4 | 0 |
| 16 | 6 | 1 | 80 | 6 | 2–6 | 9 | 3 | 0 |
| 16 | 8 | 1 | 80 | 8 | 2–8 | 11 | 2 | 0 |
| 16 | 16 | 1 | 80 | 16 | 2–16 | 11 | 3 | 0 |

#### Required L=3 one-defect witness

Input and singleton-block count matrix C (p=q=3, each block 1×1):

```text
010
101
011
```

Defect positions (zero-based): (2,2); k=1. All other interior plaquettes are zero. Exact rational rank **3**, determinant -1, bound min(3,3,1+2)=3; tight: True. The asserted rank exactly 3 is verified, including a nonzero determinant certificate.

**Why the defect bound is substantive.** This argument explains, rather than replaces, the exact enumeration. Let S[i,j]=(−1)^X[i,j]. If row i contains no nonzero interior plaquettes, then the XOR difference between rows i and i−1 is constant across columns, making S[i,:]=±S[i−1,:]. Thus the sign matrix rank is at most one plus the number of defect-bearing rows, at most k+1. Since X=(J−S)/2 for the all-ones matrix J, rank(X)≤k+2. Block sums can be written as C=A X Bᵀ with row/column grouping indicator matrices; rank(C)≤min(p,q,rank(X)). This algebra applies even to nonuniform row and column groupings, but the numerical enumeration above is limited to the stated aligned equal and clipped partitions.

## 5. Touch count — PASS (raw query claim qualified)

Every unit-cell flip at L=4,8,16; GF(2) linearity covers every starting array. Cross-checked against round7_codec.transform.

In the dense P field a flip of X[r,c] toggles only the in-bounds coordinates in {r,r+1}×{c,c+1}; count the first row/column as boundary (the shared anchor counted once), all others as interior. For each unit-cell change, compare actual P output with these expected coords and the existing codec's boundary and interior supports. The XOR difference is independent of the starting array, so testing a unit vector for every site covers every possible starting grid.

| L | Unit flips | Existing codec cross-checks | Max interior | Max boundary | Max total | Mismatches |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 16 | 16 | 4 | 3 | 4 | 0 |
| 8 | 64 | 64 | 4 | 3 | 4 | 0 |
| 16 | 256 | 256 | 4 | 3 | 4 | 0 |

Four interior changes occur for any r,c in 1,…,L−2. Three boundary changes occur only at (0,0), where just one interior entry changes. Maximum **four total** occurs for r,c≤L−2. The separate maxima 4 and 3 cannot be added; they occur at different cells. Here are the full joint touch-count histograms:

| L | Interior touches | Boundary touches | Total touches | Number of cells |
| --- | --- | --- | --- | --- |
| 4 | 1 | 0 | 1 | 1 |
| 4 | 1 | 1 | 2 | 2 |
| 4 | 1 | 3 | 4 | 1 |
| 4 | 2 | 0 | 2 | 4 |
| 4 | 2 | 2 | 4 | 4 |
| 4 | 4 | 0 | 4 | 4 |
| 8 | 1 | 0 | 1 | 1 |
| 8 | 1 | 1 | 2 | 2 |
| 8 | 1 | 3 | 4 | 1 |
| 8 | 2 | 0 | 2 | 12 |
| 8 | 2 | 2 | 4 | 12 |
| 8 | 4 | 0 | 4 | 36 |
| 16 | 1 | 0 | 1 | 1 |
| 16 | 1 | 1 | 2 | 2 |
| 16 | 1 | 3 | 4 | 1 |
| 16 | 2 | 0 | 2 | 28 |
| 16 | 2 | 2 | 4 | 28 |
| 16 | 4 | 0 | 4 | 196 |

The JSON retains per-cell counts, all maximizing coordinates, and any discrepancies. These are *logical* coordinates of (boundary,D); number of changes to a serialized variable-length Rice/enumerative record or physical switch/read operations is not asserted.

### Raw row and column consistency (conditional existence of a worst case)

Unindexed raw table of accepted row-XOR-column commitments; candidate (0,0)=1 is uncommitted; the off-cross interior is fully observed zero. Each cross arm has zero or one accepted zero. Enumerate every placement, brute-force the four gauge-fixed potentials, and compare with ParityLearner and a raw scan.

With no auxiliary index or cached summary, an adversary can answer absent until the last position queried in each arm and then answer accepted zero. Enumerating all pairs of arm-prefix lengths (up to relabeling) finds both decisions possible until inspection of all 2(L-1) other cross cells.

| L | Placements | Gauge assignments | Learner replays | Compatible | Rejected | Ambiguous prefixes / tested | Max other-cell reads | Cross size incl. candidate | Mismatches |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 16 | 64 | 16 | 7 | 9 | 15/16 | 6 | 7 | 0 |
| 8 | 64 | 256 | 64 | 15 | 49 | 63/64 | 14 | 15 | 0 |
| 16 | 256 | 1024 | 256 | 31 | 225 | 255/256 | 30 | 31 | 0 |

L=4 worst-case table (`.` = no accepted commitment): `...0 / .000 / .000 / 0000`. Candidate `[0, 0, 1]` rejected after 6 reads at (0,1), (0,2), (0,3), (1,0), (2,0), (3,0); consistent gauge assignments: `[]`.

L=8 worst-case table (`.` = no accepted commitment): `.......0 / .0000000 / .0000000 / .0000000 / .0000000 / .0000000 / .0000000 / 00000000`. Candidate `[0, 0, 1]` rejected after 14 reads at (0,1), (0,2), (0,3), (0,4), (0,5), (0,6), (0,7), (1,0), (2,0), (3,0), (4,0), (5,0), (6,0), (7,0); consistent gauge assignments: `[]`.

L=16 worst-case table (`.` = no accepted commitment): `...............0 / .000000000000000 / .000000000000000 / .000000000000000 / .000000000000000 / .000000000000000 / .000000000000000 / .000000000000000 / .000000000000000 / .000000000000000 / .000000000000000 / .000000000000000 / .000000000000000 / .000000000000000 / .000000000000000 / 0000000000000000`. Candidate `[0, 0, 1]` rejected after 30 reads at (0,1), (0,2), (0,3), (0,4), (0,5), (0,6), (0,7), (0,8), (0,9), (0,10), (0,11), (0,12), (0,13), (0,14), (0,15), (1,0), (2,0), (3,0), (4,0), (5,0), (6,0), (7,0), (8,0), (9,0), (10,0), (11,0), (12,0), (13,0), (14,0), (15,0); consistent gauge assignments: `[]`.

With the off-cross interior all accepted zeros, all non-target potentials can be gauged to zero. Both arms containing an accepted zero forces the proposed (0,0)=1 to contradict a cycle; if either arm is empty, the candidate can be consistent. The adversary leaves both outcomes possible until the last query of each arm. The proposed cell is known, so the scan reads 2L−2 *other* cells, covering the row/column union of 2L−1 cells including the candidate.

This is a conditional raw cell-query worst case, not a universal cost bound: indexed/cached parity/connectivity or the repository's parity union-find avoid such an obligatory cross scan. Unrestricted arrays have no cycle constraints. Moreover general parity consistency may need off-cross information; this is not a claim that the cross alone is sufficient for every raw input.

## Reproducibility and test execution

Run from the repository root:

```sh
python -m training.fractal.claims_verify --record-tests
```

Two independent Python processes; deep equality and SHA-256 of canonical JSON of every measurement field, including all mismatch records. Test logs are separate and not part of measurement equality.

- First SHA-256: `d5e1512b46f0b32e2800f230500f83627a16c32283bbf782b9190436629c430e`
- Second SHA-256: `d5e1512b46f0b32e2800f230500f83627a16c32283bbf782b9190436629c430e`
- All measurement fields equal: **True**.

The canonical digest uses sorted keys, compact JSON separators and UTF-8 encoding for the complete measurement object before adding `reproducibility` and `verification`; timings and test log text are not measurement results.

### new_tests_run_1

```sh
.venv/bin/python -m pytest -q tests/test_fractal_claims_verify.py tests/test_fractal_claims_verify_completability.py tests/test_fractal_claims_verify_rank.py tests/test_fractal_claims_verify_touch.py tests/test_fractal_claims_verify_transform.py
```

Exit code: **0**.

stdout:

```text
.....................                                                    [100%]
21 passed in 7.50s
```

stderr: (empty)

### new_tests_run_2

```sh
.venv/bin/python -m pytest -q tests/test_fractal_claims_verify.py tests/test_fractal_claims_verify_completability.py tests/test_fractal_claims_verify_rank.py tests/test_fractal_claims_verify_touch.py tests/test_fractal_claims_verify_transform.py
```

Exit code: **0**.

stdout:

```text
.....................                                                    [100%]
21 passed in 7.40s
```

stderr: (empty)

### all_fractal

```sh
.venv/bin/python -m pytest -q tests/test_fractal_claims_verify.py tests/test_fractal_claims_verify_completability.py tests/test_fractal_claims_verify_rank.py tests/test_fractal_claims_verify_touch.py tests/test_fractal_claims_verify_transform.py tests/test_fractal_contract.py tests/test_fractal_counting.py tests/test_fractal_discovery.py tests/test_fractal_exhaustive.py tests/test_fractal_parity.py tests/test_fractal_round2_depth.py tests/test_fractal_round2_learner.py tests/test_fractal_round2_pyramid.py tests/test_fractal_round2_sieve.py tests/test_fractal_round3_learner.py tests/test_fractal_round3_oracle.py tests/test_fractal_round3_partition.py tests/test_fractal_round3_replay.py tests/test_fractal_round4.py tests/test_fractal_round5_forgetting.py tests/test_fractal_round5_planner.py tests/test_fractal_round5_report.py tests/test_fractal_round5_tower.py tests/test_fractal_round6_part_a.py tests/test_fractal_round6_part_b.py tests/test_fractal_round6_part_c.py tests/test_fractal_round6_report.py tests/test_fractal_round7_codec.py tests/test_fractal_round7_part_a.py tests/test_fractal_round7_part_b.py tests/test_fractal_round7_part_c.py tests/test_fractal_round7_report.py tests/test_fractal_round8.py tests/test_fractal_round8_bounds.py tests/test_fractal_round9.py tests/test_fractal_round9_bounds.py tests/test_fractal_round9_codec.py tests/test_fractal_round9_search.py tests/test_fractal_spotchecks.py tests/test_fractal_stencils.py
```

Exit code: **0**.

stdout:

```text
................................................................ [ 29%]
.......................................................... [ 55%]
........................................................................ [ 88%]
..........................                                               [100%]
220 passed, 166 subtests passed in 143.11s (0:02:23)
```

stderr: (empty)

### full_suite

```sh
.venv/bin/python -m pytest -q tests
```

Exit code: **2**.

stdout:

```text

==================================== ERRORS ====================================
__________________ ERROR collecting tests/test_gate_split.py ___________________
tests/test_gate_split.py:10: in <module>
    FLOW = yaml.safe_load((ROOT / ".github" / "workflows" / "grow.yml").read_text())
                          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_local.py:548: in read_text
    return PathBase.read_text(self, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_abc.py:632: in read_text
    with self.open(mode='r', encoding=encoding, errors=errors, newline=newline) as f:
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_local.py:539: in open
    return io.open(self, mode, buffering, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
E   FileNotFoundError: [Errno 2] No such file or directory: '/workspace/HiveMIND0.2/.github/workflows/grow.yml'
_____________________ ERROR collecting tests/test_hours.py _____________________
tests/test_hours.py:16: in <module>
    FLOW = yaml.safe_load((ROOT / ".github" / "workflows" / "grow.yml").read_text())
                          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_local.py:548: in read_text
    return PathBase.read_text(self, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_abc.py:632: in read_text
    with self.open(mode='r', encoding=encoding, errors=errors, newline=newline) as f:
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_local.py:539: in open
    return io.open(self, mode, buffering, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
E   FileNotFoundError: [Errno 2] No such file or directory: '/workspace/HiveMIND0.2/.github/workflows/grow.yml'
________________ ERROR collecting tests/test_slice_deadline.py _________________
tests/test_slice_deadline.py:16: in <module>
    FLOW = yaml.safe_load((ROOT / ".github" / "workflows" / "grow.yml").read_text())
                          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_local.py:548: in read_text
    return PathBase.read_text(self, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_abc.py:632: in read_text
    with self.open(mode='r', encoding=encoding, errors=errors, newline=newline) as f:
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_local.py:539: in open
    return io.open(self, mode, buffering, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
E   FileNotFoundError: [Errno 2] No such file or directory: '/workspace/HiveMIND0.2/.github/workflows/grow.yml'
__________________ ERROR collecting tests/test_talk_saved.py ___________________
tests/test_talk_saved.py:12: in <module>
    CASES = json.loads((ROOT / "training/reports/retained-skills/work-order-cases.json").read_text())
                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_local.py:548: in read_text
    return PathBase.read_text(self, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_abc.py:632: in read_text
    with self.open(mode='r', encoding=encoding, errors=errors, newline=newline) as f:
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_local.py:539: in open
    return io.open(self, mode, buffering, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
E   FileNotFoundError: [Errno 2] No such file or directory: '/workspace/HiveMIND0.2/training/reports/retained-skills/work-order-cases.json'
=========================== short test summary info ============================
ERROR tests/test_gate_split.py - FileNotFoundError: [Errno 2] No such file or...
ERROR tests/test_hours.py - FileNotFoundError: [Errno 2] No such file or dire...
ERROR tests/test_slice_deadline.py - FileNotFoundError: [Errno 2] No such fil...
ERROR tests/test_talk_saved.py - FileNotFoundError: [Errno 2] No such file or...
!!!!!!!!!!!!!!!!!!! Interrupted: 4 errors during collection !!!!!!!!!!!!!!!!!!!!
4 errors in 4.31s
```

stderr: (empty)

A full-project pass is **not** claimed. The pinned base was also checked before the new test modules were added: collection fails on the same absent `grow.yml` workflow and `work-order-cases.json` fixture. They are not tracked at the requested base and were left untouched. The exact output above identifies the full-suite failures; the dedicated new and fractal suite results are recorded separately.

## Disclaimer

**Assumptions.** Use binary unrestricted arrays unless a separate restricted universe is explicitly labeled; GF(2) XOR/rank for plaquettes and graph incidence, ordinary rational (equivalently real) rank for integer block counts. P places each logical field bit back at its natural coordinate. The span-2 extension uses zero padding, equal block tilings are anchored at (0,0), and the raw query experiment assumes a promised row-XOR-column commitment model with no auxiliary index. Random inputs are seeded and the exact sample pools are reproducible; rank results do not exhaust all 2^(L²) arrays.

**Alternatives rejected and why.** Periodic boundaries or retaining the lag-one boundary for the span-2 map change the operator; the latter is explicitly disproved by recorded witnesses. Replacing the 512 full arrays by only the 32 D=0 arrays would change the deciding test, so the constrained model is a separate audit rather than a rescue of the literal claim. Calling p,q the numbers of block rows/columns gives a true but trivial dimension bound; using them as block cell dimensions matches the prior repository counting convention. The clarified substantive bound uses matrix dimensions and the original array’s defect count. Clipped edges are reported separately; arbitrary nonuniform cuts and overlapping windows are not equal-size partitions. Logical plaquette locality does not establish a bound on compressed-record mutation or real hardware latency. The raw cross-read lower bound does not apply to indexed commitments, or to unconstrained arrays.

**What could be wrong.** The intended object may include hidden constraints (e.g. fixed or zero D), a different serialization/shift convention, specific structured array families, an alternate definition of β, or a distinct meaning of partition. Finite enumerations prove the exact stated finite cases; code or convention errors are possible despite independent oracles, algebraic cross-checks and the cold-process repeat. The rank sample maxima are not by themselves universal maxima, and the conditional touch witness is not a general complexity theorem. The full-project test suite has separate pinned-base collection limitations.

**What evidence would change the verdict.** Provide a precise restriction on allowed full arrays and the ambient space for codimension, an explicit β definition and cycle equations, a different span-2 boundary rule, or changes to the intended count matrix/family. A restriction like D=0 already changes the completability result to zero mismatches in this audit. If instead p,q denote block-cell dimensions, a universal bound must account for the p=q=1 identity counterexamples. For raw correction complexity, specify the stored data structure and allowed operations. New evidence should be checked by another exact enumeration rather than by tuning the test to a desired result.
