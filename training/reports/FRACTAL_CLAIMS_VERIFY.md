# Fractal claims verification

Base: `codex/fractal-round9` at `51e865867e298e5abb88cff2ec5a156ebee6df8c`. Branch: `codex/fractal-claims-verify`.

Fixed-D follow-up built on prior claims-verification commit `e6f13b395d060785689d5c625c7cac334c2b8807`.

Independent offline claims audit; no generation-path wiring, codec changes, approximations, or learned judges. Results are exact computations for the specified inputs and interpretations. A mathematically false claim is reported as FAIL even when the tests validating the audit itself pass.

| Check | Verdict | Evidence |
| --- | --- | --- |
| 1. Order + addition | PASS | 0 contradictions; exhaustive basis; P⁴E₁₁=P⁸E₁₁=E₁₁ at L=4 |
| 2. P² | PASS under zero-padding | 0 mismatches |
| 3. Completability (unrestricted control) | FAIL unrestricted | 14,384 of 19,683 mismatch cases |
| 3. Fixed-D follow-up | PASS shifted cycles and image β₁; FAIL fiber β₁ | 0/314,928 cycle mismatches; 162,464/162,480 fiber-codim mismatches; 0/8,192 image-codim mismatches |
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

## 3. Deciding test — FAIL for all 512 full arrays (unrestricted control)

The fixed-D follow-up below is the clarified intended setting. The earlier unrestricted control is retained unchanged as evidence of why that restriction is necessary.

**Universe:** All 512 unrestricted binary 3x3 arrays; no condition on D. For every observation mask (512 subsets) and every assignment of its observed bits, the program visited every one of the 512 full arrays, checking `(full & observation_mask) == observed_one_mask`. This is 19,683 partial configurations and **10,077,696** matching comparisons, not a sampling run.

For each actual nonempty solution set, translate by one completion, calculate the GF(2) rank of all translated arrays, and check cardinality equals 2^rank; this proves that the set equals its affine span. Assess codimension in the nine-dimensional raw array space. Independently rank the observed-edge incidence vectors in GF(2)^6 and enumerate all nonempty observed edge subsets of even degree at every vertex (all cycle-space elements, including six-cycles, not just observed 2×2 squares). Compare actual existence with even XOR around each of these subsets. Incidence rank r=6−c is also cross-checked by connected components c, including all isolated vertices. The original unrestricted brief did not separately define β; here we tested the concrete rank claim. If β denotes the component count, β−1 would be the dimension of the nonempty solution space *within* the additive model, not its codimension.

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

The distinction is structural: if D is unconstrained, arbitrary values are legal. When D is fixed, subtracting a particular solution gives a translate of the D=0 space. Cycle constraints have offsets, not necessarily zero raw parity. The following fixed-D audit tests every translate explicitly.

### Fixed-D follow-up — all 16 cosets

**Result:** shifted cycle consistency and affinity pass; the cycle-rank claim is true for the codimension of the observed-value image in the ambient edge-label space, not for the codimension of a completion fiber inside the coset. The two interpretations are checked independently below.

#### Universe, boundary representatives, and enumeration scope

Model: For each of the 16 fixed four-bit interior D fields, its 32-array affine coset. 4 bits: D(1,1), D(1,2), D(2,1), D(2,2), in that order, LSB first. Each D has five independent boundary bits (5 bits: X00, two row-0 XOR differences, two column-0 XOR differences); the zero-boundary reconstruction B_D is used as a canonical base. For any boundary representative B with that D, the completion universe is B⊕F where F is the 32-member flat (row-XOR-column) space. The boundary choice names a base, not an additional constraint on completions. Fixing D and the completion's boundary simultaneously would give one array.

For each defect field, scan all 512 grids for the specified D: 8,192 membership checks. There are 512 total coset members across all 16 distinct cosets. Independently reconstruct all 512 (D,boundary) combinations, check the round trip, and compare the complete B⊕F list to the brute-force coset (16,384 XOR-member checks). Base/coset discrepancies: 0.

For every D and every one of the 3⁹ partial configurations, scan *all* 32 members of the fixed-D coset, with no early exit. This is **314,928 distinct (D,partial) cases** and **10,077,696 brute-force coset-member comparisons**.

**Every boundary choice.** Each of 512 bases equals its canonical base XOR a verified flat shift. Its entire translated 32-member coset is compared to brute force. All flat shifts and partial cases are enumerated once with equality of translated fibers and cycle predicates; every individual cycle parity offset is also checked. The remaining representative-case pairs are covered by this exact relabeling, not additional full-array scans.

Directly checked 629,856 pairs of flat shifts and partial configurations (translate the entire relative fiber, including empty fibers, and check the cycle predicate). Relabeling mismatches: 0; flat-shift permutation mismatches: 0; explicit cycle-offset parity checks for flat shifts: 10,752, mismatches 0. This covers **10,077,696** (D,boundary,partial) cases, without pretending that the duplicate cosets were separately brute-scanned.

#### Which codimension?

For an observation mask M with m observed cells (edges), let r be the GF(2) rank of the bipartite row-column incidence matrix on all six vertices (including isolated vertices). The graph cycle rank is β₁=m−r=m−6+c, where c is its component count. This is also the number of independent affine constraints on observed labels. Enumerate every nonempty Eulerian edge subset (the full cycle space, not just 4-cycles). Given observed labels y, form z=y⊕(B|M); require XOR(z) on each cycle to be zero. Equivalently, raw observed XOR on a cycle must equal the base array XOR on that cycle. The RHS is invariant under a flat shift.

There are two different spaces:

- **Completion fiber:** a nonempty preimage of y inside the 5-dimensional fixed-D coset.   Its affine dimension is 5−r, so its codimension is **r**, not β₁; it has 2^(5−r) members.   Even using all six potential bits with their one-bit gauge redundancy leaves the codimension r.
- **Observed-label image:** the set of all y attained by the coset in GF(2)^m. Its dimension   is r and its codimension in the full m-dimensional edge-label space is **β₁=m−r**.   If a single completion fiber is projected into this image, it projects to a point, whose   codimension *within* the image is r, not β₁.

Compute both by brute-force solution sets and projected label sets, not just these dimension formulas. Translate each nonempty set by one of its points, rank its translated vectors, and verify size equals 2^rank. Image comparisons are counted per (D,observation pattern) because the image does not depend on the particular observed assignment.

| Measured check | Distinct cases tested | Mismatches | Verdict |
| --- | --- | --- | --- |
| Completion iff shifted cycles agree | 314,928 | 0 | PASS |
| Nonempty completion set affine | 162,480 | 0 | PASS |
| Completion count formula (incl. empty) | 314,928 | 0 | PASS |
| Exact completion sets vs translated flat fibers | 314,928 | 0 | PASS |
| Completion fiber codim = incidence rank r | 162,480 | 0 | PASS |
| Completion fiber codim = cycle rank β₁ (literal assertion) | 162,480 | 162,464 | FAIL |
| Observation image affine | 8,192 | 0 | PASS |
| Observation image dimension = incidence rank r | 8,192 | 0 | PASS |
| Observation image codim = β₁ (image interpretation) | 8,192 | 0 | PASS |
| Exact observed-label images vs translated flat image | 8,192 | 0 | PASS |

**162,480** cases were completable and 152,448 noncompletable; all 162,480 nonempty sets were affine. Fiber-codim versus cycle-rank violations occur in 8,176 distinct (D,observation pattern) combinations, with no violation on the empty observation pattern. Empty solution sets are not affine spaces and are not scored as codimension cases. The original expected zero is achieved for shifted completability equivalence and for observed-image codimension, but not for the literal fiber-codim assertion.

For comparison only, testing unshifted raw parity instead would yield 91,584 errors (45,792 false positives and 45,792 false negatives). This is not the fixed-D cycle rule.

#### Per defect field

D masks are decimal using the four-bit LSB-first encoding above. Each row uses all 32 boundary representatives and the same 19,683 distinct partial configurations; images use all 512 patterns.

| D mask | Zero-boundary base | Members | Partial cases | Completable | Noncompletable | Shifted-cycle mismatches | Affine mismatches | Fiber r mismatches | Fiber β₁ mismatches | Image β₁ mismatches | Raw unshifted-cycle errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 000 / 000 / 000 | 32 | 19683 | 10155 | 9528 | 0 | 0 | 0 | 10154 | 0 | 0 |
| 1 | 000 / 011 / 011 | 32 | 19683 | 10155 | 9528 | 0 | 0 | 0 | 10154 | 0 | 5376 |
| 2 | 000 / 001 / 001 | 32 | 19683 | 10155 | 9528 | 0 | 0 | 0 | 10154 | 0 | 5376 |
| 3 | 000 / 010 / 010 | 32 | 19683 | 10155 | 9528 | 0 | 0 | 0 | 10154 | 0 | 5376 |
| 4 | 000 / 000 / 011 | 32 | 19683 | 10155 | 9528 | 0 | 0 | 0 | 10154 | 0 | 5376 |
| 5 | 000 / 011 / 000 | 32 | 19683 | 10155 | 9528 | 0 | 0 | 0 | 10154 | 0 | 5376 |
| 6 | 000 / 001 / 010 | 32 | 19683 | 10155 | 9528 | 0 | 0 | 0 | 10154 | 0 | 7200 |
| 7 | 000 / 010 / 001 | 32 | 19683 | 10155 | 9528 | 0 | 0 | 0 | 10154 | 0 | 7200 |
| 8 | 000 / 000 / 001 | 32 | 19683 | 10155 | 9528 | 0 | 0 | 0 | 10154 | 0 | 5376 |
| 9 | 000 / 011 / 010 | 32 | 19683 | 10155 | 9528 | 0 | 0 | 0 | 10154 | 0 | 7200 |
| 10 | 000 / 001 / 000 | 32 | 19683 | 10155 | 9528 | 0 | 0 | 0 | 10154 | 0 | 5376 |
| 11 | 000 / 010 / 011 | 32 | 19683 | 10155 | 9528 | 0 | 0 | 0 | 10154 | 0 | 7200 |
| 12 | 000 / 000 / 010 | 32 | 19683 | 10155 | 9528 | 0 | 0 | 0 | 10154 | 0 | 5376 |
| 13 | 000 / 011 / 001 | 32 | 19683 | 10155 | 9528 | 0 | 0 | 0 | 10154 | 0 | 7200 |
| 14 | 000 / 001 / 011 | 32 | 19683 | 10155 | 9528 | 0 | 0 | 0 | 10154 | 0 | 7200 |
| 15 | 000 / 010 / 000 | 32 | 19683 | 10155 | 9528 | 0 | 0 | 0 | 10154 | 0 | 5376 |

#### Boundary-expanded counts (exact verified relabeling, not additional scans)

| Quantity | Representative-expanded count |
| --- | --- |
| completable | 5,199,360 |
| completion affine mismatches | 0 |
| completion fiber beta1 mismatches | 5,198,848 |
| completion fiber incidence rank mismatches | 0 |
| noncompletable | 4,878,336 |
| observation image beta1 mismatches | 0 |
| observation image pattern cases | 262,144 |
| shifted cycle mismatches | 0 |
| total | 10,077,696 |
| unshifted cycle mismatches | 2,930,688 |

#### Smallest fiber-codim counterexample

D mask 0, D=00 / 00. Canonical zero-boundary base B=000 / 000 / 000 (mask 0).

Observed partial y=`0?? / ??? / ???` (observation mask 1, observed-one mask 0); relative y⊕B=`0?? / ??? / ???` (observed-one mask 0). `?` denotes an unobserved cell.

m=1, r=1, β₁=0. Cycle masks `[]`, raw parities `[]`, base parities `[]`, relative parities `[]`. The 16 brute-force completions are listed in full below.

| Full-array mask | Complete array (row strings) |
| --- | --- |
| 0 | 000 / 000 / 000 |
| 56 | 000 / 111 / 000 |
| 78 | 011 / 100 / 100 |
| 118 | 011 / 011 / 100 |
| 146 | 010 / 010 / 010 |
| 170 | 010 / 101 / 010 |
| 220 | 001 / 110 / 110 |
| 228 | 001 / 001 / 110 |
| 284 | 001 / 110 / 001 |
| 292 | 001 / 001 / 001 |
| 338 | 010 / 010 / 101 |
| 362 | 010 / 101 / 101 |
| 398 | 011 / 100 / 011 |
| 438 | 011 / 011 / 011 |
| 448 | 000 / 000 / 111 |
| 504 | 000 / 111 / 111 |

Actual completion dimension 4, actual fiber codimension **1** in dimension 5 versus claimed β₁=**0**. The observed image has dimension 1, codimension 0 in GF(2)^1, agreeing with β₁. Its observed-one masks are `[0, 1]`. Relative completion masks are `[0, 56, 78, 118, 146, 170, 220, 228, 284, 292, 338, 362, 398, 438, 448, 504]`.

#### Cyclic fiber-codim counterexample

D mask 0, D=00 / 00. Canonical zero-boundary base B=000 / 000 / 000 (mask 0).

Observed partial y=`00? / 00? / ???` (observation mask 27, observed-one mask 0); relative y⊕B=`00? / 00? / ???` (observed-one mask 0). `?` denotes an unobserved cell.

m=4, r=3, β₁=1. Cycle masks `[27]`, raw parities `[0]`, base parities `[0]`, relative parities `[0]`. The 4 brute-force completions are listed in full below.

| Full-array mask | Complete array (row strings) |
| --- | --- |
| 0 | 000 / 000 / 000 |
| 228 | 001 / 001 / 110 |
| 292 | 001 / 001 / 001 |
| 448 | 000 / 000 / 111 |

Actual completion dimension 2, actual fiber codimension **3** in dimension 5 versus claimed β₁=**1**. The observed image has dimension 3, codimension 1 in GF(2)^4, agreeing with β₁. Its observed-one masks are `[0, 3, 9, 10, 17, 18, 24, 27]`. Relative completion masks are `[0, 228, 292, 448]`.

#### Nonzero-D shifted-cycle witness and counterexample

D mask 1, D=10 / 00. Canonical zero-boundary base B=000 / 011 / 011 (mask 432).

Observed partial y=`10? / 00? / ???` (observation mask 27, observed-one mask 1); relative y⊕B=`10? / 01? / ???` (observed-one mask 17). `?` denotes an unobserved cell.

m=4, r=3, β₁=1. Cycle masks `[27]`, raw parities `[1]`, base parities `[1]`, relative parities `[0]`. The 4 brute-force completions are listed in full below.

| Full-array mask | Complete array (row strings) |
| --- | --- |
| 1 | 100 / 000 / 000 |
| 229 | 101 / 001 / 110 |
| 293 | 101 / 001 / 001 |
| 449 | 100 / 000 / 111 |

Actual completion dimension 2, actual fiber codimension **3** in dimension 5 versus claimed β₁=**1**. The observed image has dimension 3, codimension 1 in GF(2)^4, agreeing with β₁. Its observed-one masks are `[1, 2, 8, 11, 16, 19, 25, 26]`. Relative completion masks are `[113, 149, 341, 433]`.

#### Complete machine-readable evidence

The JSON `checks.3_completability.fixed_d` records the complete coset, ordered boundary bases and counts for each D, plus exact counterexamples, all unexpected corrected-characterization discrepancies (0), and a lossless ledger of 511 observation masks with fiber or raw-cycle mismatches. Grouped by observation mask. Let I be relative_completable_observed_one_masks (all = all submasks of observation_mask). For each listed fiber_beta1_mismatch_D_masks entry, all and only mismatching observed-one masks are v XOR (per_D canonical_base_mask & observation_mask) for v in I. For each unshifted_cycle_mismatch_D_masks entry, the exact mismatching observed-one masks are the symmetric difference between I and that translated set. This ledger was decoded and compared with the individually encountered brute-force mismatch lists for every D and mask. Complete solution sets can be recovered from per_D full_coset_masks by filtering x & observation_mask == observed_one_mask.

Ledger decoding mismatches: 0. Therefore the result is not merely a count or a sample of counterexamples; every failing assignment and its entire completion set can be reconstructed from actual enumerated data. **Correct fixed-D characterization:** shifted cycle consistency iff completable; every nonempty fiber affine of codimension r; observed-label image affine of codimension β₁ in its edge-label ambient space.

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

- First SHA-256: `bde7b072038de311c3780fb3f31ef8347eb5771b6c61a6673113efc2f97ac3d7`
- Second SHA-256: `bde7b072038de311c3780fb3f31ef8347eb5771b6c61a6673113efc2f97ac3d7`
- All measurement fields equal: **True**.

The canonical digest uses sorted keys, compact JSON separators and UTF-8 encoding for the complete measurement object before adding `reproducibility` and `verification`; timings and test log text are not measurement results.

### new_tests_run_1

```sh
.venv/bin/python -m pytest -q tests/test_fractal_claims_verify.py tests/test_fractal_claims_verify_completability.py tests/test_fractal_claims_verify_rank.py tests/test_fractal_claims_verify_touch.py tests/test_fractal_claims_verify_transform.py
```

Exit code: **0**.

stdout:

```text
.........................                                                [100%]
25 passed in 9.32s
```

stderr: (empty)

### new_tests_run_2

```sh
.venv/bin/python -m pytest -q tests/test_fractal_claims_verify.py tests/test_fractal_claims_verify_completability.py tests/test_fractal_claims_verify_rank.py tests/test_fractal_claims_verify_touch.py tests/test_fractal_claims_verify_transform.py
```

Exit code: **0**.

stdout:

```text
.........................                                                [100%]
25 passed in 9.09s
```

stderr: (empty)

### all_fractal

```sh
.venv/bin/python -m pytest -q tests/test_fractal_claims_verify.py tests/test_fractal_claims_verify_completability.py tests/test_fractal_claims_verify_rank.py tests/test_fractal_claims_verify_touch.py tests/test_fractal_claims_verify_transform.py tests/test_fractal_contract.py tests/test_fractal_counting.py tests/test_fractal_discovery.py tests/test_fractal_exhaustive.py tests/test_fractal_parity.py tests/test_fractal_round2_depth.py tests/test_fractal_round2_learner.py tests/test_fractal_round2_pyramid.py tests/test_fractal_round2_sieve.py tests/test_fractal_round3_learner.py tests/test_fractal_round3_oracle.py tests/test_fractal_round3_partition.py tests/test_fractal_round3_replay.py tests/test_fractal_round4.py tests/test_fractal_round5_forgetting.py tests/test_fractal_round5_planner.py tests/test_fractal_round5_report.py tests/test_fractal_round5_tower.py tests/test_fractal_round6_part_a.py tests/test_fractal_round6_part_b.py tests/test_fractal_round6_part_c.py tests/test_fractal_round6_report.py tests/test_fractal_round7_codec.py tests/test_fractal_round7_part_a.py tests/test_fractal_round7_part_b.py tests/test_fractal_round7_part_c.py tests/test_fractal_round7_report.py tests/test_fractal_round8.py tests/test_fractal_round8_bounds.py tests/test_fractal_round9.py tests/test_fractal_round9_bounds.py tests/test_fractal_round9_codec.py tests/test_fractal_round9_search.py tests/test_fractal_spotchecks.py tests/test_fractal_stencils.py
```

Exit code: **0**.

stdout:

```text
................................................................ [ 28%]
............................. [ 41%]
............................. [ 54%]
........................................................................ [ 86%]
..............................                                           [100%]
224 passed, 166 subtests passed in 143.00s (0:02:22)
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
4 errors in 4.00s
```

stderr: (empty)

A full-project pass is **not** claimed. The pinned base was also checked before the new test modules were added: collection fails on the same absent `grow.yml` workflow and `work-order-cases.json` fixture. They are not tracked at the requested base and were left untouched. The exact output above identifies the full-suite failures; the dedicated new and fractal suite results are recorded separately.

## Disclaimer

**Assumptions.** Use binary unrestricted arrays unless a separate restricted universe is explicitly labeled. Fixed-D means the interior field is fixed while the boundary is free; each of the 32 boundary choices is a representative of the same five-dimensional coset. In the graph audit, cycle rank β₁ means m−r for m observed edges and GF(2) incidence rank r (all six vertices, including isolates). Fiber codimension is measured in the five-dimensional coset, and image codimension in the m-dimensional edge-label space. GF(2) XOR/rank for plaquettes and graph incidence, ordinary rational (equivalently real) rank for integer block counts. P places each logical field bit back at its natural coordinate. The span-2 extension uses zero padding, equal block tilings are anchored at (0,0), and the raw query experiment assumes a promised row-XOR-column commitment model with no auxiliary index. Random inputs are seeded and the exact sample pools are reproducible; rank results do not exhaust all 2^(L²) arrays.

**Alternatives rejected and why.** Periodic boundaries or retaining the lag-one boundary for the span-2 map change the operator; the latter is explicitly disproved by recorded witnesses. Replacing the 512 full arrays by only the 32 D=0 arrays would change the deciding test, so the constrained model is a separate audit rather than a rescue of the literal claim. The follow-up fixes D but does not freeze the boundary as a second constraint (that would specify a unique array rather than a coset). We do not identify the codimension of a nonempty completion fiber with the codimension of the observed-label image: the enumeration distinguishes r from β₁=m−r. Unshifted cycle parity is not the correct predicate for nonzero D. Calling p,q the numbers of block rows/columns gives a true but trivial dimension bound; using them as block cell dimensions matches the prior repository counting convention. The clarified substantive bound uses matrix dimensions and the original array’s defect count. Clipped edges are reported separately; arbitrary nonuniform cuts and overlapping windows are not equal-size partitions. Logical plaquette locality does not establish a bound on compressed-record mutation or real hardware latency. The raw cross-read lower bound does not apply to indexed commitments, or to unconstrained arrays.

**What could be wrong.** The follow-up clarifies fixed D; other potential constraints (e.g. a prescribed boundary in addition to D), a different serialization/shift convention, specific structured array families, a different meaning of codimension/β, or a distinct meaning of partition. Finite enumerations prove the exact stated finite cases; code or convention errors are possible despite independent oracles, algebraic cross-checks and the cold-process repeat. The rank sample maxima are not by themselves universal maxima, and the conditional touch witness is not a general complexity theorem. The full-project test suite has separate pinned-base collection limitations.

**What evidence would change the verdict.** The fixed-D clarification changes the cycle-consistency verdict to a pass, but the fiber codimension is incidence rank r. If the intended β₁ claim concerns the codimension of the image in the full observed-edge label space, it passes; if it concerns the set of completions inside the coset, explicit counterexamples remain. Further restrictions on allowed arrays, different cycle equations/ambient spaces, a different span-2 boundary rule, or changes to the intended count matrix/family would define different checks. If instead p,q denote block-cell dimensions, a universal bound must account for the p=q=1 identity counterexamples. For raw correction complexity, specify the stored data structure and allowed operations. New evidence should be checked by another exact enumeration rather than by tuning the test to a desired result.
