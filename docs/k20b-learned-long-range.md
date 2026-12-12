# K20b | Learned lagged attention over 512 bytes

## Claim and scope

Test whether one additional causal attention head lets the binary trainer learn features that lower held-out English loss by at least 0.030 bits per byte (bpb) at fixed exposure. A useful distant read must depend on the **learned arrangement of switches**. Shorter-context accuracy, synthetic recall and timing are never substitutes for compression. This is a CPU research comparison, with one local pilot and a separate, unopened 32-pair screen. It cannot promote a checkpoint into the locked standalone runtime.

Base 1e560f97c594e63ebd93582db350ea897ac914d1. The control is its untreated Tiny with learned byte embeddings, tied classifier, pre-norm residual blocks, causal RoPE attention and GELU MLP. Both arms use the same BiVote, checked clocks, loss and data. The only treatment is the head below. No retrieval corpus, persistent bank, suffix test, vocabulary-level adjustment, auxiliary target, replay, GPU or cross-row state.

## Exact forward and learning rule

Use four layers, width d = 128 and four ordinary heads for the paired experiment. Check 12 layers, d = 768 and 12 ordinary heads separately. Let h = d/2. Apply non-affine LayerNorm (population variance, epsilon 1e-5) to each row of the trainable embedding, yielding z[b]. A single new d by d matrix W has the usual row form Wᵢⱼ = αᵢ Bᵢⱼ + βᵢ, B in {0,1}. Split W z[b] into an h-vector a[b] and an h-vector g[b]. The signed value v[b] is tanh(g[b]) times the elementwise mean of the two halves of z[b]. Compute the 256 rows once per forward with gradients. These are learned features of individual bytes.

Split a into four equal bands. For query t concatenate band j of a[x[t−j]] for j = 0,1,2,3 in that order, using zeros before the row starts. Divide by max(L2 norm, 1e−12) to get q[t]. Slot zero has zero key and value. Slot s ≥ 1 has key q[s−1] and value v[x[s]]. For every t, softmax 18 q[t]·key[s] over 0 ≤ s ≤ t. The read r[t] is the probability-weighted sum of slot values. Immediately **before the last complete block**, add 3 times the concatenation of r[t] with itself to the residual. Run that block, final norm and tied head unchanged. The fixed scale is inside the network. Each value component can be positive, negative or zero. Nothing selects a byte to reward.

This is a shifted content attention operation. A source ending at u = s−1 supplies features of an already observed byte s. Query 511 can compare with query zero, covering separations 1 through 511. The oldest non-null value then has age 510. There is no new angle, periodic distance code, position modulo, lag floor or dependence on later bytes. The four bands select channels, without a circular time shift. Stock RoPE is unchanged. Repeated contexts can have equal addresses by design. Attention has O(T²h) arithmetic and O(Th) incremental state for T ≤ 512.

The base remains reachable with all gate rows B and β zero, even with the read enabled. Changing one gate bit can then change the result with all original parameters fixed. With a fixed backbone this adds a family of history-dependent maps that includes the original map. The construction makes no claim about what a fully retrained transformer could approximate. Count new switches separately from the downstream matrices that consume the read.

| Geometry | Base switches | New | Final block plus new | Share of treated graph |
|---|---:|---:|---:|---:|
| 4 × 128 | 786,432 | 16,384 | 212,992 | 26.53% |
| 12 × 768 | 84,934,656 | 589,824 | 7,667,712 | 8.97% |

For softmax weight p and incoming read adjoint u, the value adjoint is p u and the score adjoint is p u·(v−r). Differentiate through the shifted key, query normalization, tanh and W. Stock detached margin gating weights token CE by 0.05 + 0.95 clip((5−margin)/3,0,1). Use the mean over all 1,024 targets. Apply the same raw row gradients, NS-3 orthogonalized vote, row RMS normalization, ±3 clipping, compensated leaky evidence, stochastic rounding, threshold ±64, reset ±32 and per-matrix governor to W and the body. Use the first 256 ticks of the original 768-tick anneal, done = i/768 from zero. No accelerated decay. Shared AdamW uses 0.001, betas (0.9,0.95) and decay 0.01. Row parameters use 0.015 times initial α, betas (0.9,0.99), zero decay and stock clamps. Use fast_sync and fast_ns3 in both arms.

Global step, flips and the synchronous dense Adam step are checked as uint64 before mutation and serialized as three little-endian u64 values. All parameters must receive gradients. Bias corrections use integer time and become exactly one in binary64 before 8192 for these betas. The bounded evidence score remains in [−127,127]. It never serves as a clock. Common initial weights, bits, row parameters, evidence and rounding stream are matched. The new matrix is last and has a separate vote stream seeded by seed XOR 0xA5A5A5A5. Check common RNG equality at the end. Validate exact replay across the FP32 precision cliff and above 2⁶³ and refusal at exhaustion.

## Corpus, exposure and decision unit

Offline input is the 4,251,829-byte NLTK Gutenberg ZIP at revision 550b6625bcef1f2abff2ff770a5a0d272c9c6b2a, SHA-256 2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611. Read raw archived bytes with no normalization. A is Austen's Emma, B is Austen's Persuasion, C is Carroll's Alice. Keep C entirely out of training. Reserve the first 393,217 bytes per training book for the K20 stream. Use its first 128 sequential updates per book, A then B without resetting. Each update uses two rows of 513 bytes, stride 512, so every target is fresh. Total exposure is 262,144 targets. The shorter horizon keeps the wider comparison within a bounded CPU budget. It tests early learning.

| Book | Screen bytes [start,end) | Pilot bytes [start,end) |
|---|---|---|
| A and B separately | [408005,457253) | [457253,465461) |
| C | [32768,82016) | [82016,90224) |

Reject any repeated 128-byte run within or between evaluation regions or shared with either reserved training stream. Reset context at every disjoint 513-byte evaluation row. Predict bytes 257 through 512, zero-based, from inputs ending at indices 256 through 511. Use unweighted double-precision cross-entropy divided by ln 2, equal row weights and no updates. The local pilot uses seed 977 and 16 rows per book. The screen uses 96 rows per book and 32 seeds 22001 + 10i for i = 0…31. Conditional inference is across seeds on this fixed panel, never across bytes or assumed independent authors.

The **sole primary** is the paired control minus treatment bpb over B and C together after B. Each contributes half of 8,192 pilot targets or 49,152 screen targets. Positive is better. Score A after A and after B. Let P = treatment minus control on final A. Let F = P minus the same contrast immediately after A. Always check both the final penalty and excess forgetting, even if P is negative.

For each screen contrast use separate one-sided 95% paired t bounds, sample SD with 31 df, mean ± 1.695518782545865 SD/√32. PASS requires primary lower ≥ +0.030, both guard uppers ≤ +0.020, cost and validity checks satisfied and attribution supported. KILL for primary upper < +0.030. There is no gap between effect thresholds. A confidence interval that crosses the one line satisfies neither bound. It forces STOP (DROP_BOUND_CROSSES), without claiming an upper-bound kill or allowing an extension. Guard, cost and attribution failures also stop advancement. Invalid, missing, duplicated, mismatched or nonfinite evidence fails closed. Only PASS advances. No interim looks, extra seeds, metric substitution or pilot pooling. At hypothetical paired SD 0.019 the half-width is 0.00570 bpb. One seed cannot estimate that SD.

## Attribution and falsification

After all training and timing, cache the output of the first three unchanged blocks for one row pair at a time, require exact intact scores and discard the prefix before the next pair. For the interventions, hold the trained backbone, embeddings, row parameters and inputs fixed. Re-score the primary panel under the following interventions.

1. Bypass the new read. Separately keep the head and restrict only its softmax to slots with t−s < 128. This also drops the null at t ≥ 128. All ordinary heads still see the full prefix. Let D be near-only loss minus intact loss.
2. Restore only the new matrix's initial bits. Repeat full and near scoring. Repeat with the trained bits rotated one column within each row, preserving each row's exact density. Compute D for each intervention. Require positive intact D, positive intact D minus each altered D, and positive penalties from bypass, reset and rotation.
3. To remove renormalization as an explanation, reverse only the values assigned to slots 1…t−128, keeping the same key scores, null slot, nearby values and probability mass. Require positive shuffle cost and positive trained minus reset shuffle cost. A test checks identity permutation against the original read. Restore the original state and require exact rescoring.

Use positive one-sided lower bounds on every listed diagnostic contrast for a screen attribution claim. They can veto interpretation, never rescue the primary. Separately isolate far-source adjoints at query 511, and compare integer evidence and actual flips with and without distant slots under common randomness. Record the per-matrix count of gradient entries changing by over 1e−10 on the first training row pair after training. These interventions test necessity and interaction on the fitted model. They cannot assign every bit of gain exclusively to the new head or rule out coadaptation.

## Execution and compatibility

Run fresh single-threaded Linux CPU-only workers simultaneously on two distinct physical cores from affinity and sysfs, preferring distinct L2s. Alternate starting assignment across seeds. Cross over every 32 updates and halfway through the forward probe. Both peers finish timing before either migrates. Use a sequenced socket barrier before each step and each forward, outside the measured interval. Charge all 256 complete loss/backward/update/install calls, including the first. After training warm ten forwards per placement and time 48 per placement at 1 × 512. Check outputs outside timing. The parent alone polls memory and swap every 50 ms, moving to spare cores when available. Sum parent and both worker kernel RSS watermarks through teardown conservatively. Require <10,000,000,000 B and zero observed swap. A lost peer, timeout, malformed receipt or budget breach aborts.

Gate both the ratio of arithmetic mean step times and the mean of matched step ratios at ≤1.08. Report the ratio of medians separately, without trimming. Forward timing is diagnostic. Pool all registered steps for the screen. Require positive pilot gain and both mean cost limits for eligibility. Estimate the 32-pair cost from measured pilot CPU and wall, adding five times both arms' evaluation CPU for the sixfold panel expansion, padding 25% and adding 60 seconds per budget. Screen ceilings are 5,400 CPU seconds and 4,200 wall seconds.

Check full scale on training bytes only, seed 901, eight 2 × 512 updates with crossover every two, plus 12 single-row forwards after two warmups per placement. Require real address and value gradients and changed bits. Export all 49 MSB-first projections. Build a private copy of the pinned Engine B scalar reader with the same head before block 12. Check 16-plane serving against the dense trained graph, maximum logit error ≤0.05, bpb gap ≤0.0005, exact full versus mixed cached logits through offset 511 after cache poisoning and reset, and native RSS <2 GB.

The deployed v1 ABI, untreated 48 matrices, P3b base, frozen online bits and eight-window last-block scale-only updates stay untouched. The 49th packed matrix and its scales belong to a separate experimental snapshot. The research trainer must never write it as a v1 overlay. Any deployment needs a separately qualified versioned base, repacking, admission and parity checks. The research probe does not certify product recovery, replay, latency or platform release gates.

## Reproduce the preflight locally

Run from a clean checkout with Linux, g++ 14, Python 3.13, CPU torch 2.15.0, NumPy 2.5.5, pytest and orjson 3.13.0. The corpus is the only download for the experiment after dependencies are installed. The recorded JSON can also be verified offline without the corpus. The first two benchmark workers need two separate physical cores. Allow up to 10 decimal GB of free memory for the full training probe.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
R=$(mktemp -d)
export K13_ARCHIVE="$R/gutenberg.zip"
curl -fL -o "$K13_ARCHIVE" https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/gutenberg.zip
make -C bench/cpu standalone check selftest check-engine check-device
python -m pytest -q -rs bench/cpu/test_standalone.py bench/cpu/test_persistence.py tests/test_update_store.py tests/test_simd_update.py bench/cpu/test_device_plan.py
python -m pytest -q -rs training/experiments/k20b
M=training.experiments.k20b.run
python -m "$M" verify results/k20b-learned-long-range
python -m "$M" plan "$R/local"
python -m "$M" scale "$R/local"
python -m "$M" pilot "$R/local"
python -m "$M" verify "$R/local"
```

The standalone integration test requires an independently authenticated P3B directory. Never substitute the experimental export for that fixture. The separate screen stage requires its own explicit invocation after review. It refuses a partial prior run, a different plan or failed admission. The verification stage for a screen demands the original 32 seed receipts, checks admission again and charges the enclosing process and child clocks across the run. No command above starts it.
