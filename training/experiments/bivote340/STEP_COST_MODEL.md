# BiVote 340M: static single-step cost model

Source of truth: [experiment/bivote-340m-pilot @ bc89aae58764f1ee239990a80ca7501332413ce2](https://github.com/Arnav123-s/HiveMIND0.2/tree/bc89aae58764f1ee239990a80ca7501332413ce2). Scope: ordinary post-warmup step, single T4, one rank. No training, GPU commands, or model imports executed. This is static accounting, not a benchmark. Owner reports ~11.0 s (the pinned README reports an earlier 11.4 s pilot).

## 1. Parameters and execution

[run.py:24–34,140–170](https://github.com/Arnav123-s/HiveMIND0.2/blob/bc89aae58764f1ee239990a80ca7501332413ce2/training/experiments/bivote340/run.py#L140-L170) pins FP32, fast_sync=False, fast_ns3=False, and runs 12 **separate** one-sequence forward/backwards, each loss /12, followed by one updater. T=1024, d=1536, heads=24, head width k=64, vocabulary V=256, L=12 blocks. Deterministic algorithms on (run.py:482). [train.py:60–151](https://github.com/Arnav123-s/HiveMIND0.2/blob/bc89aae58764f1ee239990a80ca7501332413ce2/training/experiments/train.py#L60-L151): dense, bias-free QLinear; tied embedding; rotary; no activation quantization, no autocast. Binary storage is uint8 bits and int8 counters; installed weights, gradients, NS, alpha/beta, Adam moments are FP32. Packed bits only for serialization.

| Per-block matrix | Stored (out,in) | Elements each | Count | Total elements |
|---|---:|---:|---:|---:|
| qkv | 4608 × 1536 | 7,077,888 | 12 | 84,934,656 |
| proj | 1536 × 1536 | 2,359,296 | 12 | 28,311,552 |
| fc1 | 6144 × 1536 | 9,437,184 | 12 | 113,246,208 |
| fc2 | 1536 × 6144 | 9,437,184 | 12 | 113,246,208 |
| Binary total P | | | 48 | **339,738,624** |
| Tied embedding/head | 256 × 1536 | 393,216 | 1 | 393,216 |
| LayerNorm (25 weight/bias pairs) | 1536 | 1,536 | 50 | 76,800 |
| Model total N | | | 99 | **340,208,640** |
| Alpha/beta (outside model) | per output row | | 96 vectors | 331,776 |
| All trainable scalars | | | 195 tensors | 340,540,416 |

R=165,888 total binary output rows; S=48d²=113,246,208 total NS square elements. AdamW owns 801,792 elements (shared 470,016 plus 2R), not the binary matrices. Dense weights and dense final gradients each 4P=1,358,954,496 B; bits and counters each P B.

**Conventions:** One MAC is two arithmetic operations. GEMM (M,K)×(K,N) costs MKN MACs and 4(MK+KN+MN) logical bytes (one read per operand slot, one output write, even if inputs alias). For point ops count one logical read per distinct tensor argument and write per output, broadcast row vectors once per op, scalar constants negligible. Views/transposes are metadata. Bool/i8/u8 = 1 B, FP32=4 B; fills only write. Logical tensor bytes are NOT measured HBM transactions; fusion, cache, repeated reads, layouts, workspaces and temporary reductions change actual traffic. GB is decimal.

## 2. Matrix multiplications

### Forward

[train.py:68–106](https://github.com/Arnav123-s/HiveMIND0.2/blob/bc89aae58764f1ee239990a80ca7501332413ce2/training/experiments/train.py#L68-L106), [164–193](https://github.com/Arnav123-s/HiveMIND0.2/blob/bc89aae58764f1ee239990a80ca7501332413ce2/training/experiments/train.py#L164-L193). One combined qkv, not three linears; head has one chunk (8192 > 1024), no extra head computation. Embedding, rotary, LayerNorm, residual addition, GELU, margin loss are non-GEMM.

| Product | Input × input → output | Calls | MAC/call | MAC/step | Logical bytes/step |
|---|---|---:|---:|---:|---:|
| qkv | (1024,1536) × (1536,4608) → (1024,4608) | 144 | 7,247,757,312 | 1,043,677,052,928 | 7,700,742,144 |
| proj | (1024,1536) × (1536,1536) → (1024,1536) | 144 | 2,415,919,104 | 347,892,350,976 | 3,170,893,824 |
| fc1 | (1024,1536) × (1536,6144) → (1024,6144) | 144 | 9,663,676,416 | 1,391,569,403,904 | 9,965,666,304 |
| fc2 | (1024,6144) × (6144,1536) → (1024,1536) | 144 | 9,663,676,416 | 1,391,569,403,904 | 9,965,666,304 |
| Tied head | (1024,1536) × (1536,256) → (1024,256) | 12 | 402,653,184 | 4,831,838,208 | 106,954,752 |
| QKᵀ | 24 × [(1024,64) × (64,1024)] | 144 batched | 1,610,612,736 | 231,928,233,984 | 16,307,453,952 |
| P_att V | 24 × [(1024,1024) × (1024,64)] | 144 batched | 1,610,612,736 | 231,928,233,984 | 16,307,453,952 |
| Linear subtotal | | 588 | | 4,179,540,049,920 | 30,909,923,328 |
| Dense reference total | | 876 | | **4,643,396,517,888** | **63,524,831,232** |

P_att is softmax probability, not parameter count. SDPA is a single API call per block (144 total), is_causal=True; QK and PV are semantic products. Dense math reference counts full T² (3456 head products per row); an ideal triangular kernel instead visits T(T+1)/2=524,800 pairs/head. Each product then costs 116,077,363,200 MAC/step, both 232,154,726,400, total forward 4,411,694,776,320. The actual algorithm, tile padding and memory materialization are not determined by Python, so dense and ideal causal counts are conditional.

### Backward/evidence formation

[run.py:151–159](https://github.com/Arnav123-s/HiveMIND0.2/blob/bc89aae58764f1ee239990a80ca7501332413ce2/training/experiments/bivote340/run.py#L151-L159): all linears need dX and dense dW even though W isn't Adam-owned. For X(T,i), W(o,i) and upstream D(T,o): dX=D W; dW=Dᵀ X. Each has Tio MAC and 4(Ti+To+io) B.

| Projection | dX operands → (T,i) | dW operands → (o,i) | Calls each | MACs each family | Both MACs | Both bytes |
|---|---|---|---:|---:|---:|---:|
| qkv | (1024,4608) × (4608,1536) | (4608,1024) × (1024,1536) | 144 | 1,043,677,052,928 | 2,087,354,105,856 | 15,401,484,288 |
| proj | (1024,1536) × (1536,1536) | (1536,1024) × (1024,1536) | 144 | 347,892,350,976 | 695,784,701,952 | 6,341,787,648 |
| fc1 | (1024,6144) × (6144,1536) | (6144,1024) × (1024,1536) | 144 | 1,391,569,403,904 | 2,783,138,807,808 | 19,931,332,608 |
| fc2 | (1024,1536) × (1536,6144) | (1536,1024) × (1024,6144) | 144 | 1,391,569,403,904 | 2,783,138,807,808 | 19,931,332,608 |
| Head | (1024,256) × (256,1536) | (256,1024) × (1024,1536) | 12 | 4,831,838,208 | 9,663,676,416 | 213,909,504 |

Dense SDPA backward (each row 144 batched calls, 3456 head products):
| Product | Shapes per head | MACs/step | Logical bytes |
|---|---|---:|---:|
| dV=P_attᵀ dO | (1024,1024) × (1024,64) | 231,928,233,984 | 16,307,453,952 |
| dP_att=dO Vᵀ | (1024,64) × (64,1024) | 231,928,233,984 | 16,307,453,952 |
| dQ=dScores K | (1024,1024) × (1024,64) | 231,928,233,984 | 16,307,453,952 |
| dK=dScoresᵀ Q | (1024,1024) × (1024,64) | 231,928,233,984 | 16,307,453,952 |
| Linear subtotal (1176) | | 8,359,080,099,840 | 61,819,846,656 |
| Attention subtotal (576) | | 927,712,935,936 | 65,229,815,808 |
| Backward total (1752) | | **9,286,793,035,776** | **127,049,662,464** |

Softmax and scale backward are non-GEMM. Ideal causal four-product total 464,309,452,800 MAC; if rematerializing QK once, 580,386,816,000. Actual fused backend may recompute and save only logsumexp, so physical counts/bytes cannot be inferred. Embedding gradient is scatter/reduction and combines with tied head, not another GEMM.

Gradient accumulation: after first microbatch, 11 × N additions = 3,742,295,040 ops, 1089 tensor adds across 99 tensors, 44,907,540,480 B (read old+new and write old). Separate tied head/embedding gradient combine per microbatch included in auxiliary proxy. First gradient may be installed/copied; autograd may fuse adds into GEMM beta=1, so do not charge separate traffic if fused.

### NS-3 quintic (exact source count)

[train.py:197–209](https://github.com/Arnav123-s/HiveMIND0.2/blob/bc89aae58764f1ee239990a80ca7501332413ce2/training/experiments/train.py#L197-L209), [338](https://github.com/Arnav123-s/HiveMIND0.2/blob/bc89aae58764f1ee239990a80ca7501332413ce2/training/experiments/train.py#L338): FP32, unbatched, once per matrix. Normalize x=g/(norm(g)+1e-8); transpose if tall, so x is (m,n), m=d. For each of 3 iterations:

```python
A = x @ x.T
B = b * A + c * (A @ A)
x = a * x + B @ x
```

This is a*x+b*(xxᵀ)x+c*(xxᵀ)^2*x, implemented by **three**, not five, matrix products per iteration: (m,n)×(n,m)→(m,m), (m,m)×(m,m)→(m,m), (m,m)×(m,n)→(m,n). Count 2m²n+m³ MACs per iteration, not triangular SYRK. QKV and fc1 transpose; proj/fc2 don't.

| Matrix | x shape | x xᵀ MAC/iter | A A MAC/iter | B x MAC/iter | 3 iterations/matrix | 12 matrices/step |
|---|---|---:|---:|---:|---:|---:|
| qkv | (1536,4608) | 10,871,635,968 | 3,623,878,656 | 10,871,635,968 | 76,101,451,776 | 913,217,421,312 |
| proj | (1536,1536) | 3,623,878,656 | 3,623,878,656 | 3,623,878,656 | 32,614,907,904 | 391,378,894,848 |
| fc1 | (1536,6144) | 14,495,514,624 | 3,623,878,656 | 14,495,514,624 | 97,844,723,712 | 1,174,136,684,544 |
| fc2 | (1536,6144) | 14,495,514,624 | 3,623,878,656 | 14,495,514,624 | 97,844,723,712 | 1,174,136,684,544 |
| Total | | | | | | **3,652,869,685,248** |

| Family | Calls | MACs | Logical B |
|---|---:|---:|---:|
| x xᵀ | 144 | 1,565,515,579,392 | 9,512,681,472 |
| A A | 144 | 521,838,526,464 | 4,076,863,488 |
| B x | 144 | 1,565,515,579,392 | 9,512,681,472 |
| NS total | **432** | **3,652,869,685,248** | **23,102,226,432** |

No other GEMMs (raw alpha/beta are reductions, not products; AdamW/bit logic/install elementwise). Total dense reference 17,583,059,238,912 MACs = 35,166,118,477,824 arithmetic ops. Linear + NS alone exact 16,191,489,835,008 MAC. Ideal triangular without recomputation total 16,887,954,014,208 MAC; with QK recomputation 17,004,031,377,408 MAC. FP16/INT8 product count zero.

## 3. Full parameter passes

One P-pass covers all 48 matrices = 339,738,624 elements; one S-pass covers 113,246,208 smaller square elements. One R-pass is 165,888 row scalars. Counts are eager expression passes, not necessarily physical kernels; bytes count operations independently. No dependence on whether a bit actually flips.

### Gradient-to-vote and install

[train.py:335–347](https://github.com/Arnav123-s/HiveMIND0.2/blob/bc89aae58764f1ee239990a80ca7501332413ce2/training/experiments/train.py#L335-L347) and [286–290](https://github.com/Arnav123-s/HiveMIND0.2/blob/bc89aae58764f1ee239990a80ca7501332413ce2/training/experiments/train.py#L286-L290).

| Expression | Full P passes | Bytes per P element | Additional bytes |
|---|---:|---:|---:|
| inst=st.to(g.dtype) | 1 | 5 | 0 |
| g*inst | 1 | 12 | 0 |
| alpha.grad sum rows | 1 | 4 | 4R |
| beta.grad g.sum rows | 1 | 4 | 4R |
| Raw reductions subtotal | **4** | **25** | 8R |
| norm(g) | 1 | 4 | scalar |
| g/(norm+eps) | 1 | 8 | scalar |
| NS a*x, a*x+B@x (3 iterations) | 6 | 3(8+12) | 0 |
| NS b*A, c*(A@A), add (3 iterations) | 0 P; 9 S | 0 | 3(8+8+12)S |
| NS scalar subtotal | **8** | **72** | 84S + scalar |
| gv.pow(2) | 1 | 8 | 0 |
| row mean | 1 | 4 | 4R |
| row sqrt and clamp | 0 | 0 | 16R |
| -gv | 1 | 8 | 0 |
| /rms | 1 | 8 | 4R |
| clip | 1 | 8 | 0 |
| RMS subtotal | **5** | **36** | 24R |
| install bits.to(FP32) | 1 | 5 | 0 |
| alpha[:,None]*b | 1 | 8 | 4R |
| + beta[:,None] | 1 | 8 | 4R |
| weight.data.copy_ | 1 | 8 | 0 |
| Install subtotal | **4** | **29** | 8R |

Raw alpha/beta = 8,494,792,704 B; formed from raw g, not NS. NS scalar = 33,973,862,400 B (72P+84S, negligible scalar work excluded); NS GEMMs are in §2. RMS = 12,234,571,776 B; install 9,853,747,200 B.

### Counter decay, update, stochastic rounding, saturation

[train.py:345–351](https://github.com/Arnav123-s/HiveMIND0.2/blob/bc89aae58764f1ee239990a80ca7501332413ce2/training/experiments/train.py#L345-L351), margin always enabled. gamma_t=1-scale*(1-gamma) and eta*eta_mult are Python scalars; val FP32. Each row one full P-pass.

| Expression | Dtypes | Bytes/element | Step bytes |
|---|---|---:|---:|
| cast evidence | i8→f32 | 5 | 1,698,693,120 |
| decay | f32 | 8 | 2,717,908,992 |
| vote scale | f32 | 8 | 2,717,908,992 |
| eta mult | f32 | 8 | 2,717,908,992 |
| add | f32 | 12 | 4,076,863,488 |
| floor | f32 | 8 | 2,717,908,992 |
| rand | f32 output | 4 | 1,358,954,496 |
| val-fl | f32 | 12 | 4,076,863,488 |
| compare | 2×f32→bool | 9 | 3,057,647,616 |
| float | bool→f32 | 5 | 1,698,693,120 |
| add | f32 | 12 | 4,076,863,488 |
| clamp | f32 | 8 | 2,717,908,992 |
| int8 cast | f32→i8 | 5 | 1,698,693,120 |
| **13 passes** | | **104** | **35,332,816,896** |

13P=4,416,602,112 element visits, including P uniform random draws. Nine arithmetic/comparison/clip operations per element proxy excludes RNG internals and casts. State int8 does not make this an INT8 tensor-core workload.

### Thresholds, flips, counter reset and counting

[train.py:352–368](https://github.com/Arnav123-s/HiveMIND0.2/blob/bc89aae58764f1ee239990a80ca7501332413ce2/training/experiments/train.py#L352-L368). up=(st==0)&(e>=64), dn=(st==1)&(e<=-64). Eager where evaluates both arms and creates all four fill tensors. Outputs bits uint8 and evidence int8. All masks bool. One P-pass per row.

| Expression | Bytes/element | Step bytes |
|---|---:|---:|
| st==0 | 2 | 679,477,248 |
| e>=tau | 2 | 679,477,248 |
| and | 3 | 1,019,215,872 |
| st==1 | 2 | 679,477,248 |
| e<=-tau | 2 | 679,477,248 |
| and | 3 | 1,019,215,872 |
| ones | 1 | 339,738,624 |
| zeros | 1 | 339,738,624 |
| where inner | 4 | 1,358,954,496 |
| where outer | 4 | 1,358,954,496 |
| full +32 | 1 | 339,738,624 |
| full -32 | 1 | 339,738,624 |
| where inner | 4 | 1,358,954,496 |
| where outer | 4 | 1,358,954,496 |
| or | 3 | 1,019,215,872 |
| sum | 1 | 339,738,624 |
| **16 passes** | **38** | **12,910,067,712** |

16P=5,435,817,984 element visits. Sum reads bool once logically and outputs int64 scalar; default promotion or partial reductions may add traffic. 48 `int(sum)` host readbacks because fast_sync=False, one governor decision/matrix.

**29 counter+threshold passes, 9,852,420,096 element visits, 48,242,884,608 B (48.243 GB), 150.76 ms at peak BW.** Including raw reductions, NS non-GEMM, RMS and install: 50 P-passes (4+8+5+13+16+4), 16,986,931,200 elements plus 9 S-passes and row work, 112,799,858,688 B outside NS GEMMs. Add 11 N-passes gradient accum separately. No full zero buffers: begin uses zero_grad(set_to_none=True).

### Nonbinary AdamW and bounds

[train.py:275–281,379–384](https://github.com/Arnav123-s/HiveMIND0.2/blob/bc89aae58764f1ee239990a80ca7501332413ce2/training/experiments/train.py#L379-L384): 49 optimizer groups, 147 tensors (51 shared + 96 alpha/beta vectors), 801,792 elements. Ideal fused min 28 B/element (p,g,m,v read; p,m,v written), 22,450,176 B, ~15 scalar ops/element proxy. No explicit foreach or fused flag; actual AdamW implementation unknown. Bounds: lo*a0, hi*a0, a.clamp_, -2*a, b.clamp_ = 5 R-pass expressions, 240 calls, 56R=9,289,728 B (16R two muls +16R clamp +8R mul +16R clamp). No P-sized Adam moment buffers.

## 4. Launch accounting

Exact **source invocation counts** and one-materialized-op/launch proxies below. A Python/ATen call can issue zero (views), one, or multiple launches; libraries may fuse, split, allocate workspace or copy, so physical launches cannot be known exactly from repo.

| Stage | Explicit / semantic calls | Nominal GPU launch implications |
|---|---|---|
| Forward linear | 588 F.linear | 588 GEMM proxies |
| SDPA forward | 144 | 288 batched GEMMs + scale/mask/softmax in math decomposition; fused different |
| LN/GELU/residual | 300 / 144 / 288 | 732 proxies |
| Rotary | 12 tables (8 ops: two arange, div, pow, reciprocal, mul, cos, sin); 288 applications (4 mul, 2 add/sub, cat) | 96+2016 |
| Embedding | 12 | 12 |
| Margin/loss | 12 chunks; target count, compare/mask/gather, clone/scatter/amax, sub, gate mul/div/add/clamp/mask, CE, reductions | 28 library-level expressions/microbatch, excluding the already-counted head; +5 engine scalar ops per microbatch; CE may split; 12 item() waits |
| Backward linears | 1176 semantic GEMMs | 1176 proxies |
| SDPA backward | 144 | 576 batched GEMMs in dense math + softmax etc.; fused opaque |
| Activation backward | 300 LN, 144 GELU, 288 residual nodes, 288 rotary bwd, 144 QKV slice/layout bundles, 12 head/loss/embedding bundles | several thousand logical ops, exact decomposition not pinned |
| Gradient accumulation | 1089 adds | 1089 if not fused; possible copies |
| Alpha/beta raw | 4×48 | 192 |
| NS | 48×(norm, scalar add, div) + 144×(3 GEMMs + 5 scalar ops) | **1296** = 432 GEMM + 864 non-GEMM |
| RMS clip | 7×48 | 336 |
| Counter update | 13×48 | 624 |
| Threshold/reset/count | 16×48 | 768 + 48 D2H scalar waits |
| AdamW | 49 groups, 147 tensors | library-dependent |
| Bounds | 5×48 | 240 |
| Install | 4×48 | 192 |
| Allreduce | 0 (world=1) | 0, 2 aggregate scalar reads |
| Wrapper/data | 12 row casts/transfers; batch H2D/D2H, scalar loss bookkeeping | actual launches/copies depend on backend |

Margin/loss count per microbatch: 2 zero scalars + 3 target-count ops (compare/sum/clamp) + 21 chunk ops (compare, invert, mask, gather, clone, scatter, amax, subtract, five gate arithmetic ops, invert, mask, sum, add, CE, mul, sum, add) + 2 final scalar divides. Engine adds loss/12, mass+=rho/12, loss.double(), /12, loss_sum+=. These are source expressions, not claims that CE, allocations, or scalar ops each launch exactly once. Forward proxy including SDPA as one op, excluding wrapper, = 588+144+732+96+2016+12+336=3924; with dense attention replacement add 144 GEMM proxies plus backend scale/mask/softmax ops.

Linear/NS product calls 2196, dense attention conceptual +864 = 3060. Updater source op proxy excluding AdamW = 3648, of which 432 GEMM. No torch.compile. Count 62 scalar waits (48 governor +12 margin +2 aggregation); not a count of GPU kernels.

### Activation and attention auxiliary estimate (not exact operator traffic)

Use A=T*d=1,572,864, J=T*32=32,768, Z=T*V=262,144, E=24*T²=25,165,824. Below is reproducible approximate dense math scenario; GEMM operand traffic charged separately. Ordinary fused ops use ideal input/output scans; library internals unknown. Byte figures are illustrative and copy row conditional, not exact measured traffic.

| Forward auxiliary | Count | Proxy B/call | Proxy B/step |
|---|---:|---:|---:|
| Embedding | 12 | 12,591,104 | 151,093,248 |
| RoPE table generation | 12 | 664,192 | 7,970,304 |
| LayerNorm (25 per microbatch) | 300 | 12,603,392 | 3,781,017,600 |
| RoPE application (Q and K) | 288 | 57,147,392 | 16,458,448,896 |
| Residual adds | 288 | 18,874,368 | 5,435,817,984 |
| GELU (4d) | 144 | 50,331,648 | 7,247,757,312 |
| Attention layout copy (if materialized) | 144 | 12,582,912 | 1,811,939,328 |
| Gate/loss logits (clone/scatter/amax/CE idealized) | 12 | 8,388,608 | 100,663,296 |
| Math SDPA scale/mask/softmax (illustrative) | 144 | 608,174,080 | 87,577,067,520 |
| Total | | | 122,571,775,488 |

| Backward auxiliary | Count | Proxy B/call | Proxy B/step |
|---|---:|---:|---:|
| LayerNorm backward (idealized) | 300 | 18,907,136 | 5,672,140,800 |
| RoPE backward (idealized) | 288 | 57,147,392 | 16,458,448,896 |
| Residual gradient adds | 288 | 18,874,368 | 5,435,817,984 |
| GELU backward | 144 | 75,497,472 | 10,871,635,968 |
| QKV slice/transpose/reshape gradients (proxy) | 144 | 50,331,648 | 7,247,757,312 |
| Embedding and tied head gradient combine | 12 | 11,010,048 | 132,120,576 |
| Cross entropy backward | 12 | 4,194,304 | 50,331,648 |
| Math SDPA softmax backward (idealized) | 144 | 301,989,888 | 43,486,543,872 |
| Total | | | 89,354,797,056 |

Byte formulas: embedding 8A+8T; tables 20J+8T+20*32; LN FWD 8A+8d+8T, BWD 12A+8T+16d; rotary 36A+16J (four half-vector mul, two half-vector add, concat; same BWD proxy); residual 12A; GELU 32A/48A (4d vectors); layout copy 8A, QKV backward layout 32A; embedding gradient combine 4A+12Vd; gate/loss 32Z/16Z; math SDPA scale/mask/softmax 24E+4T² FWD and softmax grad 12E BWD. These exclude Python allocations, workspaces, partials and expanded broadcasts. Efficient SDPA could avoid T² writes; math safe-softmax could add more. Arithmetic proxy LN 7A/12A, rotary 3A, residual A, GELU 8/10 per FFN activation, attention softmax/etc 5E each direction, gate/loss 6Z/4Z. Exp/erf/division etc are counted as one op, not exact FLOP latency.

## 5. Headline: T4 peak-rate estimates (dense reference)

FP32 8.1 TFLOP/s; FP16 tensor 65 TFLOP/s; INT8 260 TOP/s; BW 320 GB/s. Per-stage estimate max(ops/peak, bytes/BW); pass/auxiliary rows use BW proxy. Add serial stages. Exact arithmetic is GEMM MACs; scalar ops are proxies (compare/floor/clip count as one; exclude RNG internals and casts). Raw reductions 3P-2R; NS scalar 9P+9S+48; RMS 5P+2R; threshold proxy 12P-48. Logical traffic not physical HBM roofline. All estimates, not measurements.

| Stage | Ops (billions, 2/MAC) | Logical GB | Operation count / launch proxy | Estimated ms |
|---|---:|---:|---|---:|
| Forward GEMMs (dense SDPA reference) | 9286.793 | 63.525 | 588 linear + 288 batched attention | 1146.52 |
| Forward activation/loss/attention auxiliaries (proxy) | 30.501 | 122.572 | see §4 | 383.04 |
| Backward GEMMs (dense SDPA reference) | 18573.586 | 127.050 | 1176 linear + 576 batched attention | 2293.04 |
| Backward activation/attention auxiliaries (proxy) | 34.666 | 89.355 | see §4 | 279.23 |
| Microbatch gradient accumulation | 3.742 | 44.908 | 1089 adds | 140.34 |
| Raw alpha/beta reductions | 1.019 | 8.495 | 192 | 26.55 |
| NS-3 matrix products | 7305.739 | 23.102 | 432 | 901.94 |
| NS-3 scalar/reduction work | 4.077 | 33.974 | 864 | 106.17 |
| Row RMS and clipping | 1.699 | 12.235 | 336 | 38.23 |
| Decay/update/round to int8 | 3.058 | 35.333 | 624 | 110.42 |
| Threshold/flip/reset/count | 4.077 | 12.910 | 768 | 40.34 |
| AdamW + alpha/beta bounds (proxy) | 0.013 | 0.032 | 240 bounds + library optimizer | 0.10 |
| Install dense FP32 weights | 0.679 | 9.854 | 192 | 30.79 |
| **Total** | **35249.649** | **583.342** | physical launch total unknown | **5496.71** |

Bare FP32 contractions 4341.50 ms: forward 1146.52, backward 2293.04, NS 901.94. Add inventoried parameter passes and small AdamW to get ~4.83 s, add illustrative activation overhead ~5.50 s. Same GEMM op count at FP16 or INT8 peaks would be 541.02 ms or 135.25 ms **GEMMs only**, not these code paths; changing dtype requires validation. Binary storage does not provide INT8/FP16 tensor peak throughput.

11.0 s measured is ~2.0× illustrative estimate, 2.53× bare GEMM peak. Gap ~5.50 s; if all excess were GEMM inefficiency and other stages cost ~1.15 s, implied GEMM throughput ~3.57 TFLOP/s (~44% FP32 peak), NOT measured. Remaining gap must reflect some combination of lower achieved FP32 rates (deterministic cuBLAS, relatively small per-sequence/NS matrices, layout/tiling), real traffic, RNG/reduction latency, attention backend, copies, launch gaps, 48+ scalar syncs, CPU loading/journal overhead. Cannot apportion statically. [run.py:519–524](https://github.com/Arnav123-s/HiveMIND0.2/blob/bc89aae58764f1ee239990a80ca7501332413ce2/training/experiments/bivote340/run.py#L519-L524) reports sync+batch+step+sync time but report timing append includes journal fsync. Batch staging [280–287](https://github.com/Arnav123-s/HiveMIND0.2/blob/bc89aae58764f1ee239990a80ca7501332413ce2/training/experiments/bivote340/run.py#L280-L287) copies 12×1025=12,300 uint8 bytes H2D then D2H at world=1; each row to long (98,400 endpoint bytes total). Tumbler.next / Shards.draw loads/parses variable-length JSONL, hashes batch on CPU. Checkpoints, reload, final eval, startup probe and continuation proof excluded ordinary step.

### Three largest modeled sinks (not measured ranking)

1. **Backward ~2.57 s:** 12 independent backward calls, dense dW and dX plus attention. [run.py:151–159](https://github.com/Arnav123-s/HiveMIND0.2/blob/bc89aae58764f1ee239990a80ca7501332413ce2/training/experiments/bivote340/run.py#L151-L159), [train.py:68–106](https://github.com/Arnav123-s/HiveMIND0.2/blob/bc89aae58764f1ee239990a80ca7501332413ce2/training/experiments/train.py#L68-L106), [164–193](https://github.com/Arnav123-s/HiveMIND0.2/blob/bc89aae58764f1ee239990a80ca7501332413ce2/training/experiments/train.py#L164-L193). FFN alone 5,566,277,615,616 MACs.
2. **Forward ~1.53 s:** dense FP32 linear including 4d expansion, attention, tied head. Same train.py:68–106, run.py:151–154. FFN alone 2,783,138,807,808 MACs.
3. **NS-3 ~1.01 s:** 48 matrices × 3 quintic iterations × 3 dense FP32 products. [train.py:197–209](https://github.com/Arnav123-s/HiveMIND0.2/blob/bc89aae58764f1ee239990a80ca7501332413ce2/training/experiments/train.py#L197-L209), [338](https://github.com/Arnav123-s/HiveMIND0.2/blob/bc89aae58764f1ee239990a80ca7501332413ce2/training/experiments/train.py#L338). Next largest explicit passes counter/threshold ~151 ms, gradient accumulation ~140 ms, unmodeled scalar sync latency.

## 6. Two-rank production variant

Global batch unchanged, per rank six microbatches (forward/backward half, 5N accumulation vs 11N). Each rank runs entire NS, counter passes, AdamW and install. [run.py:100–104,140–170](https://github.com/Arnav123-s/HiveMIND0.2/blob/bc89aae58764f1ee239990a80ca7501332413ce2/training/experiments/bivote340/run.py#L100-L170): 99 gradient allreduces +2 FP64 scalar allreduces per rank plus batch broadcast. 4N=1,360,834,560 B gradient payload/rank +16 B scalar; actual NCCL traffic depends topology/algorithm (two-rank ring sends/receives approximately one full payload each). Do not halve entire single-T4 model.

## Disclaimer

- Exact: source revision, tensor shapes, linear/NS MACs, call counts, full expression passes and logical bytes under specified conventions. Dense and triangular attention arithmetic are conditional; exact SDPA physical operations, launch count and HBM traffic **cannot be determined from Python alone**.
- Attention backend, tile padding, rematerialization and saved tensors: future independently authorized profiler showing selected SDPA kernels, grids/tiles and tensor shapes would resolve these; hardware counters quantify actual work.
- Launches/optimizer: installed Torch/CUDA/cuBLAS, deterministic reduction/workspace, foreach/fused decisions matter. Future CPU/CUDA operator profiler and Nsight Systems trace would settle launch counts, copies, optimizer selection and scalar waits.
- Physical bytes/throughput: cache reuse, redundant reads, partial sums, layouts, allocator/workspaces, RNG and exp/erf throughput are unknown. Future Nsight Compute or equivalent counters for DRAM read/write and achieved FP32/tensor utilization plus per-stage timings would quantify gap.
- Data/time: variable JSONL sizes, mounted disk latency, fsync, first-step allocation and exact measurement window unknown. Future host timestamps for stream.next, transfers, journal and existing synchronized stage boundaries, compared with run logs, would separate these.
- Peak rates are references, not sustained guarantees; ~5.50 s is static arithmetic plus declared proxy traffic, not measured, nor an exact CUDA launch count. No GPU commands, training, or model tests were executed. Validation is source inspection, integer arithmetic, and Markdown/diff checks only.
