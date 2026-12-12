# K29 per-document counter · synthetic preflight

**9/9 native unit tests passed. Both fresh-process preflights passed.** This is a
component check for R8 candidate 2 on top of `ff860d23ac5b7fd034fc1217cd5fe8beb93a55a2`.
No training, B_proxy, D_train, D_dev, corpus, loss calculation or scored falsifier.
Local CPU only. GPU and Kaggle CPU usage were both zero.

| Measurement | [First process](preflight-1.json) | [Second process](preflight-2.json) |
|---|---:|---:|
| Maximum absolute zero-count logit error | 0 | 0 |
| Maximum absolute probability error | 0 | 0 |
| Exact replay commitments | 1,602 | 1,602 |
| Matching commitments under suffix changes | 1,412 | 1,412 |
| Single-stream decode, bytes | 131,072 | 131,072 |
| Decode wall time, s | 2.532870797 | 1.890059205 |
| Four-core decode, B/s (minimum 40) | 51,748.396 | 69,348.092 |
| Native peak RSS during decode, B | 24,145,920 | 24,145,920 |
| Native peak RSS through verification, B | 24,276,992 | 24,276,992 |

Both binaries and both full traces had matching SHA-256 digests. The trace digest was
`da5ba29551896d36a64a425859563e99192e1e2aa31b468312355b54c11cafcd`.
Each frame includes all 256 logits, 256 probabilities and 5 × 256 integer counts.
Each process compared four-thread predictions to one-thread replay in reverse
document order. It checked truncation, replacement and extension through the
first differing byte's commitment. An independent prefix scan checked counts
at every verification step. The live path changed predictions on repeated input.

## Interface and limits

[Counter::document](../../training/experiments/k29/counter.hpp) takes callbacks
for base logits, commitment, reading and score consumption. Only the reader
reveals a byte. The counter computes and commits a normalized distribution, reads
one byte, passes that byte and its committed probability to the score callback,
then updates. End of input returns -1 and discards the extra commitment. The
counter resets the entire table and prefix on return or exception. Supply one
call per document. A future base model must also reset its own state.

The five orders each have 2²² hashed context slots. A fixed SplitMix64 hash
indexes a presence bit. Each group of 128 slots shares a chain. The full context
and following byte distinguish colliding types. A row becomes eligible after
its entire context has been observed. The shared pool holds **1,000,000 distinct
(order, context, next byte) records per document**. This covers every possible
document through 200,004 bytes, since at most 5n − 20 records can occur for
n ≥ 6. Repetition permits longer inputs. Counts are exact unsigned 64-bit
integers. Exhaustion of the pool or a count rejects the document before any
partial update. There is no eviction or silent saturation.

For this check the fixed log-linear mixer adds one fifth of the sum of
`log1p(count)` across orders to each synthetic base logit, then applies FP64
softmax. Missing counts leave that logit unchanged. Freezing writes exercises
the same mixer at every prefix. No learned coefficient or neural forward pass
enters these figures.

## Size and RAM

| Component | Bytes |
|---|---:|
| 5 × 2²² presence bits | 2,621,440 |
| 5 × 32,768 uint32 chain heads | 655,360 |
| 1,000,000 uint64 tags | 8,000,000 |
| 1,000,000 uint64 counters | 8,000,000 |
| 1,000,000 uint32 links | 4,000,000 |
| **Full table reservation** | **23,276,800** |
| Counter object including prefix, pointer and padding | 32 |
| Count rows, base logits and prediction buffers | 16,384 |
| Statically linked preflight executable on disk | 1,177,304 |
| **Conservative component charge** | **24,470,520** |
| **Space remaining under 25,000,000 B** | **529,480** |

The counter reserves 23,276,832 B including its object. The charge above
includes the entire table even when empty, the named buffers and the complete
binary. This equals 195,764,160 bits if charged bitwise. No persistent data or
weights ship. Fixture generation and verification are in the binary. Peak RSS
includes native worker stacks, temporary allocations and verifier overhead.
The build tools, Python launcher and disposable trace file are outside the
native process. This is an x86-64 component measurement. The host exposed
`memory.max=17179869184` and `memory.swap.max=max`. The stricter 10 GB,
swap-disabled deployment cgroup and other architectures remain uncertified.

## Reproduction

Use Linux, Python 3.11+, GCC with static C++ and OpenMP libraries, and
`taskset`. From the repository root, the synthetic commands were

```sh
python -m unittest discover -s tests -p 'test_k29.py' -v
python -m training.experiments.k29 preflight > preflight-1.json
python -m training.experiments.k29 preflight > preflight-2.json
```

Compare the two trace, source and executable digests. Timing and RSS may vary.
The [wrapper](../../training/experiments/k29/__main__.py) restricts the native
process to four distinct cores. OpenMP pins one worker per core for the
independent logit calculations. Softmax reduces in byte order. The timed
loop includes synthetic base generation, commitment, byte generation, observed
probability consumption, live updates and four resets of 32,768-byte documents.

The [unit log](unit.log) and [sanitizer log](sanitizer.log) both cover nine
native cases. The latter used the following additional build and run.

```sh
g++ -std=c++17 -Wall -Wextra -Werror -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -ffp-contract=off -I. tests/test_k29.cpp -o k29-sanitize
./k29-sanitize
```

All commands exited 0. The static OpenMP linker emitted the same glibc
`dlopen` warning in [run 1](preflight-1.stderr) and [run 2](preflight-2.stderr).
Both runs disabled offload and used only host CPUs 0–3.
