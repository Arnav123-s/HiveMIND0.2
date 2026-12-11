# S-W11 device adaptation · cloud CPU verdict

**KEEP** · All four requirements passed on a cloud CPU restricted to 1, 2 and 4 cores.
Engine B starts from `speed/w2b-cpu-engine` at `d5fb8f1`.
We tested [`c6a35429c9`](https://github.com/Arnav123-s/HiveMIND0.2/commit/c6a35429c99b6313377663b2b642e70ee7c2d442) on `codex/speed-w11-device-adapt`.

| Requirement | Observed | Keep threshold |
| --- | --- | --- |
| Thread selection | Worst choice 95.32% of best fixed · worst auto median 98.03% | At least 95% |
| ISA parity | 32/32 logit hashes per path · 0.000007824 bpb gap | Exact hashes and gap ≤ 0.0005 bpb |
| RAM cap | 15/15 cases · 79.95 MiB peak inference RSS | Under 10 GB · zero over-budget admissions |
| Cold tuning | 1.5161 s maximum | Under 2 s |

## Thread selection

Five fresh processes per setting timed 256 cached decode steps and a 512-token prefill after warmup. We reversed trial order on alternate passes and kept other test workloads off the machine during this sweep. All rates below are medians in tokens per second. Each fixed sweep covered every legal thread count on both scalar and AVX-512. Auto and the fastest fixed runs used AVX-512 on this host.

| Cores | Workload | Auto threads in trial order | Auto tok/s | Best fixed threads | Best fixed tok/s | Auto / best |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | decode | 1, 1, 1, 1, 1 | 300.85 | 1 | 300.70 | 100.05% |
| 1 | prefill | 1, 1, 1, 1, 1 | 301.53 | 1 | 301.95 | 99.86% |
| 2 | decode | 2, 2, 2, 2, 2 | 399.21 | 2 | 399.45 | 99.94% |
| 2 | prefill | 2, 2, 2, 2, 2 | 589.03 | 2 | 593.90 | 99.18% |
| 4 | decode | 4, 4, 3, 4, 4 | 451.57 | 4 | 436.04 | 103.56% |
| 4 | prefill | 4, 4, 4, 4, 4 | 1046.62 | 4 | 1067.62 | 98.03% |

We checked the fixed median of every choice the tuner made across five starts per workload and core count. The weakest choice was three threads in one four-core decode trial, at **95.32%** of the fastest fixed median. Rates above 100% reflect run-to-run timing variance on shared hardware. [threads.json](threads.json) contains all 90 runs, individual decisions and fixed rates.

The earlier two-CPU Colab run decoded 40.11 tok/s on one scalar thread and 22.15 on two. Here the second scalar thread helped. Forcing scalar and tuning only the threads gave **207.82 tok/s**. Fixed scalar measured 136.04 with one and 194.75 with two. A native regression test also imposes the slower two-thread decode case and verifies selection of one for decode and two for prefill.

The [initial sweep](initial-threads-644b45a.json) at `644b45a` cleared the median thresholds. In one of five four-core starts it chose three prefill threads, whose fixed median was only 76.2% of the best. The [second sweep](interim-threads-01d4027.json) checked every selection and found four-core misses in both workloads after rechecking prefill alone. The final tuner uses the lower quartile of warmed probe latencies to limit scheduler noise, and rechecks the top two candidates for both workloads. Only the final sweep contributes to the table.

## Correctness and resources

* Across all 256 P3b blocks (130,816 targets), automatic, forced scalar and forced AVX-512 scored **2.170335152392 bpb**. The absolute gap from 2.170342976457641 was 0.000007824065, below 0.0005. All 32 eight-block FP32 logit hashes and NLLs matched the pinned scalar baseline on every path. All 32 automatic workers selected four prefill threads for P3b. Prefill and decode hashes also matched across all affinity trials. [P3b gate](p3b.json) · [Pinned scalar run](d5fb8f1-scalar.json)
* The independent PyTorch FP32 check matched 256/256 teacher-forced choices and 256/256 greedy steps from a 16-byte prompt. The maximum teacher-forced logit difference was 0.01266384, unchanged from the pinned build. Cached steps and sequence evaluation agreed exactly. [Reference](reference.json)
* The longest measured cold autotune took **1.5161 s** against a strict 2 s limit. This measures tuning separately from loading weights. The tuner stops scheduling probes at 1.55 s. An in-flight probe can finish after that deadline.
* Before loading, the engine reserves space for weights, KV, workspaces, input staging and runtime overhead. Each step rechecks RSS against available host and cgroup memory. An embedding process manages its own additional allocations.
* The default ceiling was **9,500,000,000 bytes**. The default budget, 128 MiB, and 1, 2, 4 and 8 GB all admitted the model. A 12 GB request was clamped to 9.5 GB. All seven admissions produced identical first-block hashes. The engine refused 1 byte, 32 MiB, 64 MiB and 90 MiB twice each before loading any model data. Across 15 cases there were zero over-budget admissions and zero OOM kills. [Memory tests](ram.json)
* Peak RSS was **79.95 MiB** per S-W11 inference process across the suites. The separate PyTorch reference peaked at 714.38 MiB. Refusal RSS includes the launcher. The pinned Engine B comparison peaked at 81.60 MiB.

## Scope and reproduction

Cloud Linux, AMD EPYC 9V45, GNU C++ 14.2, OpenMP, CPU only. The host exposed five physical core IDs with a four-core quota. We used taskset masks `0`, `0,2` and `0,2,4,1` to distribute the first workers across separate L2 caches. Eight-core timing was unavailable. No laptop run was performed. This branch contains the native Engine B inference API. The S-W11 plan also mentions the Engine A Python model and the W8 training entry point. Both are absent from the pinned branch, so the measurements cover Engine B inference only.

The source documents in Drive were `hivemind-team/speed-r2-ondevice-train/sr2-plan.md` and `hivemind-team/results/speed/w2-w2b-p3b-gate-return-2026-12-11.md`.

From `bench/cpu`, set `D` to the private `speed-p3b-export` directory and `R` to `../../results/speed/w11`. Run each timing command separately.

```sh
make -B -j4 selftest check
make check-device
taskset -c 0,1,2,4 python p3b_gate.py "$D" p3b.json --jobs 4 --baseline "$R/d5fb8f1-scalar.json"
taskset -c 3 python device_plan.py "$D" ram.json --suite ram
python device_plan.py "$D" threads.json --suite threads --cpus 0 2 4 1 --cores 1 2 4 --repeats 5 --tokens 256
```

## Test status

The kernel checks, native policy tests and 15 device pytest cases passed. The repository runner `python scripts/lean_tests.py` at `c6a35429c9` passed 1,050 tests with 21 skipped and 80 deselected.

Plain pytest stopped at collection on four files listed in `tests/LEAN-DESELECT.tsv` because archived workflows and a Drive-only fixture are absent. The exclusion list was unchanged. [Build, environment, test output and exit codes](verification.json)
