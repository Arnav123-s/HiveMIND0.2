## Non-negotiable verification | Watch’s BPB-AUDIT-STANDARD.md v1.1

This section restates the v1.1 requirements supplied for the lock using the five verification steps in `program.md` and all seven corrections in L4-A. It governs every scored claim. Development diagnostics cannot certify a result.

### 1 · Independent custody and time separation

Before training, sign the code, manifests, provenance, cutoff, costs, controls, seeds, rubrics, sampling plan, exclusions and decision script. Allow one locked submission per rung and scale. Freeze every model, ablation, learning snapshot, scoring script and task policy before the independent verifier draws a fresh secret panel. The verifier alone holds the panel. Release no interim scores.

**Held-out means unseen source families AND verified first publication strictly after cutoff AND zero overlap, including near-duplicates.** Every local session, replay item and other learning input must carry a verified timestamp strictly earlier than the earliest test publication. Apply this to every sealed rung, blind task set and learning probe. Use D’s byte weights, ≥1 MiB per genre or task share, ≥30 independent source families per language within each share and documents long enough to exercise each context. Log exclusions before sealing. Never recycle a panel for selection.

### 2 · Script-aware contamination checks

Group mirrors, syndications, authors, editions, translations and task templates before splitting. Check every test document and passage against training, development, tuning, dictionaries, local history, replay, previous panels and tasks. Hash raw text and NFKC-normalized text with case and whitespace folded. Scan both forms for shared 32-byte and 128-byte exact runs. Flag Jaccard similarity ≥0.50 on normalized Unicode character five-grams. Use script-aware segmentation and 512-byte normalized UTF-8 windows with 64-byte stride, respecting character boundaries for CJK and including tails and short texts.

For every document and passage, search all comparison pools for nearest neighbors using multilingual embeddings. Flag cosine ≥0.85 and review semantic matches and translations blind. Verify detection on planted copies, edits and translations. Any missed control fails the scanner. Exclude suspect families before sealing. Missing provenance, unresolved matches or later contamination void the panel and every dependent claim.

### 3 · Causal scoring and leakage tests

Score the trained artifact and its frozen post-learning snapshot. Begin each document empty and clear all state at document and declared context boundaries. Before revealing each raw UTF-8 byte, commit a normalized distribution over all 256 values using the prefix alone. Give the scoring process only revealed bytes. Hide total length, filenames, padding, batch statistics, future boundaries, future bytes and other metadata. No retrieval, free prompts, test fitting, cross-document state or updates. Score every original byte exactly once, including starts, spaces, separators and tails. Never normalize scoring input. Charge any information the decoder needs beyond the fixed artifact and prefix. Report predict-then-learn separately.

Compute `(Σ −log₂ p(observed byte | prefix) + required side bits) / original byte count`. Use totals inside each cell, then apply fixed weights. Publish raw counts, side costs, per-document losses and weighted contributions.

Require identical prefix probabilities and maximum absolute logit change ≤1e-9 at **every prefix position** under suffix replacement, variable-length truncation and extension, batch shuffling, batch sizes 1 versus 32 and document-order permutations. Any leak voids the result.

### 4 · Clean-room reproduction and persistence

A second team rebuilds from the signed recipe and independently re-scores the frozen artifacts with a clean-room implementation reading raw sealed files directly by SHA-256. Share no primary implementation helpers for loading, unpacking, tokenization, probabilities, scoring or arithmetic coding. Check distributions independently, require ≤1e-5 bits absolute loss difference on every byte and ≤0.00001 bpb per document, and recover the exact original bytes by arithmetic-code round trip. Zero all optimizer state, int8 evidence and replay buffers on clones separately and together. Serving logits must change by exactly 0.0.

Independently reproduce counts, timing and memory peaks. Persist bounded generations, optimizer, replay, random state, cursor and 64-bit clocks atomically. Exercise 100 interrupted writes plus stale writers, lost acknowledgments, retries and rollback. Cross 2²⁴ steps. Require zero torn states, double updates or reload mismatches. Match logits, clocks and next-update hashes to uninterrupted operation.

### 5 · Complete accounting and static caps

Publish eight actual fields for each arm, ablation, failed seed and side test. Report parameters/switches, precision, training targets, context, data mixture, compute, runtime/RAM and local learning. Attach hashes, commands and raw receipts. Report unique bytes, repeated exposures, internal tokens, preprocessing, search, hardware, threads, operations and CPU, accelerator and wall time.

Count every switch, inactive expert, shared value, scale, offset, dictionary, side model, learned auxiliary and non-code static data entry against P, including compiled tables and embedded payloads. Inventory caches and durable state. Cap the executable and all static artifacts together at **25 MB (25,000,000 bytes)** excluding only counted weights. Cap the entire on-disk deployment at **2 GB (2,000,000,000 bytes)** including weights, mapped files, replay and recovery generations. Record all precisions and accumulator widths. The control uses one-bit projections, int8 evidence, 16-bit activation codes and FP32 auxiliaries, training math and serving outputs. Declare exceptions explicitly. No hidden float shadow projections or predictive access to learning state.

### 6 · Hard memory and speed limits

On native x86-64 and ARM64, confine the entire process tree to cgroup v2 with `memory.max=10000000000` and `memory.swap.max=0`. Charge anonymous allocations, mapped pages and file cache. Load all artifacts inside the group with a cold cache. Require peak usage strictly below 10,000,000,000 bytes throughout cold start, inference, fallback, learning, save, reload and recovery. Reject cap violations and OOM events. Record cgroup peaks, process-tree RSS, prefill, sustained decode and worst update.

Retune after core-limit changes. Search legal tile heights {1, 4, 8, 16}, widths {32, 64, 128}, and row or column splits over 1, 2 or 4 available threads within the limit. On independent prompts require ≥95% of the fastest legal fixed throughput and ≥40 decoded bytes/s on four cores.

### 7 · Learning, blind tasks and per-cell floors

On a separate clone run 100 fresh-process sessions, 20 per non-reference text domain in D order, with real task experience interleaved. Each session uses eight 128-target windows. Replace the last window every even session with uniform replay from earlier sessions. Charge 96,000 fresh and 6,400 replay targets. Every load-to-durable-save cycle must finish within 60 seconds. After reopening require ≥0.010 bpb mean improvement on disjoint future documents over both pre-session and frozen controls. Repeat at 200 and 400 sessions for longer claims.

At every domain boundary and the end, compare each earlier domain with its just-acquired loss and every cell of a separate held-out pretraining probe with its pre-learning loss, including reference material and Chinese. Worst increase ≤0.020 bpb. Separately, **no genre-language or task-language cell may regress by >0.010 bpb against its matched parent** on any seed, snapshot or panel, regardless of the aggregate.

Draw **100 fresh blind tasks after freeze for each rung and scale**, 50 multi-turn dialogues and 50 executable tasks, with 50 English, 25 Spanish and 25 Chinese tasks overall. Use unseen, substantive requests with multiple constraints and mandatory tool calls in the executable half. Retire the set after that decision. Never reuse tasks or templates across rungs, scales or panels. Score the same tasks on isolated starting, parent and post-learning clones with locked rubrics and sandboxed execution. Count first attempts only. Require coherent instruction completion, valid structured output, successful required tool calls and verified end states as applicable. Report dialogue coherence, task completion, syntax validity, tool success and end-to-end median and p95 latency including tool time. Count timeouts and omitted required calls as failures. Include failed attempts in latency statistics.

**Final task gates** apply per seed, device and panel to the same artifact used for bpb.

- Complete ≥80/100 tasks with ≥40/50 in each half and no decline in successes from start or parent.
- Achieve ≥95% valid structured outputs and ≥90% successful required tool calls.
- Finish within 60 seconds at p95 end to end.

## Binding decision rule

Resample paired source families within each genre-language and task-language cell 20,000 times with seed 71. Recompute ratios at fixed weights. On each score, seed and snapshot require a one-sided 99% lower bound on structural gain ≥0.010 bpb versus the parent and every ablation. Define U separately for each score as the maximum across seeds and snapshots of point estimates and one-sided 99% bootstrap upper bounds.

For final acceptance repeat on a second independent panel first published after all learning stops. **Both panels must pass every gate with both U values ≤0.50 bpb.** A valid miss, including an interval crossing the limit, drops the design. Missing evidence or an audit failure voids the claim. Stop promotion, publish the failure and require a new hypothesis and untouched panel before retrying.
