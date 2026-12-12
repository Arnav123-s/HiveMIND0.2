# K20c on the standalone champion architecture

This is a one-seed CPU development pilot. The immutable starting point is the
six-file P3b export of cb3909e, 5,000 steps, 12 blocks at width 768, 12 heads,
512-byte context. It shares Wave 3 geometry. The 1.9011 checkpoint was not
saved. No comparison is made against that historical score.

## Frozen pilot plan

Use seed 977. The standalone 1e560f9 overlay updates 4,608 centered row
scales on the last block. P3b's 48 binary matrices stay frozen in every arm.
K20c changes only the input to the last block. The fixed and integrated heads
share the initial draw and row scales. Fixed installs the 768-wide identity
table and drops the optimizer, as in 4d2fed6. Integrated learns every one of
589,824 bits, with signed int8 evidence, stock NS-3 BiVote, separate stochastic
rounding, 768 alpha and 768 beta values and K26 checked uint64 Adam clocks.
The anneal spans 768 ticks. The pilot uses ticks 0 through 255.

Each arm sees the first 131,073 bytes of Emma, then the first 131,073 bytes
of Persuasion from the pinned K13 archive. Each book has 16 durable sessions
of eight updates of two independent 512-target rows. The boundary byte
overlaps as context only. The ordinary standalone mode retains eight 128-target
windows, with optional replay. Both modes save the same 64-window reservoir.
Paired mode is fresh only. No test text, filename, prompt, tuning, or
retrieval enters a training step. No checkpoints are selected by test loss.

After all updates freeze, obtain eight previously unseen original English
prose samples, 513–1,200 UTF-8 bytes each, from blinded writers, split equally
by document count between fiction and nonfiction. Use once, no selection
by score. Validate all comparison pools before scoring. Reject literal 32-
or 128-byte matches on raw and normalized data and normalized character
five-gram Jaccard at or above 0.50. Use the whole two training books, Alice
and the P3b evaluation slice as comparison pools. The original FineWeb
pretraining stream is unavailable. This pilot cannot establish a complete
historical contamination audit, independent publication or certification.

Score all original bytes in native Engine B, exactly once each, at both
initialization and the final frozen snapshot. Reset at each document and
every 512 bytes. Charge 8 bits for the unconditioned first byte. All other
distributions are normalized on a revealed prefix before the target enters
the decoder. No side information. Sum FP64 negative log2 probability, divide
by total bytes. Final bpb is primary. Recompute scores and verify arithmetic
round trips independently from the raw logit receipts.

## Decision fixed before training

Advance to a full audited champion-scale evaluation only for a positive
clean bpb gain over **both** matched controls, latency within **1.08×** and
peak RAM strictly below **10,000,000,000 bytes**. Otherwise **diagnose-first**.
Measure against bare using the ratio of mean full step times, mean of matched
step ratios and ratio of mean 512-byte forward times. Record native prefill
separately. Time all 256 steps including the complete update, with durable
publication timed separately. Time 96 FP32 forward replays after 10 warmups
per placement, plus 12 native prefills after one warmup on each of three
placements. Pin concurrent workers to separate cores and rotate every 32
updates. Report the sum of worker and coordinator RSS watermarks per phase,
then the larger phase. This is a diagnostic, with no confidence interval,
deployment approval or authorization for further runs.
