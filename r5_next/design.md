# R5 next test — design (ChatGPT GPT-6.2 Astra, Power 6 of 6, fast off; new conversation, 2026-12-10 23:31 PT)
Commissioned by Revival under Lab Ruling 25. Attachments given: r4-judgment.md, the repaired R5 notebook (8feed92), the record run's decision report.

## Choice: (A) — measure the real verifier's miss rate
"Choose A. Measure the real verifier's miss rate. R5 already found 100% recall at both 1% and 3% simulated misses. The lead's 1% condition is a conservative acceptance line. The notebook never measured whether a real checker meets it."

## Arms and seeds
Freeze the production checker and its threshold. On each of 10 fresh paired seeds, 31010–31019, compare its decisions with independently established, blinded truth on the same candidates. Sample actual same-subtype positives offered as "unrelated," paired with genuine negatives from the same target population. Use independent source cases, preserve deployment context, and keep truth labels and bank scores hidden from the checker.

## Metric
m = poisons admitted / true poisons presented. Genuine negatives rejected are counted separately. Only the two looks below are taken. Each uses one-sided 97.5% exact binomial bounds, limiting the chance of a false declaration across both looks to 5% per direction.

## Preset PASS and KILL lines (designer's table, verbatim)
- Look 1 — 400 poisons + 400 clean, 40 pairs/seed: PASS this checker: upper bound ≤1% — 0 misses. KILL this checker for this readout: lower bound ≥10% — ≥53 misses.
- Look 2 — 2,000 poisons + 2,000 clean, 200 pairs/seed: PASS — ≤11 misses. KILL — ≥228 misses.

## ORACLE-DEPENDENT / unresolved rule
Stop at the first decision. Otherwise continue once, then report ORACLE-DEPENDENT / unresolved. If the checker rejects genuine negatives, report its measured m, but leave transfer of R5's recall result unresolved: R5 admitted every clean candidate. A missing frozen checker or independent truth set also leaves the mechanism parked. Neither is supplied in the attachments.

## Cost
800–4,000 checker calls, 0 GPU-hours. At 50 ms of CPU per call, scoring costs 0.011–0.056 CPU-hours. Cap the run at 0.10 CPU-hours and report unresolved if incomplete. Actual checker latency and any cost to obtain truth labels are unknown.

## Why (B) was rejected (verbatim, two lines)
"At 10% misses, a redesign must gain at least 8.33 recall points and cut the drop upper bound from 30.12 to 5 points.
If the real checker clears 1%, that redesign is unnecessary. Measuring it first requires no readout replay."

## Muse's note for the approver (not part of the design)
The design's own unresolved rule flags its key dependency: it measures a frozen "production checker" against an independent truth set, and neither exists yet as a supplied artifact — R5's verifier is a simulated miss-rate knob. If Lab approves, someone must first name what the real checker and truth set are; the design says the mechanism stays parked until they exist.
