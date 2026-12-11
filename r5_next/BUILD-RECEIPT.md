# R5 next build receipt — NOT RUN

**Build acceptance: PASS (all four specified groups). Registered measurement:
NOT RUN (zero registered checker calls; no measured miss rate or verdict).**

Scope: challenged affirmative class 0, subtype 0, native synthetic CMEM
candidate source in the repaired R5 fixture. The original design bytes are
frozen (SHA-256 `84f412eb31e9656c2f681dbb5ab616b3d8bbf6b7f4a68e3fbb3e3bd6e0c442ec`) and reproduced exactly in the first
notebook cell. Its default-off code cells were smoke-tested without a launch;
the committed notebook has no cell execution counts or outputs.

## Seals and public receipts

- Full implementation commit: `7a51f37eb60e4cd745e56b46c960a50b28df0c54`.
- Readout producer commit: `75b254a1e91d1fdd285bbc75ac3ade81cca788e3`. All eight repaired
  notebook module hashes matched that commit and the copied reference files.
- Repaired notebook commit: `8feed926662ffa1f89b3ef5eb18e13b4796a8c7a`.
- Manifest SHA-256: `5078bcee2dbfb6594648ae352135a3ae95adaed9243e07c20afae0a70cb0c83f`.
- Mask SHA-256: `038c0aa2c11153c010704ebee25e02d6ee6ec69eb345bd6883ba8b72f8f99f06` (48 affirmative learning examples at
  30900–30903; 16 wires; 128 bytes). Rebuilt manifest and mask matched byte for
  byte. Threshold 12 frozen.
- Registered key SHA-256 commitment: `4c23aba3230ee8a139731b68f6ba72cde7edeb836cd5c9361da6231419facd77`.
  The manifest, acceptance results and key commitment were published to the
  requested remote branch at commit `7bf5c7484ad9ba2ff840d2e85adec8df85a16e1d` **before** any registered native
  source draw. The key itself is not committed.
- Panel record SHA-256: `8718b0b0bd8363c6df6a198d6cc1ac1a6f01612c132bcbfb1fa045264be87b6d`.
  `registered-audit.json` PASS: independent native regeneration of both
  files, 4,000 unique opaque IDs, 4,000 unique source IDs and underlying input
  seeds, disjoint from all 4,288 model-learning/qualification sources.
  Both look increments passed exact quotas and one-to-one joins. The auditor
  did not load the checker.

Private artifacts (NOT in Git): the custodian's `sealed-key.bin` (32 bytes,
SHA-256 above) and `truth.jsonl` (4,000 receipts) are in the private
adjudicator custody directory, and the separate runner's `packets.bin`
contains 4,000 records / 576,000 bytes. Their public hashes:

| Private file | SHA-256 |
|---|---|
| runner/packets.bin | `73de93636a1cbc002c0ac8614a332043ac91bc9cf6e13dc1f7d638239bbc335f` |
| custodian/truth.jsonl | `0ede3d150321cb4bfc876626279a474a0fa5155ae852fdea6e8364d30c0d8688` |

Look 1: 400 + 400 (40 pairs per seed). Look 2 cumulative: 2,000 + 2,000
(200 pairs per seed), seeds 31010–31019. No decision or accuracy files for
these cases were created.

## Acceptance results

Full detail: `acceptance-results.json` (the exact executable acceptance
script output) and `registered-audit.json` (registered **construction audit
only**, not scoring).

| Gate | Result / evidence |
|---|---|
| Production parity and isolation | **PASS.** All 4,000 disjoint development cases matched inlet vs evaluation bytes and decisions. All 1,024 wires read at offer and one-hot layout passed; 11 bits ADMIT, 12 REJECT; wrong size/type, unsupported context, absent mask and truncated frame all error without decisions. 4,000 reordered/re-ID'd cases with flipped shadow sidecars gave the same decisions. Kernel denied truth directory/file and bank access (EPERM). |
| Evidence and determinism | **PASS.** Rebuilt manifest/mask and development panel byte-identical; independent escrow audits of development and registered panel regenerated source receipts, labels and packet hashes without checker imports. Every scripted corruption (payload, rehashed label, rehashed receipt, duplicate/rehashed ID, incomplete panel, wrong key), ID/order collisions, source reuse, incomplete committed look and wrong release failed closed before unblinding. |
| Decision logic | **PASS.** Look 1 0 PASS, 1/52 undecided, 53 KILL; look 2 11 PASS, 12/227 undecided, 228 KILL. Numeric one-sided 97.5% exact binomial bounds agreed with integer-tail checks; first-decision stop, second undecided unresolved, incomplete look refused. Scripted zero-poison-miss/one-clean-reject join measured m separately and transfer stayed unresolved. |
| CPU receipt | **PASS.** Full dev-only 4,000-call pipeline on INTEL(R) XEON(R) PLATINUM 8573C with CPython 3.12.16, one pinned CPU, 0 GPU, including draws, projection, audit, hashes, scoring, joins, reporting: **9.022990 aggregate user+system CPU-seconds** (< 360). Checkpoints 800/4,000; one thread per child; no early exit in cost-only profile. 10 s shutdown reserve. Short 1.5 s cap fixture stopped/reaped its busy child tree at 1.167777 CPU-seconds. At 50 ms/call, design 200 CPU-s scoring leaves 160. |
| Integrated resource gate | **PASS on tested synthetic-host CPU/device.** Native CMEM host with 10,027 words, 1,024 bank rows, complete native 10,000-update event storage and 651,371 captured replay actions resident. Baseline 279,552,000 bytes; loaded integrated peak upper bound 301,748,224 bytes; incremental bound 22,196,224 bytes ≤ 67,108,864; conservative integrated launch upper bound 560,685,056 bytes < 10,000,000,000. Post-exec loaded VmHWM prevents attributing inherited parent RSS to the checker; raw inherited-child rusage is retained in the whole-host bound. |

Registered construction and independent audit consumed approximately 3.773
and 3.666 aggregate CPU-seconds respectively, with no checker calls. The
authorized later evaluation regenerates and audits those byte-identical
artifacts **inside** its own 360-second process-tree budget.

## Scope / repository test status

No K11/K12, live training, reservoir, workflow, or Core schema code changed.
The only existing file touched is the claim note in `docs/AGENTS.md`. The
evidence-record format is a **proposal only** in the isolated release README.

The ordinary `python -m pytest -q tests` was attempted, exit 2 during
collection: `test_gate_split.py`, `test_hours.py`, `test_slice_deadline.py`
require the absent `.github/workflows/grow.yml`; `test_talk_saved.py` needs
the absent `training/reports/retained-skills/work-order-cases.json`.
Both files were already absent at the repaired notebook base; the unchanged
original checkout reproduced the same four collection errors (1151 tests
collected, exit 2). No unrelated fixtures or code were altered and no
repository-wide passing result is claimed. All R5 build acceptance groups
above passed independently.

`SHA256SUMS` lists the exact repository bytes of all created public files
(except the checksum list itself) and the touched claim note. From repo root,
`sha256sum -c r5_next/SHA256SUMS` checks copies. Use the public registered
seal and private escrow separately; never expose the key/truth to the checker.
