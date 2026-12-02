# Gate 0 self-read capture

This standalone runner collects the **raw text** from the bare base, five
individual LoRA cells, and the frozen collective on the fixed held-out panel.
It does not score, invoke exam checkers, execute generated answers, judge
correctness, train, or change the generation pipeline.

## Launch

Use the pinned ik_llama.cpp server build compatible with fast_gate v1.2.4,
with `--slot-save-path` configured, `--parallel 1`, and a context size
(`--ctx-size`) of at least the longest prompt plus 1024 tokens. Slot 0 must be
available and all five LoRAs loaded but initially inactive (`--lora-init-without-apply`). Do not enable flash
attention on the repository's affected pin. Use absolute adapter paths when
launching the server, matching the resolved paths in the members directory.
Load the five GGUF adapter files in this exact order:

| ID | role |
|---:|---|
| 0 | trunk |
| 1 | sources |
| 2 | code |
| 3 | data |
| 4 | words |

The directory must contain exactly five GGUFs, each named by its role or ending
in a role after a numeric or separator prefix (e.g. `t80+g81trunk.gguf`).
The runner verifies the exact ID-to-file binding and all-off startup state
before any generation. Startup also requires a non-null served base identity
and healthy server; use optional `--base-id` to require an exact identity match.
The served identity, health result, default generation settings from GET /props,
and adapter readback are saved in `records/initial_readback.json`. The runner
requires exclusive control of global adapter selection and slot 0 for the entire run. No concurrent clients or server
restarts. Use a fresh or empty output directory.

From the repository root:

```sh
python gate0/self_read.py \
  --server http://127.0.0.1:8096 \
  --members /absolute/path/to/members \
  --exam-py training/exam.py \
  --out /absolute/path/to/fresh-capture
```

The exam is trusted Python providing `held_exam(per=3)`: 30 runtime tasks
in the repository's five-tuple format or dictionaries with id and prompt.
Only the ID and prompt are retained. No answer checker is invoked.

Each generation uses the bare prompt, seed 42, temperature 0, cap 1024,
and cache_prompt=False. Every attempt selects and verifies the adapter and
erases slot 0 before requesting a completion, including retries. A failed
erase is recorded and blocks generation. An unverified bare-base readback
aborts the run. There is at most one extra attempt per task-arm, including
a single shared retry budget across the collective's witness calls.
Only an infrastructure failure can trigger a retry. A cap hit, empty
completion, or any other completed answer is retained without retry,
regardless of its content. Completed-generation counts exclude failures,
including streams that were requested but did not finish.

The collective generates trunk and sources independently on the same prompt.
Only if both succeed and their texts differ is code called. Identical UTF-8
text selects the agreed answer; otherwise the three-way disagreement is
NO_CONSENSUS (sealed records only). If code matches either witness, its
matching text is selected. An unavailable required witness produces no
selected text, not a disagreement. The uncalled code witness is recorded as
null in the sealed record.

The runner independently audits the capture routing against the frozen rule:
outside the byte-disagreement subset, selected text must equal both witnesses;
inside it, selected text must equal the matching witness, or be empty if all
three differ. It also checks that code was only called when needed. The
per-task pass/fail, disagreement status, selected text, route and witness
records are written to `records/collective.jsonl` only. Missing witnesses are
marked not evaluable for the frozen rule; the audit verifies the empty
infrastructure outcome instead. An inconsistent route or selection aborts
before a grading commitment. This is a capture-integrity check, not scoring
or an assessment of answer quality.

## Reading protocol

1. The operator (not the reader) may watch cumulative task,
   completed-generation and failure totals, printed after each task (or at a fatal base-readback failure). Wait for the
   printed mapping SHA-256 and records manifest SHA-256, saved in
   `MAPPING_COMMITMENT.txt` and `RECORDS_MANIFEST_HASH.txt` respectively.
   The reader must not see the console progress output. Cards are staged in
   `blinded.partial/` and renamed to `blinded/` only after the mapping
   commitment is written. An aborted capture must not be handed to the reader.
2. Give the lead reader **only** `blinded/`. Each opaque filename is fresh
   per task. Each answer JSON contains only task ID, prompt and raw output.
   Every output is a string. No-consensus and unavailable outcomes appear
   as ordinary empty output strings, indistinguishable from a completed
   empty response. The identical index groups the displayed bytes, including
   empty strings, without any routing or retry metadata.
3. Read and lock scores externally before opening `mapping/` or
   `records/`. The runner never performs this step.
4. Verify `sha256sum mapping/mapping.json` against the printed and saved
   commitment, then reveal the labels in `mapping/` and the witness/routing
   and attempt records in `records/`. Verify `sha256sum records_manifest.json`
   against its saved and printed hash, then verify every record against the
   manifest (keys are paths relative to `records/`, values are SHA-256 hashes).

The shuffle uses a fresh random seed recorded only in the sealed mapping.
The runner does not redact or transform prompts or model text, even if they
mention a role. Blinding removes runner-added role metadata, not information
present in the task or generated text itself.

The sealed operator records directory includes initial identity readback,
a JSONL request/attempt ledger, and opaque attempt files retaining partial
failed streams as well as successful text. Rows blocked before a completion
are explicitly marked `generation_requested: false`. Every attempt has the
effective prompt SHA-256, the actual cache_prompt argument, a
`slot_erase_confirmed` flag (set only after the audited client validates its
acknowledgment), a combined `clean_context_confirmed` flag, and a
`generation_completed` flag. The runner cold-erases on every attempt, not
just transitions. Missing clean-context confirmation is an infrastructure
failure with a recorded diagnostic, not a completed generation. No explicit label-to-arm
table is written there, but the required server paths/IDs, chronological
requests and diagnostic details can reveal identities; **never give records
to the blind reader**. Sealing here means separating the directories and
restricting them to the local owner, not encryption or an access-control
boundary against that owner.

The supplied client is unmodified in behavior: it derives finish from the
predicted-token count (cap/eos), defaults absent token counts to zero, and
decodes HTTP SSE as UTF-8 with replacement. Consequently the byte comparison
is over the captured text encoded as UTF-8, not original HTTP wire bytes.
The readback requires all five bound paths even when no adapter is active;
a server reporting only the active subset is incompatible. The client does
not return the raw erase acknowledgment after validating it; the confirmation
flag therefore records successful validation by the client, not a new server
probe. The cache flag records the value sent by the client, not a separately
observable server-internal KV state.

The client provenance diff against fast-gate v1.2.4 (`723f223`) is complete.
The supplied, checksum-verified excerpt of `fast_gate.py` (lines 540-1078)
contains the authoritative server-client block; its header, diagnostic helpers,
and `LlamaServerClient` are reproduced verbatim in this runner. The diff
found no behavioral divergences; only omitted documentation/comments and
formatting were restored. No runner-specific client adaptations remain.

- Full `fast_gate.py` SHA-256 (supplied):
  `c9417de13e42ef74bc4b042f4a0e7b629e833f387d4ac0b0229e283e6e27ba2d`
- Excerpt SHA-256 (verified, 539 lines, 28,076 bytes):
  `4830018940cbb74ea57694e832b40623d885d3f774e7db9b589de39372c759d5`

Non-dict or null stop-frame timings raise `InfraError` in the source and
runner alike; only missing timings or absent token counts default to zero.

## Tests

```sh
python -m pytest -q tests/test_gate0_self_read.py
python -m pytest -q tests
```

Tests stub HTTP, not the audited client. No live model, training, or
networked exam run is required.
