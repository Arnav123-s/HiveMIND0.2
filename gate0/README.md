# Gate 0 self-read capture

This standalone runner collects the **raw text** from the bare base, five
individual LoRA cells, and the frozen collective on the fixed held-out panel.
It does not score, invoke exam checkers, execute generated answers, judge
correctness, train, or change the generation pipeline.

## Launch

Use the pinned ik_llama.cpp server build compatible with fast_gate v1.2.4,
with `--slot-save-path` configured, slot 0 available, and all five LoRAs loaded
but initially inactive (`--lora-init-without-apply`). Do not enable flash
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
before any generation. It requires exclusive control of global adapter
selection and slot 0 for the entire run. No concurrent clients or server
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
Successful text is never regenerated as part of a retry.

The collective generates trunk and sources independently on the same prompt.
Only if both succeed and their texts differ is code called. Identical UTF-8
text selects the agreed answer; otherwise the three-way disagreement is
NO_CONSENSUS. An unavailable required witness produces no selected text, not
a disagreement. The uncalled code witness is recorded as null.

## Reading protocol

1. During capture, watch only the count-only progress messages. Wait for the
   printed SHA-256 commitment and `MAPPING_COMMITMENT.txt`; an aborted run
   does not produce a completed commitment.
2. Give the lead reader **only** `blinded/`. Each opaque filename is fresh
   per task. Each answer JSON contains only task ID, prompt and raw output.
   JSON null means no selected text (distinct from an empty completion).
   The reader should not invent text for null entries. The identical index
   lists groups of byte-identical available text per task and allows one
   reading per group.
3. Read and lock scores externally before opening `mapping/` or
   `records/`. The runner never performs this step.
4. Verify `sha256sum mapping/mapping.json` against the printed and saved
   commitment, then reveal the labels and collective witness/routing record.

The shuffle uses a fresh random seed recorded only in the sealed mapping.
The runner does not redact or transform prompts or model text, even if they
mention a role. Blinding removes runner-added role metadata, not information
present in the task or generated text itself.

The sealed operator records directory includes initial identity readback,
a JSONL request/attempt ledger, and opaque attempt files retaining partial
failed streams as well as successful text. Rows blocked before a completion
are explicitly marked `generation_requested: false`. No explicit label-to-arm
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
a server reporting only the active subset is incompatible. The pinned
commit was unavailable in this checkout; the client was transcribed from
the supplied v1.2.4 text, restoring chat-escaped Python syntax.

## Tests

```sh
python -m pytest -q tests/test_gate0_self_read.py
python -m pytest -q tests
```

Tests stub HTTP, not the audited client. No live model, training, or
networked exam run is required.
