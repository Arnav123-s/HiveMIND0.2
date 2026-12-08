# BiVote 340M: preflight / timing pilot

**Status: implementation and offline smoke; owner reports a single-T4 timing
pilot at 11.4 s/step and exact reload. The updated runner has not been
independently tested on T4 or the production corpus.**

The branch is isolated from the existing Hive generation loop. The implementation
imports the existing binary chassis `../train.py` from base commit
`0cd3bd0687e9bd9607ba0c4e1a1dcfca6385c596` (chassis-step-profiling).
The source calls this locked shipping BiVote/NS-3/alpha-beta recipe. We did not
find an authenticated run record for 1.9011 BPB, so champion seed, precision,
fast flags and annealing schedule are not independently confirmed.

## Shape, recipe, budget

12 blocks, 1536 width, 24 heads of 64, rotary context 1024, 256 UTF-8 byte
tokens, tied floating token embedding/head. QLinear weights are bits plus
per-output-row alpha/beta; dense Route A weights are installed for forward and
backward. No FP master optimizer for projection weights. The shared embedding
and LayerNorms are trained with AdamW, as in the source chassis.

- 339,738,624 binary projection weights; 393,216 tied vocabulary elements;
  76,800 normalization parameters. Model total **340,208,640**.
- Alpha/beta: 331,776 additional trainable row scalars; total including them
  340,540,416. Initial inference artifact measured 45,729,401 bytes (torch
  serialization, packed projection bits + row scalars + shared tensors).
- Global step: 12 sequences, 12,288 predicted bytes. 16,384 steps = 201,326,592
  predicted bytes. Milestones 4,435/8,192/12,288/16,384.
- Margin gate always on; the source constants are checked against literal
  values at every step/restore. Detached margin ramp 2 to 5, floor .05,
  rho reference .25, compensation floor .35. The compensation is computed
  from whole-global-batch mean gate mass. Projection gradient uses global
  **mean**, NS-3 after global reduction, per-row RMS, clipped votes, stochastic
  int8 counter update, gamma=.98 (effective gamma=1-s*(1-.98)), tau=64,
  reset to ±32 only on a crossed threshold. No fixed reset window; EMA-like
  half-life at s=1 is ~34 steps and at s=.35 ~99 steps, absent other effects.
- 12 -> 1.5 eta ramp over planned 16,384 steps, not the pilot length;
  governor >1.5% flip fraction multiplies eta by .85; <1e-5 after 20% progress
  multiplies eta by 1.05. Original alpha/beta recalibration and AdamW unchanged.
- FP32 forward/backward and unbatched NS3 are conservative choices. With two
  ranks each accumulates six one-sequence losses, divided by 12; collective
  sum before the updater. With one rank it accumulates all twelve losses with
  the same divisor; reduction is the identity. No per-rank thresholding.
  Deterministic PyTorch mode on.

## Stage and freeze the real corpus

Use one dedicated writable root under `/kaggle/working` for both phases.
Reserve space for fetched source files, normalized raw JSONL, prepared shards,
the dedup database, and any raw shards rewritten during held top-up. The
read-only `/root` area is not needed. Use `stage.py` with a reviewed source
plan (JSON), pinned to exact Hugging Face commit SHA and explicit file
listing. Do NOT use moving `main` dataset links.
Shape of each source entry:

```json
{
  "sources": {
    "edu": {
      "repo": "HuggingFaceFW/fineweb-edu",
      "revision": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
      "files": [
        {"path": "sample/10BT/000_00000.parquet", "split": "train"},
        {"path": "sample/10BT/001_00000.parquet", "split": "train"},
        {"path": "sample/10BT/002_00000.parquet", "split": "train"},
        {"path": "sample/10BT/003_00000.parquet", "split": "train"},
        {"path": "sample/10BT/004_00000.parquet", "split": "train"},
        {"path": "sample/10BT/005_00000.parquet", "split": "train"},
        {"path": "sample/10BT/006_00000.parquet", "split": "train"},
        {"path": "sample/10BT/007_00000.parquet", "split": "train"},
        {"path": "sample/10BT/008_00000.parquet", "split": "train"},
        {"path": "sample/10BT/009_00000.parquet", "split": "train"},
        {"path": "sample/10BT/010_00000.parquet", "split": "train"},
        {"path": "sample/10BT/011_00000.parquet", "split": "train"},
        {"path": "sample/10BT/012_00000.parquet", "split": "train"},
        {"path": "sample/10BT/013_00000.parquet", "split": "held"}
      ]
    },
    "code": {
      "repo": "codeparrot/github-code",
      "revision": "b5661e6b17396364b2bcf8e68977b0d28e1ebd19",
      "files": [{"path":"<actual upstream file>", "split":"hash"}]
    },
    "math": {
      "repo": "HuggingFaceTB/finemath",
      "revision": "<40-character commit SHA>",
      "files": [{"path":"<actual finemath-4plus file>", "split":"train"}]
    },
    "science": {
      "repo": "allenai/peS2o",
      "revision": "636a503e44a3ca1b58e01fb61eab0825cd574de0",
      "files": [
        {"path":"<actual v2 train file>", "split":"train"},
        {"path":"data/v2/validation-00001-of-00002.json.gz", "split":"held"}
      ]
    },
    "arxiv": {
      "files": [{"path":"arxiv-fulltext-00.jsonl", "sha256":"<file SHA256>", "split":"hash"}]
    },
    "rfc": {
      "files": [{"path":"rfc-fulltext-00.jsonl", "sha256":"<file SHA256>", "split":"hash"}]
    }
  }
}
```

This is a **schema illustration, not a runnable plan**. Include every edu
shard 000–013 (013 held). At the pinned FineWeb-Edu revision above, the
files are `sample/10BT/NNN_00000.parquet`; the validator also accepts
`sample-10BT/train/NNNN.parquet` with the same shard IDs and split rules.
List all selected math shards with final held, peS2o v2 training and official
temporal validation, pinned code source files, and sufficient local full-text
archives of crypto-topic cs.CR papers (categories field required) and IETF
RFC texts, not abstracts alone. Files should yield
`text`, `content` or `code`; code rows need language or filename extension.
Four or more nonempty train files per source pool required. Code and crypto
held split: the existing draw (first eight hex digits of document SHA256,
modulo 1000 == 0) is preserved. For code and combined crypto, top up to
`MIN_HELD_DOCS = 200` distinct raw document hashes or a quarter of the
domain's rows (whichever is smaller, with a target of at least one when
nonempty). Promote the smallest eligible full SHA256 hashes; preserve at
least four usable train shards per pool (where available) and promote at
most a quarter of each training pool's rows, so tiny or highly duplicated pools may have a
lower attainable minimum. The observed 955-row crypto pool can target
200 held documents while retaining roughly 79% for training. Explicit
shard-based holdouts remain unchanged. Preparation still filters and
deduplicates held first, so actual prepared document counts may be lower.
Missing or empty pools fail with the split and domain in the error.
The plan requires exactly six sources: edu, code, math, science, arxiv, rfc. Remove the previous
`primus` entry: Primus-Seed is access-gated, and no Primus credentials or
downloads are needed. The crypto mix remains 60% arXiv cs.CR, 25% IETF RFC,
15% applied. Applied crypto comes exclusively from the same pinned
`codeparrot/github-code` files: allowed-language rows matching the existing
CRYPTO markers in the path or first 4,000 text characters are routed to
applied (or held crypto), not duplicated in ordinary code. Select enough
code files to yield at least four nonempty training shards in both pools
after filtering and deduplication. Marker coverage is not validated on the
real source datasets. Code languages Python/C/C++/Rust/Shell; drop >200
character lines, heuristic generated-file markers in first 4000 chars.

Each file may additionally pin its exact byte length as `"size": 12345`
(or `size_bytes`) and its content `sha256`. For remote files without a
size pin, phase 1 obtains the expected length from the pinned Hub resolve
endpoint (including LFS linked size). Local arXiv/RFC files are read relative
to the plan, as before, and must have the original SHA-256 pin. Verification
receipts record the length and SHA-256 of every downloaded/copied file without
modifying the input plan or adding fields to the corpus manifest.

```sh
ROOT=/kaggle/working/bivote340-corpus
PLAN=/kaggle/working/source-plan.json
mkdir -p "$ROOT"

# Dependencies: requests, pyarrow, zstandard, numpy (normally present on Kaggle).
# If installation is needed, keep even pip caches and temp files in this root:
# mkdir -p "$ROOT/tmp" "$ROOT/cache/pip"
# TMPDIR="$ROOT/tmp" python -B -m pip install --cache-dir "$ROOT/cache/pip" \
#   --target "$ROOT/deps" requests pyarrow zstandard numpy
# export PYTHONPATH="$ROOT/deps:${PYTHONPATH:-}"

# Phase 1 — Internet on. Re-run the identical command after a failure.
python -B -m training.experiments.bivote340.stage fetch "$PLAN" "$ROOT"

# Phase 2 — Internet may be off; does not import datasets or the Hub.
python -B -m training.experiments.bivote340.stage stage "$PLAN" "$ROOT"
```

Use `-B` to prevent Python bytecode-cache writes in the repository. Both
phases override HF_HOME, Hub/datasets/Xet and XDG caches, and temp/SQLite
directories beneath the root. Do not change the plan or run two writers
against the same root. For a different ordered plan, use a new root.

* `sources/<source>/<file-index>/` holds the exact source bytes,
  resumable `.part` files and `.verified.json` receipts. Completed files
  are verified locally on repeat fetches (no remote lookup or transfer).
  Interrupted HTTP transfers resume via Range; a server that ignores Range
  safely restarts that file. Local archives are copied and digest-checked.
* Stage first verifies **all** fetched files locally. Parquet is streamed
  with PyArrow; JSON/JSONL and compressed JSON are read directly. There are
  no Hub lookups, no remote data loader, and no live network dependencies.
  Missing/corrupt source files fail closed; run fetch again to repair them.
* `.stage/files/` contains per-source-file normalized shard checkpoints.
  Only atomically completed, size- and SHA-256-verified shards for the same
  source bytes are skipped. An interrupted file is regenerated; verified
  earlier files are reused, even if global finalization was interrupted.
  The global held top-up and held-first dedup/filter preparation still run
  in original plan order. If killed during that finalization, repeat stage:
  it rebuilds the global step, not the source-file staging. Hard links
  avoid duplicating unchanged raw checkpoints; the held top-up rewrites
  only the files it already would have rewritten. Repeating a completed
  stage verifies and reuses its finalized spec, raw files and manifest
  shards without rerunning preparation.
* Keep the whole root until the manifest is complete; the prepared directory
  is published only after successful preparation. A legacy output lacking
  recovery receipts cannot be safely resumed in place; choose a fresh root.

Output `$ROOT/prepared/manifest.json` and paired immutable JSONL shards.
The raw `$ROOT/spec.json` and raw shard filenames retain their previous
layout. All checkpoint/transfer receipts are separate from the corpus spec,
manifest and reports.
Held docs are processed before training docs; sha256 of cleaned UTF-8 document
is dedup key; no near-duplicate or substring guarantee. Freeze all held data
before training; source paths and digests are in the manifest. Attach the
prepared directory as Kaggle input. Real corpus availability and schemas
remain unverified: network policy denied the source sites.

**Filter interpretation:** a candidate span is a maximal non-whitespace UTF-8
byte run over 64 bytes; remove if hex or Base64 alphabet fraction >.6, OR byte
Shannon entropy >5.2. A literal arbitrary substring interpretation would also
remove normal multiword prose since Base64 alphabets include A-Z/a-z. This
interpretation is an assumption that needs owner confirmation. Short or
space-separated ciphertext may escape it: no semantic ciphertext guarantee.
Stats and redacted audit context are saved; sample classification needs human
review on real corpus. No data text is printed in per-step logs.

## Smoke

```sh
python -m training.experiments.bivote340.fixture /tmp/b340-fixture
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m training.experiments.bivote340.run --mode smoke \
  --manifest /tmp/b340-fixture/prepared/manifest.json --out /tmp/b340-smoke
python -m pytest -q -s tests/test_bivote340.py tests/test_bivote340_stage.py tests/test_bivote340_fetch.py tests/test_binary_train.py
# Corpus infrastructure smoke only (36 tiny files over all six sources):
python -m pytest -q -s tests/test_bivote340_stage.py::test_real_offline_kill_restart_smoke
```

The fixture is explicitly prohibited from pilot/full. The two-rank CPU smoke
has 2 layers, width 32, context 32, 4 heads, 16 reservoir slots/domain; runs 16
steps including exact step10 and final reload, and three-step continuation.
The actual collective probe uses 12,288 supervised toy positions, tests gate
mass and reduction before updates, and forces threshold crossings through the
real updater. It executes before the production pilot on GPU too.

## Colab / Kaggle timing pilot

Open `pilot.ipynb`, select one T4 in Colab or GPU T4 x2 in Kaggle,
and enable Internet. Attach the prepared production manifest; notebook uses
only the bounded 30-step pilot. No full run is scheduled. It checks the
expected T4 device(s), frozen file hashes, production
shape, exact resume and rank consistency. Timings include data loading,
global gradient reduction and updater; save/reload and eval separately. First
10 steps and step10 continuation proof excluded from sustained step times.
Peak CUDA allocated and reserved include proof/reload/evaluation. The
reported full budget assumes 12-hour sessions (editable), actual checkpoint
cadence and one eval; excludes data staging, network upload and additional
session restart overhead. Evaluation uses the fixed target budget described below.

## Resume and storage

Every step has fsynced JSONL (batch SHA, domains, loss, margin rho, compensation,
flip counts and tokens). A checkpoint holds packed bits, alpha/beta, all
shared parameters, evidence, AdamW, layer governor state, updater RNG, host
and device RNG per rank, reservoir, shard positions, pending bytes, pass
permutations, accounting and step. Pointer is atomically replaced only after
payload is durable and SHA256 calculated. Replay from latest pointer; existing
journal records are checked before being marked replayed. Restore with the
same world size and corpus; for example `--resume auto` or `--resume step10`.
No checkpoint from untrusted origin should be loaded (pickle payload).
When `--checkpoint-repo` is set, permanent milestone uploads commit payload,
pointer and journal together to an existing private Hugging Face model repo,
using the owner's provided credential. Alternatively, use `--durable-out`
only when `--out` is on a persistent mounted filesystem (e.g. Google Drive).
This flag is an operator assertion, not a mount or durability test. Session
boundary saves rolling state; only completion creates `final.json` and
`inference.pt`. The final checkpoint and inference file (with SHA256 receipt
`inference.json`) are saved before scoring, even if scoring subsequently fails.
If a private checkpoint repo is configured, the final upload includes both.
The exact checkpoint reload/continuation checks remain. Do not reuse the pilot
output directory for a full run.

A full run is explicitly opt-in. Single-T4 Colab launch (mount Drive first,
and adjust the manifest path to your prepared corpus):
```sh
python -m training.experiments.bivote340.run --mode full \
  --manifest /content/drive/MyDrive/bivote340-corpus/prepared/manifest.json \
  --out /content/drive/MyDrive/bivote340-full --durable-out --run-minutes 600
```
In a subsequent session, repeat from the same checkout with `--resume auto`.
Never point `--durable-out` at ephemeral `/content` storage. An independent
private checkpoint repository remains supported (and is an additional backup).
The original two-T4 launch remains supported:
```sh
# For the owner only AFTER judging the real pilot.
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m training.experiments.bivote340.run --mode full \
  --manifest /path/to/prepared/manifest.json --out /path/to/new/full-run \
  --checkpoint-repo owner/private-checkpoint-repo --run-minutes 700
```
Resume a new notebook only with the same world size, payload, matching pointer,
journal and manifest. Rolling saves inside ephemeral notebook storage may be
lost if that runtime is destroyed without reaching the boundary upload;
replay from offsite milestone is then necessary. No code inspects, disconnects or terminates other
sessions.

## Evaluation

Each scoring call consumes exactly **8,192 predictable UTF-8 bytes (tokens)
per domain**, 40,960 total. The deterministic manifest-order document-prefix
sample stops at the budget (truncating the last document exactly), excludes
each document's first byte, skips empty/one-byte documents, and never counts a
synthetic delimiter. Insufficient held bytes fail closed. The budget is about
3.3 global training batches of target bytes, small enough to avoid a full held
sweep even with overlapping context scoring. Smoke uses 64 bytes/domain for
its tiny fixture. The immutable manifest and order make the sample identical
across calls; this prefix is not a random or representative corpus-wide sample.
Context test uses identical target blocks (max 128), preceding tokens bounded
by respective 512 or 1024 windows, never crossing document boundaries; per-doc
scores, per-domain mean loss in nats/BPB and paired difference are written
in evaluation.json (including token budget and sample policy). The standalone
val_edu 512 non-overlap score uses the same byte denominator, with a fresh
window at each block. Champion held-tail vs new shard 013 means comparison is
not a paired replication of 1.9011. Five-way metric is pooled bits / bytes,
not a mean of domain BPBs.

## Known limitations / stop criteria

- Real source plan, corpus staging, crypto filtering rate/audit and T4
  measurements of this updated runner have not been independently verified.
  Do not call the CPU measurements a GPU pilot.
- Source corpus revisions and field mappings need actual source verification.
- Training packs may cross document delimiters (one newline per doc), as in
  the original byte stream; eval never does.
- Exact-resume assertions are hardware/software/backend-specific. FP32
  deterministic mode may expose unsupported CUDA kernels or memory limits.
- The repo-wide suite has existing collection errors because legacy archived
  workflow/report paths are absent on the base branch; focused binary tests
  are the relevant verified evidence.

## Experimental rectangular evidence preparation (off by default)

Pass `--rectangular-fold` to the runner to enable INT8 table quantization
and coupled fixed-point Gram-space NS-3 **only for nonsquare projections**.
Keep the same flag when resuming a run in place. No flag means the original
unbatched FP32 NS-3. The pinned recipe, counter update (including gamma .98),
row RMS, stochastic rounding, threshold, reset, governor and alpha/beta
updates are shared unchanged; only the evidence preparation is substituted.

**Important discrepancy against the design brief:** at base `bc89aae`,
the implemented NS round is quintic, not cubic (three FP32 products per
round, nine per matrix in the existing path):
`M = aI + bG + cG²`, `X' = MX`. With both `P' = MP` and
`G' = MGMᵀ`, the pruned schedule is **nine** small matrix products,
not six (three squares plus six coupled-recurrence products). Round 1:
`G², MG, (MG)Mᵀ`; round 2: those three plus `MP`; round 3:
`G², MP`. No terminal Gram or initial identity products are computed.
The unpruned variant needs twelve small products. Dropping any of the three
squares would change the locked polynomial. The actual 12-block model has
12 square, 12 fused-QKV (4608×1536) and 24 MLP rectangular projections;
the latter two groups use the fold. No QKV splitting or architecture change.

The quantized table has one scale; the raw Gram is INT32 and its trace
recovers the independent Frobenius normalizer (including the original
epsilon). Gram and multiplier products are stored as scaled INT16, rounded
nearest-even on every requantization. To compute an exact INT16 dot on T4,
two signed INT8 limbs per operand are packed into one block INT8 GEMM,
whose four INT32 blocks are combined in INT64 before scaling. The final
multiplier is requantized to INT8 and applied once to the INT8 table.
This is a correctness-first implementation; T4 speed and training quality
are **not established**. The packed limb products increase arithmetic and
temporary storage, and large or ill-conditioned gradients may cause
quantization error; the CUDA path requires supported INT8 matmuls.

One-step replay using actual BiVote arithmetic (no acceptance threshold):

```sh
python -m training.experiments.bivote340.prescreen --fixture
python -m training.experiments.bivote340.prescreen --record recorded.pt --device cuda
```

The recording is a tensor-only PyTorch dictionary with `evidence` (raw
FP32 gradient, before NS-3), `counters` (starting INT8), `bits` (starting
0/1 UINT8) and optional `margin_scale`, `done`, `eta_mult` and
`updater_rng` (state for the same device type, defaults to the recipe's
initial updater RNG). The harness reports agreement across **all** weights,
flip counts in both arms, disagreement count, and largest absolute
post-reset counter deviation among disagreeing weights (null if none).

Paired benchmark on one T4, from an existing **single-rank** checkpoint
and the exact manifest it was trained with (do not use an active rolling
checkpoint):

```sh
CUDA_VISIBLE_DEVICES=0 python -m training.experiments.bivote340.benchmark \
  --manifest "$MANIFEST" --checkpoint-dir "$CHECKPOINT_DIR" --tag step10 --steps 30
```

Both arms restore the same checkpoint, partition, stream and updater/host
RNGs; batch hashes must match. Wall-clock is measured from the restored
state until 30 additional training steps have completed (device synchronized),
excluding checkpoint load and held-out evaluation. Output contains wall time
and held-out pooled and per-domain BPB for each arm. Current arm runs first,
so repeat in separate sessions if measuring timing variance. No checkpoint
or journal is modified. The original recipe's 8192 held-out targets per
domain are used by both arms.
