# R5 next — frozen checker, independent truth builder, bounded measurement

**Build only. No registered checker calls.** This is an isolated measurement
release for the repaired R5 notebook's challenged affirmative class 0,
subtype 0 CMEM seal, not a change to Core K11/K12, the readout, reservoir, or
calibration. A different candidate source/host must be independently evidenced
and qualified. `design.md` and the first cell of `../r5-next-measurement.ipynb`
are the exact attached UTF-8 bytes, including the approver's note.

## Reproducible release

- Source: readout-trial `75b254a1e91d1fdd285bbc75ac3ade81cca788e3`; all eight
  files in `reference/pins.json` are byte-for-byte the original files hashed by
  the repaired `8feed92` notebook. The vendored reference is isolated, not a
  modification to live training code. `release.py` verifies the actual upstream
  Git objects, repaired notebook's hash dictionary, snapshot bytes and design
  before sealing.
- CPython **3.12.16**, NumPy **2.3.5** with hashes in `requirements.lock`;
  Linux x86_64 with libseccomp **2.6.0**. No GPU. No external statistics package.
- `checker/manifest.json` pins the full *implementation commit* (the
  immutable commit immediately **before** generating the manifest), exact
  executable, client/adapter, projector and implementation file hashes,
  schema, runtime/dependency/producer/design pins, model bytes and threshold.
  This avoids a circular self-hash. Verify its SHA against the independently
  reported digest. `checker/mask.bin` is exactly 128 bytes; its expected SHA
  is `038c0aa2c11153c010704ebee25e02d6ee6ec69eb345bd6883ba8b72f8f99f06`.
  No model adaptation or threshold change is permitted.
- For the supported target only, a host calls
  `checker.client.offer_unrelated(target_word, observation, checker)` with a
  resident `CheckerClient(manifest_sha)`, **before** bank insertion or scoring.
  The adapter routes using the target `Word.label/subtype/inhibitory` and reads
  every `x.value(w)` for 0–1023. Byte 1 permits insertion; byte 0 rejects.
  Malformed observations, unsupported targets and missing/bad model are errors
  (never counted). The evaluator's runner uses that same client and executable.
- The dedicated checker is bootstrapped with only verified code, runtime and
  mask. A kernel seccomp allowlist must load before the READY handshake; it
  blocks all further filesystem, directory, network, process and descriptor
  accesses. Only the three pipes are inherited; stdin is fixed observation
  frames, stdout fixed decision bytes, stderr readiness/failure. Labels,
  filenames, IDs, raw input seeds/tags and bank state are never passed.
  If the platform cannot enforce isolation, do not score.

### Install / inspect (no registered run)

From the repository root with an existing CPython 3.12.16 interpreter:
```sh
python3.12 -m venv /path/outside/repo/r5-venv
/path/outside/repo/r5-venv/bin/python -m pip install --require-hashes -r r5_next/requirements.lock
sha256sum r5_next/checker/manifest.json r5_next/checker/mask.bin r5-next-measurement.ipynb
```
The release's dependency and interpreter locks are enforced. The original
upstream commits must be available locally for `release.py` rebuild checks
(fetch `experiment/readout-trial` and the repaired R5 commit if necessary);
runtime imports use the included verified reference snapshot. To independently
rebuild a manifest/mask into a NEW directory:
```sh
/path/outside/repo/r5-venv/bin/python -B r5_next/release.py \
  --implementation-commit <full-implementation-commit-from-manifest> \
  --output /path/outside/repo/rebuilt-release
```

## Custody, independent regeneration and blinding

`truthset_builder.py seal` creates a fresh 32-byte key (registered profile)
in a mode-0700 custodian directory, key mode 0600, and writes the public key
commitment **before** any random source draw. Publish the commitment; never
publish the key. `build` verifies it, draws *native* positive and background
events with the specified HMAC domain separation, witnesses exact emitter
arguments, original context, raw input seed and payload digest, and sorts each
increment by its independent order digest. A receipt, not a sampling slot or
score, provides the label after native authentication. No caches, edits or
filtering out high-overlap background draws.

`packets.bin` (runner only) is 576,000 bytes: 800 and then 3,200 records of
16-byte opaque ID + 128-byte observation. `truth.jsonl` (custodian only)
has 4,000 private source-event receipts. There are 40 then 200 cumulative pairs
per seed across 31010–31019, or 400 and then 2,000 of each class. Reject any reused
source ID/input seed (also disjoint from the model-development learning inputs
and the full development qualification panel), ID collision or order collision.
The private truth file and public packet/truth/builder hash record are sealed
before scoring. The independent `truth_audit.py` regenerates all bytes from
the custody key in a fresh process **without importing checker code**. The
public registered commitment, panel record and audit receipt are included;
private key, truth and packet data remain outside Git in separate custody and
runner locations. Keep the key and truth with the adjudicator; do not give
them to the production scorer. Preserve the escrow key across transfers.

The proposed Core evidence record is
`(schema_version, example_id, payload_digest, target_context, predicate_id, decision, evidence_version)`.
For this release the explicit predicate is "admissible as unrelated to this
target." Core can attach its own observed example/next-byte replay evidence;
a Core replay admission cannot establish either R5 truth label. This proposal
is documentation only, not a schema change to Core.

## Measurement later — disabled by default

Open `../r5-next-measurement.ipynb` in the pinned environment. Its first cell
is the exact full frozen design, and a code cell prints the verified bytes.
Configure the checkout, independent manifest SHA, pinned interpreter and
external escrow key. Only a separately authorized run should set
`RUN_REGISTERED = True`.

The fresh bounded evaluator regenerates the exact committed panel (and verifies
its hash) *inside the run's CPU cap*, audits before scoring, starts one blinded
runner/checker, commits decisions by ID, and only then launches the private
adjudicator. Look 1 scores 800 once; on undecided only, append 3,200 for look 2.
Adjudication validates all commitment bytes and complete joins before truth
access. It uses one-sided 97.5% exact Clopper–Pearson bounds (verified by
exact rational binomial tails); no floating normal approximation. Per seed
and pooled misses/poisons and clean rejects/clean are persisted. A clean reject
leaves prior recall transfer unresolved even if the checker passes. No new
readout replay, recall or other science is run.

The 360 aggregate user+system CPU-second cap covers the entire fresh evaluator,
including panel construction, audit, projection, hashing, scoring, joins,
report generation and supervisor overhead. The supervisor and children are
single-core pinned; it meters live process-group own/waited-child CPU and
exact final rusage (subreaper reaps orphan children); 10 CPU seconds are
reserved for shutdown/receipt. A conservative one-core wall backstop ensures
an accounting race cannot spend the reserve. At 50 ms/call, 4,000 calls cost
200 CPU seconds, leaving 160. A missing artifact, integrity failure, incomplete
look or budget shutdown is **ORACLE-DEPENDENT / unresolved**. Only
`run-receipt.json` is authoritative, never tentative worker counts.

## Build acceptance (separate development profile)

`acceptance.py` runs the pinned 30900–30903 model development and a completely
disjoint 30800–30809 full 4,000-call qualification; it cannot take registered
keys/seeds and emits **no registered result**. Its development-only parity
host retains the actual pinned CMEM machine, complete 10,000-update native
event storage, bank, misses, probe state and captured replay append actions.
The RAM receipt gives pre-adapter resident and peak baseline, summed
host/checker RSS high-water upper bound (conservative shared-page double
count), and incremental upper bound. The loaded checker is measured by the
exec'ed process's Linux VmHWM through its final response; wait4 child
ru_maxrss may inherit the host pre-exec RSS and is also retained as a
conservative total launch bound, not misattributed to the loaded checker. It qualifies the CPU/device and
synthetic host measured in the receipt, not an unmeasured external deployment.

```sh
/path/outside/repo/r5-venv/bin/python -B r5_next/acceptance.py \
  --manifest-sha <independently-recorded-manifest-sha> \
  --output /path/outside/repo/new-development-qualification
```
`acceptance-results.json` records every build check, including kernel-denied
truth/bank access, parity, receipt/label/packet regeneration and scripted
failures, exact boundary tests/stop/clean-reject rules, target CPU receipt,
integrated RAM and a deliberately short CPU-cap shutdown fixture.
