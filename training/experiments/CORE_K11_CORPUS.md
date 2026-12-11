# K11 — immutable public corpus registration (data only)

**SOURCE PIN COMPLETE; ASSIGNED SOURCE DOCUMENTS AND BYTE OCCURRENCES CERTIFIED DISJOINT. NO TRAINING.** The new Core order authorizes a fixed public corpus while the spec amendment is drafted. This supersedes only the missing-source portion of the historical STOPPED preflight; that preflight, its pinned one-cell notebook, training code, and v2 decision thresholds stay unchanged. A model run remains on hold.

## Release and provenance

FineWeb-Edu was checked first. The Hub metadata and parquet registry requests returned CONNECT 403; the permitted metadata connector identified the corpus but did not return a verifiable fixed revision and shard manifest. Rather than claim an unverified hash, use the public **NLTK Project Gutenberg Selections** (`gutenberg` package, English selected literary works, upstream package XML declares public domain). The corpus release is the exact Git revision of [`nltk/nltk_data`](https://github.com/nltk/nltk_data/tree/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora):

- Revision: `550b6625bcef1f2abff2ff770a5a0d272c9c6b2a` (`gh-pages` head when registered, now immutable SHA).
- Archive: `packages/corpora/gutenberg.zip`, 4,251,829 bytes; SHA-256 `2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611`, Git blob `f99e4d857456daefc5ae075d10bdde5f57083a9c`. The repository tree independently returned this blob and size at the revision; downloaded bytes match both hashes, and ZIP CRC checks pass.
- Metadata: `packages/corpora/gutenberg.xml`, SHA-256 `c55ce954c5651299558f4419551844424b79b2d0074f3b9faf102e317ce4e3c9`, Git blob `439c04f96d082ea50308dbde1fbb1292aefc3434` (public domain declaration). The archive README identifies the underlying Project Gutenberg etexts and describes the upstream header removal.
- Upstream has one archive containing **18 separate `.txt` document members** and a README, no official train/eval split. Here each original text member is a document shard; `core_k11_corpus_manifest.json` lists **every original text member** in its ZIP central-directory order, size, SHA-256, CRC, and structural eligibility. This is not a claim of 18 upstream parquet shards. The selected three are strict UTF-8 English; use exact decompressed bytes, without changing characters, adding separators, transcoding or appending new labels.

## Assignment, fixed before any scoring

Choose `.txt` members that decode strictly as UTF-8 and are at least 264,192 bytes (enough last-eighth space for 32 disjoint 1,024-target spans plus 8 preceding context bytes in the old v2 reference). Pick first two eligible members in the archive order for A/B. Let `L=min(the two raw member lengths)`. The combined source is `[first_member[:L] || second_member[:L]]` with a mandatory document reset at its midpoint. No window crosses either the midpoint or a train/held-out cut. D is the first eligible unused member after excluding both A/B documents entirely. This rule selects three separate Austen works; it does not use model outcomes, contradiction frequencies or payload overlap to choose them.

| Role (document shard) | Full member bytes and SHA-256 | Assigned member half-open range and stream SHA-256 |
|---|---|---|
| A — `gutenberg/austen-emma.txt` (*Emma*) | 887,071; `71b0923d75fcf2f1faa897b22da8de8e2476d7478a2b22388eb58a3420e00215` | `[0,466292)`; `ccfff2f02af21b1029087ebe8c89fa2daed104e4e2045e56184687f27667abc4` |
| B — `gutenberg/austen-persuasion.txt` (*Persuasion*) | 466,292; `cec097657cbfeb62aafe178973f514fa07ab66a5e28ea025ebd5d51ca870e40f` | `[0,466292)` (whole member); same hash |
| D — `gutenberg/austen-sense.txt` (*Sense and Sensibility*) | 673,022; `57b169c7cfa502896dee25bd66616f61cc1d21084caf31f015176ee46fda9718` | `[0,673022)` (whole member); same hash |

A+B = 932,584 bytes; midpoint 466,292; SHA-256 `a08eba233a84cd52708b12c24d52c83d2876e3890259db07f4a407eec7390a40`. Its combined-coordinate ranges are A `[0,466292)` and B `[466292,932584)`. The unused Emma suffix `[466292,887071)` is excluded from D, not considered an unused document. D is separately sourced from the same pinned release and serialization; it is **source-distinct**, not a claim of statistical independence from the shared author/style.

## Disjointness certification

`core_k11_disjointness.json` is tied to the manifest SHA-256 and contains the recomputed checks. The archive has unique member names; all three full-document IDs, original file hashes and raw full-document byte strings are distinct. The assigned stream hashes are distinct. Counting source-byte occurrences by `(pinned revision, member ID, byte offset)` yields intersections:

| Pair | Shared source documents | Shared source-byte occurrences |
|---|---:|---:|
| A/B | 0 | 0 |
| A/D | 0 | 0 |
| B/D | 0 | 0 |

Last-eighth reserves (stream-local half-open offsets, cut = floor(7n/8)):

| Stream | Training byte range | Held-out byte range | Targets in reference panel | Train/panel context + target byte overlap |
|---|---|---|---:|---:|
| A | `[0,408005)` | `[408005,466292)` | 32,768 | 0 |
| B | `[0,408005)` | `[408005,466292)` | 32,768 | 0 |
| D | `[0,588894)` | `[588894,673022)` | 32,768 | 0 |

The receipt gives all 32 reference panel footprints per stream. They are equally spaced (integer floor of spacing), include the eight preceding context bytes within the same held-out tail, and have pairwise zero footprint overlap. Document/source and train/eval occurrence non-overlap are certified; the pending amendment still controls exact eventual schedules, masks, context and evaluation.

**Natural repeated strings are not source-byte overlap.** For the unchanged eight-byte reset-local context, compare exact full nine-byte (context + true next-byte) payloads, not hashes. Raw A/B have 69,996 distinct common payloads. Raw D training prefix has 588,886 possible start offsets; 286,515 occurrences (48.65%) exactly match a payload in A or B. No claim of raw pairwise payload disjointness is made. V2's additional condition concerns scheduled D training payloads. As a **reference data-only eligibility view**, exclude only exact A/B duplicates from the candidate D offsets, comparing to *every* within-A or within-B nine-byte window (including cut-crossing windows as a conservative superset). The resulting 302,371 D offsets have 252,552 distinct payloads and **zero** intersection with that full A/B set. Thus any sampling from this view for the old context obeys the stronger old-v2 D nonduplication rule. The ordered eligible-offset tape (ascending unsigned 64-bit little-endian offsets) has SHA-256 `c10433a2ebc569de15460b3762e000914ca18f23ab0bedd0a27c9bbbdcad5fb7`; the ordered nine-byte payload tape has SHA-256 `d19abb48aec5d78940b107e58cb02884ef26bd41d7ed91d55e2ca624d94dd8ef`.

No raw shard is altered, no contradiction label is removed or changed, and no ordinary or replay draws have been made. Nearly half of the raw D starts would be ineligible under that exact-duplicate constraint; that distribution shift matters and is disclosed rather than hidden. If the amended spec changes context or the duplicate condition, recompute the view or use the raw registered D as specified. The corpus pin is independent of those changes. This is **not** certification of the old deterministic causal-label criterion or a training-battery PASS.

## Reproduction and verification (stdlib, no model)

From the K11 branch root, with network access to raw GitHub:

```sh
revision=550b6625bcef1f2abff2ff770a5a0d272c9c6b2a
root=https://raw.githubusercontent.com/nltk/nltk_data/$revision/packages/corpora
curl -fLsS "$root/gutenberg.zip" -o /tmp/k11-gutenberg.zip
curl -fLsS "$root/gutenberg.xml" -o /tmp/k11-gutenberg.xml
python -m training.experiments.core_k11_pin_corpus \
  --archive /tmp/k11-gutenberg.zip --package-xml /tmp/k11-gutenberg.xml --verify
python -m unittest discover -s tests -p 'test_core_k11_*.py' -v
```

The verifier fails closed on archive/package hash or Git blob mismatch, ZIP integrity, duplicate shard IDs, incorrect assignment or any receipt difference. It recomputes both manifest and certificate bytes locally; data are not committed to the training repository. The literal `--out <fresh directory>` mode generates receipts for inspection. Only the data pin, verification code, tests and decision record were added. No training logic, schedule, architecture, K1/K9 loss, notebook, or previous gate file was modified. **Wait for amended spec before running the battery.**
