# K28-DATA-BUILD · Offline return

**13 December 2026 · Lab Ruling 69 · Mode B · Unfrozen**

The CPU runner passed the K28 package tests **54/54 twice**, with no skips, and produced byte-identical preflight receipts. Both real-encoder canary runs had **zero misses**. Both independent cache reads of 497 notebook archives produced identical extraction receipts. The subsequent production build exited 1 at the first blocked archive request. This return gives Watch a reproducible recipe, accessible-source receipts and a record of what remains unverified.

**No canonical D_train, D_dev, lexical pool or semantic pool was issued.** Real publication clearance, final byte and family counts, exclusions, exact-run and Jaccard counts and unresolved cosine counts remain unknown. No sealed panel was accessed or drawn. No training, scoring, GPU or Kaggle CPU was used.

## How to run

Use branch `core/k28-l4-rung0-probe`, base `eb2ab17819bfda81da4f14391d09c4686c6b3537`. Builder and scanner commit `54435a08ecc2515b9a958571dabfa20576bf6ab2`. From the checkout on a network-enabled Linux CPU host with CPython 3.12, venv, Git, g++ and 7zip, run

```bash
bash k28_data/run.sh /srv/k28
```

Use a private writable root. The runner creates a new attempt and a persistent cache. See [the runbook](../../k28_data/README.md) before sizing the host. The event metadata alone has a 776 GiB aggregate upper budget, plus separate history, archive and index costs. Missing data, damaged pins, inexact allocation, failed controls or unresolved overlaps cannot lower a gate. Inspect any incomplete attempt and its STOP record. A successful build still needs provenance review and Watch's independent signature.

## What was measured

| Control | Observed in both runs |
| --- | --- |
| Exact copy | 32 and 128 bytes detected in raw and folded forms |
| Edited near-duplicate | 157 / 236 normalized five-grams, Jaccard 0.665254, no exact 32-byte match |
| English → Spanish | Cosine 0.972630, no lexical hit |
| English → Chinese | Cosine 0.977943, no lexical hit |
| Integrity | A one-byte mutation was rejected |
| Mechanical split and pool test | 24 cells in each split and four auxiliary roles, 52 records indexed. A family exclusion triggered reallocation. Reduced-size fixtures only. |

The encoder is the pinned INT8 multilingual MiniLM revision `2c4055b12046f11709e9df2c122e59ffbdc2f900` with the ONNX Runtime CPU provider. See `encoder.json` for the open model ID, license, immutable package, fetch UTC and member hashes. It is isolated from corpus inputs. The package suite includes production-size floor arithmetic, checker negatives, genuine 7z decompression, XML, gzip, Git, tar, cache and corruption tests. No repository-wide training or benchmark suite was run.

## Acquisition and remaining checks

The fixed cutoff is **2022-11-29T23:59:59Z**. The catalog uses 15 Wikimedia snapshots dated 20220501, 497 immutable GitHub notebook archives, 1,546 publication-evidence hours and six supplementary public-push hours. Official archived configuration confirms all 15 project identifiers and the historical site license rules. The proxy returned HTTP CONNECT 403 on both `archive.org` and `data.gharchive.org`, including retries. Live history membership, archive checksums, public event matches and each document's actual first publication still need the network run. A Git clock only identifies the lookup hour. A digital-edition date does not establish an earlier print publication.

We obtained and rehashed **3,961,571,518 archive bytes**. The MIT-grant and execution checks returned 2,793 candidate notebooks with 81,026,004 original UTF-8 field bytes. These are acquisition diagnostics before publication and overlap gates.

| Workflow candidates | Notebook versions | Families with at least one eligible-length unit before publication and overlap |
| --- | ---: | ---: |
| EN | 1,461 | 131 |
| ES | 674 | 82 |
| ZH | 658 | 74 |

Only 234 notebooks show an error followed by a revised invocation with non-error output. The remaining 2,559 show a changed call and changed result. They require evidence that the change was a correction. The runner does not execute a notebook. Review genuine human origin, task intent, rights, language and family linkage before signing. The eventual yield may be insufficient. Counts above must never be used as final family floors or as proof of clean data.

The builder uses the same minimums for both splits. Documents must exceed 32,768 bytes. A single documented work, contributor group, discussion board and initiator, or notebook repository may supply a chronological collection with exact member ranges. No padding or cross-family concatenation is used. Review this collection convention with Watch. The fresh recipe declares zero dictionary, lexicon, tuning or replay inputs. A new input requires an updated inventory and a complete rescan.

## Authority and evidence

I read [K28-DATA-STOP.md](https://docs.google.com/document/d/1C40863wBQU1VTfUnbkqwVcWPTo9cuNzP/edit) and [program-v2.md](https://docs.google.com/document/d/1ME92ZL5gtnOAgtmS-8N03J_OaAXeewh1/edit). The [team log](https://docs.google.com/document/d/1WU5V6WjqDCSbNbjtXwxMuamwuLDjdnms/edit) records Lab Ruling 69 and the external-AI restriction. **`/workspace/hivemind-record/team/BPB-AUDIT-STANDARD.md` was absent.** The program reproduces v1.1. I implemented the explicit v1.2 requirements in the build brief and make no independent claim of parity with the unavailable standard.

* `status.json` separates measured control results from unmeasured corpus fields. `tests-*.log`, `preflight-*.json`, `runner.log`, `runner.exit` and `archive-stop.json` record the exact execution boundary.
* `notebook-fetch.jsonl` and `notebook-audit-*.json` bind archive and extraction results. `archive-metadata.json` identifies the available primary references and the two network denials.
* The [expanded source catalog](https://drive.google.com/file/d/1Yr5wwFBsyzoVqLQmgUFfdTRmnH8iIJXC/view?usp=drivesdk) has SHA-256 `825ebcfc25fe1bbca5a6653acb929b278fdf95b3c146684ef099fe75ba96eab2`. Recreate it with the runbook's `pins` command. Verify this return with `sha256sum -c SHA256SUMS` from this directory.
