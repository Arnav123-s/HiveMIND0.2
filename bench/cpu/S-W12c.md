# S-W12c · Guarded full-48 over 100 fresh sessions

**KEEP** · All six lines passed on [`1c40544`](https://github.com/Arnav123-s/HiveMIND0.2/commit/1c40544b8681adc867870562e3099a62fc75b064). The 1/256 guard needed no change or rerun. [Receipts and reproduction](https://drive.google.com/drive/folders/1bbOopIamK-SEeBwnvZR05yNrw_ZiSMgb) · [Tested harness](https://github.com/Arnav123-s/HiveMIND0.2/tree/ed54ba2c01b593da0039ea6a36bbab6359eb988a/bench/cpu) · 12 December 2026 UTC

| Pass line | Observed | Required |
|---|---:|---:|
| 1. Final retention | +0.000039826 bpb | ≥ −0.015 |
| 2. Session 100 / median gain / improved | +0.0260292 / +0.0201376 bpb / 92 of 100 | ≥ +0.001 / ≥ +0.001 / ≥ 80 |
| 3. Maximum reload / reopen / rollback error | 0 / 0 / 0 bpb | Exactly 0 |
| 4. Slowest full cycle | 14.301340 s at session 1 | ≤ 15.0 s |
| 5. Peak process RSS | 2.473456 GB | ≤ 3.0 GB |
| 6. New tests / new suite failures or errors | 10 of 10 passed / 0 new | All pass / 0 new |

Lower loss is better. Retention is initial minus final held loss, **2.170342954 → 2.170303128** bits per byte (bpb). The largest signed drift from initial was +0.001038283 at session 85. Local gain is incoming minus outgoing loss on each session's own probe. Session 100 moved from 4.975817 to 4.949788. Eight sessions regressed, most sharply at session 43 (−0.058428 bpb). All 100 count. The last 25 gains had a median of +0.022344 bpb.

## How the run was checked

- **Freshness.** The [original P3b export](https://drive.google.com/drive/folders/1F2IjY-2z-6477X4tIxVzMzrHl1GtxbHx) passed all seven hash checks. The regenerated [25-stream manifest](https://drive.google.com/file/d/1ngQ54nUYOhqr-lBM_J5r7rmFUUjj9V2H/view?usp=drivesdk) matched byte for byte. The [new manifest](https://drive.google.com/file/d/1ODH3raGH6dtyYAJbGpx-eO1j4KYYmFmj/view?usp=drivesdk) fixed 100 other CPython v3.13.5 files in SHA-256 order within mixed groups. Only 14 unused how-tos qualified. Six tutorial files filled the remaining slots, preserving the mix of two documentation samples, two C samples and one Python sample per five sessions. None of the 192,200 unique 128-byte windows matched any of the 48,050 prior windows, the 970 development blobs, 10 cross-file joins or the entire 2 MiB evaluation file. Pretraining membership is unknown.
- **Continuity.** Each fresh process used seed 1200 + session (1201–1300), trained for eight updates on 1,024 targets and measured the change on the next 1,024 targets. Only the context byte was shared. Packed bits and both FP32 row levels carried across sessions. Adam, evidence, RNG, governor and schedule reset. All 48 projections changed each time. The guard reached its 1,296-bit cap at session 25. Session 100 still changed 994 bit positions from session 99.
- **Recovery and scoring.** A separate NumPy audit reconstructed all 100 installed model hashes, checked 4,800 projection records and matched the final optimizer fingerprint. The harness checked 101 full reloads, 100 boundary reopens and 100 rollbacks. Only after training did it score P3b and every saved model on 256 independent 512-byte blocks (130,816 targets each). No probe or held loss selected an update, order or checkpoint.
- **Cost.** The [S-W12b clock](https://github.com/Arnav123-s/HiveMIND0.2/blob/1c40544b8681adc867870562e3099a62fc75b064/bench/cpu/S-W12b.md) covers checked load, training, voting, durable save, reload, verification and rotation. The median cycle took 11.573 s. Including the incoming probe, the longest interval was **15.270 s**. The longest process including startup, rescoring and rollback was 20.595 s. Peak RSS is the maximum across workers and separate verification. The snapshot store peaked at 1.322 GB on disk and retained 1.225 GB. Units are decimal. Hardware was an AMD EPYC 9V74, CPUs 0, 1, 2, 4, with Python 3.13.5, PyTorch 2.15.0+cpu and NumPy 2.5.5.
- **Regression check.** All 34 focused tests and 72 native checks passed. Both full suites exited 1 with 1,106 passes, 21 skips, 83 failures and 4 collection errors. The IDs and exception lines matched after normalizing checkout paths and Python object addresses. The receipts include both logs, commands, hashes and comparison code.

## Session results

Gain, held loss and retention use bpb. Positive gain and retention favor the updated model. Times use the full-cycle clock. RSS is the worker high-water mark. Decisions use unrounded values in `sessions.json`.

| # | CPython source | Gain | Held loss | Retention | Cycle (s) | RSS (GB) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `Doc/library/pdb.rst` | +0.0353110 | 2.16994976 | +0.00039319 | 14.301 | 2.468 |
| 2 | `Lib/getopt.py` | +0.0581119 | 2.16956153 | +0.00078143 | 12.008 | 2.459 |
| 3 | `Objects/weakrefobject.c` | +0.0995312 | 2.16998075 | +0.00036220 | 12.773 | 2.462 |
| 4 | `Modules/errnomodule.c` | +0.0778548 | 2.17004897 | +0.00029399 | 11.506 | 2.464 |
| 5 | `Doc/howto/argparse-optparse.rst` | +0.0301558 | 2.16970998 | +0.00063297 | 11.541 | 2.468 |
| 6 | `Doc/library/code.rst` | +0.0207050 | 2.16975142 | +0.00059153 | 10.814 | 2.466 |
| 7 | `Lib/profile.py` | +0.0689513 | 2.17050410 | -0.00016115 | 12.487 | 2.468 |
| 8 | `Objects/fileobject.c` | +0.0093700 | 2.17036706 | -0.00002410 | 12.561 | 2.467 |
| 9 | `Modules/xxsubtype.c` | +0.0177551 | 2.17009998 | +0.00024297 | 11.471 | 2.467 |
| 10 | `Doc/howto/timerfd.rst` | +0.1073970 | 2.17025979 | +0.00008316 | 11.268 | 2.464 |
| 11 | `Doc/library/gc.rst` | +0.0073966 | 2.16992906 | +0.00041390 | 11.152 | 2.464 |
| 12 | `Lib/codecs.py` | +0.0595022 | 2.17003483 | +0.00030812 | 12.431 | 2.467 |
| 13 | `Modules/getnameinfo.c` | +0.0298816 | 2.17070180 | -0.00035885 | 11.832 | 2.467 |
| 14 | `Objects/unionobject.c` | +0.0159111 | 2.17067726 | -0.00033431 | 13.074 | 2.468 |
| 15 | `Doc/howto/gdb_helpers.rst` | +0.0244590 | 2.17042457 | -0.00008161 | 11.658 | 2.461 |
| 16 | `Doc/library/html.parser.rst` | +0.0173782 | 2.17001004 | +0.00033291 | 10.895 | 2.462 |
| 17 | `Lib/_weakrefset.py` | +0.0448847 | 2.16998537 | +0.00035758 | 11.778 | 2.469 |
| 18 | `Modules/_operator.c` | +0.0209650 | 2.17023573 | +0.00010722 | 11.791 | 2.467 |
| 19 | `Objects/obmalloc.c` | +0.0276699 | 2.17009605 | +0.00024690 | 11.418 | 2.464 |
| 20 | `Doc/howto/regex.rst` | +0.0011107 | 2.16955081 | +0.00079214 | 11.681 | 2.463 |
| 21 | `Doc/library/lzma.rst` | +0.0154550 | 2.16966750 | +0.00067545 | 11.706 | 2.464 |
| 22 | `Lib/pickle.py` | +0.0255030 | 2.16958386 | +0.00075909 | 11.383 | 2.463 |
| 23 | `Modules/_csv.c` | +0.0428681 | 2.16987200 | +0.00047096 | 11.946 | 2.466 |
| 24 | `Objects/methodobject.c` | +0.0125018 | 2.17001727 | +0.00032569 | 11.767 | 2.469 |
| 25 | `Doc/howto/instrumentation.rst` | -0.0317872 | 2.16946487 | +0.00087808 | 12.219 | 2.465 |
| 26 | `Doc/library/errno.rst` | +0.0793425 | 2.16937585 | +0.00096710 | 12.079 | 2.466 |
| 27 | `Lib/smtplib.py` | +0.0712122 | 2.16986487 | +0.00047808 | 11.612 | 2.461 |
| 28 | `Modules/_testbuffer.c` | +0.0298947 | 2.17013135 | +0.00021161 | 12.169 | 2.463 |
| 29 | `Objects/setobject.c` | +0.0065209 | 2.17041404 | -0.00007108 | 11.733 | 2.462 |
| 30 | `Doc/howto/unicode.rst` | -0.0057071 | 2.16988686 | +0.00045609 | 11.623 | 2.464 |
| 31 | `Doc/library/stdtypes.rst` | +0.0130913 | 2.16935608 | +0.00098687 | 11.529 | 2.465 |
| 32 | `Lib/fileinput.py` | +0.0526669 | 2.16981421 | +0.00052874 | 12.596 | 2.465 |
| 33 | `Modules/symtablemodule.c` | +0.0156435 | 2.17013905 | +0.00020390 | 11.507 | 2.466 |
| 34 | `Objects/rangeobject.c` | +0.0049338 | 2.17020647 | +0.00013648 | 11.259 | 2.465 |
| 35 | `Doc/howto/isolating-extensions.rst` | +0.0028252 | 2.17008475 | +0.00025821 | 10.861 | 2.466 |
| 36 | `Doc/library/numbers.rst` | -0.0209031 | 2.16945752 | +0.00088543 | 11.355 | 2.468 |
| 37 | `Lib/abc.py` | +0.0553299 | 2.17019480 | +0.00014816 | 11.428 | 2.464 |
| 38 | `Modules/mmapmodule.c` | +0.0147324 | 2.17065236 | -0.00030941 | 12.502 | 2.468 |
| 39 | `Objects/sliceobject.c` | +0.0020414 | 2.17080390 | -0.00046094 | 12.993 | 2.467 |
| 40 | `Doc/howto/logging-cookbook.rst` | +0.0283637 | 2.17070396 | -0.00036101 | 12.238 | 2.464 |
| 41 | `Doc/library/hashlib.rst` | +0.0009851 | 2.17020262 | +0.00014034 | 11.273 | 2.468 |
| 42 | `Lib/types.py` | +0.0211040 | 2.17058883 | -0.00024588 | 11.641 | 2.469 |
| 43 | `Modules/socketmodule.c` | -0.0584280 | 2.17104034 | -0.00069739 | 10.979 | 2.464 |
| 44 | `Objects/structseq.c` | +0.0573837 | 2.17122714 | -0.00088418 | 11.382 | 2.462 |
| 45 | `Doc/howto/free-threading-python.rst` | +0.0086739 | 2.16993921 | +0.00040375 | 12.062 | 2.461 |
| 46 | `Doc/library/asyncio-future.rst` | +0.0372181 | 2.17018920 | +0.00015376 | 11.447 | 2.467 |
| 47 | `Lib/signal.py` | +0.0172189 | 2.17051168 | -0.00016873 | 11.623 | 2.466 |
| 48 | `Modules/_interpchannelsmodule.c` | +0.0148455 | 2.17057629 | -0.00023334 | 11.807 | 2.469 |
| 49 | `Objects/listobject.c` | +0.0235489 | 2.17059080 | -0.00024784 | 11.657 | 2.470 |
| 50 | `Doc/howto/functional.rst` | +0.0037840 | 2.17048904 | -0.00014608 | 12.527 | 2.465 |
| 51 | `Doc/library/imaplib.rst` | +0.0120849 | 2.17034016 | +0.00000279 | 11.470 | 2.466 |
| 52 | `Lib/colorsys.py` | +0.0027600 | 2.17010759 | +0.00023537 | 11.381 | 2.464 |
| 53 | `Modules/sha2module.c` | +0.0247600 | 2.17046168 | -0.00011873 | 12.238 | 2.462 |
| 54 | `Objects/unicodectype.c` | +0.0307980 | 2.17037780 | -0.00003485 | 11.622 | 2.464 |
| 55 | `Doc/howto/sorting.rst` | +0.0087728 | 2.16982553 | +0.00051742 | 11.328 | 2.463 |
| 56 | `Doc/library/devmode.rst` | +0.0031184 | 2.16996069 | +0.00038227 | 11.375 | 2.464 |
| 57 | `Lib/warnings.py` | +0.0783574 | 2.17007249 | +0.00027047 | 11.510 | 2.463 |
| 58 | `Modules/timemodule.c` | +0.0149883 | 2.17074598 | -0.00040302 | 11.721 | 2.467 |
| 59 | `Objects/descrobject.c` | +0.0078397 | 2.17053569 | -0.00019273 | 11.040 | 2.468 |
| 60 | `Doc/howto/descriptor.rst` | -0.0016806 | 2.17051544 | -0.00017248 | 11.197 | 2.465 |
| 61 | `Doc/library/pathlib.rst` | +0.0315774 | 2.17052416 | -0.00018121 | 11.757 | 2.464 |
| 62 | `Lib/base64.py` | +0.0224234 | 2.17047509 | -0.00013214 | 12.202 | 2.473 |
| 63 | `Modules/_lzmamodule.c` | +0.0087353 | 2.17060992 | -0.00026697 | 12.021 | 2.464 |
| 64 | `Objects/frameobject.c` | +0.0559215 | 2.17064239 | -0.00029944 | 12.269 | 2.463 |
| 65 | `Doc/howto/ipaddress.rst` | +0.0089472 | 2.16984093 | +0.00050203 | 11.376 | 2.463 |
| 66 | `Doc/library/pickletools.rst` | +0.0144242 | 2.16993575 | +0.00040720 | 11.192 | 2.470 |
| 67 | `Lib/reprlib.py` | +0.0928001 | 2.17037874 | -0.00003579 | 12.195 | 2.472 |
| 68 | `Modules/_testinternalcapi.c` | +0.0205227 | 2.17065745 | -0.00031450 | 13.579 | 2.468 |
| 69 | `Objects/memoryobject.c` | -0.0074644 | 2.17089686 | -0.00055391 | 11.922 | 2.466 |
| 70 | `Doc/howto/annotations.rst` | +0.0182522 | 2.17024212 | +0.00010083 | 11.224 | 2.467 |
| 71 | `Doc/tutorial/floatingpoint.rst` | +0.0014063 | 2.16904708 | +0.00129587 | 11.440 | 2.463 |
| 72 | `Doc/library/stringprep.rst` | +0.0049713 | 2.16937067 | +0.00097228 | 11.730 | 2.467 |
| 73 | `Lib/_collections_abc.py` | +0.1111383 | 2.17026185 | +0.00008111 | 11.279 | 2.463 |
| 74 | `Modules/_pickle.c` | +0.0258555 | 2.17059595 | -0.00025300 | 12.458 | 2.467 |
| 75 | `Objects/genericaliasobject.c` | +0.0625972 | 2.17092657 | -0.00058362 | 11.313 | 2.466 |
| 76 | `Doc/library/tarfile.rst` | +0.0175247 | 2.17053744 | -0.00019449 | 11.565 | 2.471 |
| 77 | `Doc/tutorial/appendix.rst` | +0.0056747 | 2.16999171 | +0.00035124 | 11.360 | 2.463 |
| 78 | `Lib/argparse.py` | +0.0593485 | 2.17007841 | +0.00026454 | 12.498 | 2.467 |
| 79 | `Modules/_bz2module.c` | +0.0049249 | 2.17049321 | -0.00015026 | 12.467 | 2.470 |
| 80 | `Objects/exceptions.c` | +0.0223443 | 2.17096133 | -0.00061837 | 12.286 | 2.468 |
| 81 | `Doc/library/tkinter.dnd.rst` | +0.0007677 | 2.17078516 | -0.00044220 | 11.552 | 2.464 |
| 82 | `Lib/io.py` | +0.0004740 | 2.17069004 | -0.00034709 | 12.328 | 2.469 |
| 83 | `Doc/tutorial/errors.rst` | +0.0226573 | 2.17045450 | -0.00011155 | 10.873 | 2.464 |
| 84 | `Modules/_asynciomodule.c` | +0.0479333 | 2.17135940 | -0.00101644 | 11.816 | 2.470 |
| 85 | `Objects/dictobject.c` | +0.0266019 | 2.17138124 | -0.00103828 | 12.065 | 2.468 |
| 86 | `Doc/library/smtplib.rst` | +0.0089348 | 2.17106728 | -0.00072433 | 11.338 | 2.462 |
| 87 | `Lib/filecmp.py` | +0.0321129 | 2.17091035 | -0.00056740 | 11.016 | 2.467 |
| 88 | `Doc/tutorial/modules.rst` | +0.0287204 | 2.17047075 | -0.00012780 | 11.336 | 2.468 |
| 89 | `Modules/_elementtree.c` | +0.0469392 | 2.17069004 | -0.00034709 | 11.212 | 2.466 |
| 90 | `Objects/call.c` | +0.0197526 | 2.17094493 | -0.00060197 | 11.382 | 2.463 |
| 91 | `Doc/library/ctypes.rst` | +0.0315547 | 2.17058411 | -0.00024115 | 11.582 | 2.466 |
| 92 | `Lib/pprint.py` | +0.0494371 | 2.17003919 | +0.00030376 | 11.292 | 2.465 |
| 93 | `Doc/tutorial/controlflow.rst` | -0.0375060 | 2.16980878 | +0.00053418 | 10.730 | 2.465 |
| 94 | `Modules/xxlimited.c` | +0.0405102 | 2.17031382 | +0.00002913 | 10.784 | 2.468 |
| 95 | `Objects/object.c` | +0.0067489 | 2.17048972 | -0.00014676 | 11.046 | 2.465 |
| 96 | `Doc/library/tkinter.rst` | +0.0121879 | 2.17005379 | +0.00028917 | 10.816 | 2.469 |
| 97 | `Lib/operator.py` | +0.1074276 | 2.17079782 | -0.00045487 | 10.709 | 2.466 |
| 98 | `Modules/main.c` | +0.0182150 | 2.17109848 | -0.00075553 | 10.971 | 2.464 |
| 99 | `Doc/tutorial/introduction.rst` | -0.0038806 | 2.17024957 | +0.00009339 | 11.373 | 2.465 |
| 100 | `Objects/capsule.c` | +0.0260292 | 2.17030313 | +0.00003983 | 11.361 | 2.462 |

## Receipts

[Six-line verdict](https://drive.google.com/file/d/1s9XUwrcG0HpRYoWmA8pA996qzlzlobpm/view?usp=drivesdk) · [Session CSV](https://drive.google.com/file/d/1N0QDfwvNwlyMgESwjVS40lAv8Ov4Ms1Q/view?usp=drivesdk) · [Full records](https://drive.google.com/file/d/1lJee3fq456OHBrup5NNxPgbhy8b4ifIQ/view?usp=drivesdk) · [Stream audit](https://drive.google.com/file/d/1qqidrw4vaMUdJ64aqEap7sgJ-5XP09ET/view?usp=drivesdk) · [Model audit](https://drive.google.com/file/d/1jqNISkcWV1V22AUS3bnaaBJIt4WpmICF/view?usp=drivesdk) · [Suite comparison](https://drive.google.com/file/d/1VUXQZnkmrfXmPi5yiriCleEviuigPa_u/view?usp=drivesdk)

The [Drive folder](https://drive.google.com/drive/folders/1bbOopIamK-SEeBwnvZR05yNrw_ZiSMgb) contains the full session records, verification, test comparison, independent audits and a downloadable archive with raw logs, replay commands and SHA-256 checksums. To check the six lines offline, extract the archive and run `sha256sum -c SHA256SUMS` and `python check_result.py`.

| Receipt | SHA-256 |
|---|---|
| P3b hash list | `f73f0600aebc82eeb6eea3d9f6953f2b3e7062b903bf0deb709e41b06f35078c` |
| Streams | `49fbe40b564392399206858d309089c803ee6cde17d0a1c2477a24ce3df4b9d4` |
| Scored sessions | `374dfa48183a4492bd12792ebd0dda5ecad4b21c877b9c882b6269e7f60e78d1` |
| Test comparison | `c6708eea5a9455a6515f8056220fa7031240d2faba82feb108f78cde55c78499` |
| Session 100 checkpoint | `41d5f0115dc0a3ef532c14feee0306ae08d1fe94e6b1e9b04ee2eeb3c6832067` |
