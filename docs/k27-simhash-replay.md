# K27 · Training-only SimHash replay

[Retention B](https://docs.google.com/document/d/1ohIC9t5RouXBAunbro5F17QwdQkyvxbx/edit) asks whether preserving diverse raw windows improves retention. [Program §4](https://docs.google.com/document/d/1QxNPjoYyxV1bbKRCLpd27CVScftI1UZ2/edit) defines the contest. The [verification packet](../results/k27-simhash-replay/README.md) reports the local decision.

## What changes

Run the unmodified W13 binary trainer at research width 64 with all 12 blocks, four heads, 48 trainable binary projections (589,824 switches), tied byte head, stock fast BiVote and detached margin gating. The optimizer anneals over 3,200 ticks from a cold start. Neither policy changes the forward path. Keep the model, RNGs, fresh tape, replay slot draws, capacity, schedule and evaluation fixed. The baseline is stock training with ordinary Algorithm R reservoir admission. It serves as both the sole comparator and the baseline for the forgetting gate.

After all eight updates, admit only the fresh rows. A row preserves the exact input byte plus 128 raw next-byte targets. The treatment hashes just the targets, after NFKC, case folding, alphabet-run tokenization, digit normalization and transliteration with text-unidecode 1.3. Han characters are tokenized individually. Space-padded Unicode character trigrams vote on the 64 bits of BLAKE2b-64, with ties zero. The raw training bytes never change. The default codec is UTF-8. For a different source declare the codec on Replay, using explicit endianness for split UTF-16/32 streams. Transliteration approximates spelling across supported scripts. It cannot equate arbitrary translations or infer an unknown encoding.

Both buffers fill the first 128 slots. For each of the next 2,274 fresh arrivals, the treatment samples 16 distinct residents, examines all 136 pairs including the arrival, chooses uniformly among closest Hamming pairs and discards a uniform member of the selected pair. Isolated examples are less likely to be removed. The sketch is a proxy for redundancy, with no access to probe losses, domain IDs or future data. The control instead samples one integer uniformly from zero through the number already seen, replacing that slot only if below 128. There is no random-fingerprint arm.

At the start of each session after the first, a separate RNG draws two distinct slots uniformly from the previous buffer. Learn six fresh windows then these two replay windows. Session one learns eight fresh. This follows W13's eight-update schedule at the Retention B capacity. The same seed initializes both models and both evidence streams. Rounding, draw and admission seeds are 4102, 4103 and 4104 respectively.

## Pilot boundary

Use the [pinned NLTK Brown archive](https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/brown.zip). In order, use news, fiction, belles lettres, editorial and learned prose for 80 sessions each. Remove POS tags, join tokens with spaces and documents with a newline. Take consecutive training windows from the first eight documents in each category, sharing one context byte. Start a new stream at each category boundary. Probe documents 9–12 on 256 disjoint 129-byte rows per domain. Reject common 128-byte runs between the two splits. Each probe scores every target using FP64 log-softmax of FP32 logits, including cold starts. The initial model and each reopened domain boundary score all five panels.

This English CPU pilot tests a reduced-width, all-layer learner on the standalone base. It cannot qualify the 85M model, the multilingual L panel or the bit-frozen P3b deployment. Its private snapshots are temporary and do not modify the shipping store, engine or ABI. The only runnable modes are PREFLIGHT and PILOT.

## Reproduce locally

Use Linux, CPU-only PyTorch, NumPy, text-unidecode 1.3 and pytest. Supply the pinned archive as BROWN. Both output directories must be new.

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
python -m training.experiments.k27 PREFLIGHT --archive "$BROWN" --out runs/k27-check
python -m training.experiments.k27 PILOT --archive "$BROWN" --first runs/k27-check --out runs/k27-pilot
```

PILOT repeats the full K27 inventory, rejects skips, verifies identical source manifests and runs only seed 4101. Forked workers run serially on a single CPU, alternating which policy goes first each session. The supervisor creates both checkpoints from one initial model. Every worker verifies and reloads its own arm's last snapshot, including optimizer, evidence, bits, model, replay bytes and RNG states. Each cycle ends at readback, fsync, atomic replacement and parent-directory fsync. Timing excludes process creation and offline scoring. Temporary checkpoints disappear at completion.

Recompute the filed decision and check receipts without training using the following command from the repository root.

```sh
python results/k27-simhash-replay/verify.py "$BROWN"
```
