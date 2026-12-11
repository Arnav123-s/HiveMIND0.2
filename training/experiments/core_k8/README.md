# K8 revised bank-only simulator

Standalone experiment, not on any trainer or generation path. CPU-only, Python 3.10+, standard library. No network model or checkpoint is loaded.

```sh
python training/experiments/core_k8/bank_sim.py --self-test
python training/experiments/core_k8/bank_sim.py --output k8-results --cache k8-cache --seed 101
```

The run consumes 5M raw public text bytes in document order and 5M synthetic D.1 record bytes with deliberately weakened flag geometry and 5% conditional label corruption. Real data from public GITenberg mirrors; hashes recorded in JSON. Code treats the last four bytes of the raw 128-bit key as exact suffix; FNV-1a integer address, 4096 buckets, 8 suffix slots, 4 labels, first 8 collection keys (duplicates count), radius 5, independent fair collection/verification, verification after freeze, eight positive matches and eight outside negatives, permanent one-strike veto, no eviction. Active groups must agree. Integer 3/4 frequency mixture is tested; the served byte always wins on a hit.

The first 4M bytes establish a frozen audit state; a separate live bank continues read-before-observe through 5M. Heldout and late online results are separated in CSV/JSON. No neural base exists: a fixed training-prefix unigram most-common byte is used only for a clearly labeled actual-change proxy, while all-served-hit error rate is reported separately. Neither constitutes the specified independent checkpoint override certification. Null error rates indicate no serves, never a perfect score.

Tests check suffix equality, radius boundary, frozen duplicates, verification timing, outside negatives, activation, permanent strike, disagreement, both bucket and label capacities, integer mixture, and censoring.

See the session's Drive folder for the locked preset lines, results, and CPU Colab notebook. Nothing changed in the trainer.
