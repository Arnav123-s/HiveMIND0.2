# Core K13 — switch-lock retention scale (CPU only)

## Preset build summary (registered before implementation)

Decide at **512 B updates**, one row per paired seed. One-sided 95% limits
are mean ± `1.894579 * sample_sd / sqrt(8)`. For constant seed rows both
limits are the observed value. Differences of proportions are absolute
percentage points (internally fractions).

| Claim | Paired statistic | Line (minimum lower limit) |
| --- | --- | --- |
| Switch recovery scales | A natural losses recovered by restoring only switches | 50% |
| Switch recovery scales | Genuine recovery minus matched sham on the same losses | +20 pp |
| On-device lock works | L retention minus max(N, H) | +3 pp |
| On-device lock works | L retention minus R retention | −1 pp |
| On-device lock works | Ordinary B bpb minus lock B bpb | −0.02 |

- **PASS** a claim when every lower limit meets its line. The lock must
  additionally have a measured per-seed L peak ≤ paired N peak + 50,000,000
  bytes, L peak < 1,000,000,000 bytes, and sum of charged L B wall times
  ≤ 1.20 times the sum of charged N B wall times.
- **KILL** when any upper limit is strictly below its line on valid data.
  A verified violation of either lock resource test independently kills
  the lock claim; 10,000,000,000 bytes is solely the outer job ceiling.
- **INCONCLUSIVE** in every remaining case. Both claims require ≥256 acquired
  A occurrences and ≥64 natural losses on **each** seed. The lock also
  requires ordinary B gain ≥0.05 bpb on each seed. A missing seed, broken
  control or exhausted budget invalidates the affected comparison. No
  replacement seed or size fallback.
- Overall **PASS** requires both passes; **KILL** requires either kill;
  otherwise **INCONCLUSIVE**. Report each claim.
- Self-falsifier: if recovery passes but the upper limit of L − max(N,H)
  is below +3 pp, switches carry recoverable information, but this rule
  fails to protect enough of it. A clear B penalty >0.02 bpb also defeats
  the practical claim.
- Pre-flight: require all tests to pass with no skips and all scored log
  probabilities finite. Benchmark ten registered-shape training updates
  and one full probe on the actual CPU; do not start full training if
  projected >3 CPU-hours. Hard caps: 4 CPU-hours, 4 wall-hours; no swap,
  single-threaded CPU, no accelerator use.
- Adversarial audit **PASS** line: 0 unresolved MAJORS. Audit **KILL** line:
  ≥1 unresolved MAJOR (any flaw that can silently confound a primary
  control, make the on-device/compute assumption vacuous or infeasible,
  leak oracle information, or break margin math). Close the resource
  harness/boundary checks too.

Base: `6ac3084f049e617dff1137cafa87e3cebab28da2`.
Trainer reference: `736ec1bec118f8e7a6153eb19014108840ae6e84`.
Notebook reference: `8068cf3bb2279e68841e68eae5b1ef3e91c77b12`.
The K1 trainer, model and manifest are preserved byte-for-byte; the K11
corpus manifest is unchanged.
