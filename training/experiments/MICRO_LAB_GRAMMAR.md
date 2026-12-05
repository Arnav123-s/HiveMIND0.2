# Grammar micro-lab task (opt-in)

From the multitask base `2e5a785`. The model, trainer, byte vocabulary,
context (48), legacy task RNG indices, mix5 distribution and stage sweeps
are unchanged. The task uses the ordinary masked answer/NL loss and
free-running greedy exact match.

```python
import torch
from training.experiments.micro_lab import run_cell

torch.set_num_threads(1)
result = run_cell(task="grammar", trainer="bin-muonbivote", steps=200,
                  seed=0, dim=64, bs=256, gamma=.98, tau=64,
                  margin_gate=False, raw_grad_gate=False,
                  held_seed=777000, held_n=4096, eval_every=200)
```

`--only grammar/bin-muonbivote` is also an explicit CLI opt-in. The
default grammar held exam size and seed are 4096 and 777000; gamma
defaults to .98. Explicit overrides continue to work.

## Generator and metric protocol

`micro_grammar.generate(random.Random(seed))` returns an immutable
derivation with the sentence (word tokens including optional comma),
target index, pattern, position type and agreement-critical flag.
Use the same RNG object for successive fresh examples. The 124-word
lexicon and finite-feature CFG are hand-written; number and tense
specialize nonterminals. In schematic form:

- NP → DET[number] ADJ NOUN[number]; PP → PREP DET[number] NOUN[number].
- Agreement → NP ADV BE[present, number] ADJ PP.
- Tense → TIME NP ADV BE[tense, number] ADJ PP.
- PP agreement → NP PP BE[present, subject-number] ADJ PP.
- Subordinate → when NAME V[tense, singular], NP BE[tense, number] ADJ PP.
- Action → often NP V[present, number] ADV PP.

Copular frames predict either the copula or the following adjective;
the action frame predicts either the adverb or the preposition.
Only a copula target is agreement-critical: given the production, the
subject number and earlier tense cue uniquely force one of is/are/was/were.
The PP's distractor noun never controls the main verb. Free lexical
slots may have multiple valid completions; exact match is against the
sampled word, not all plausible English completions.

The prompt is the exact prefix (lowercase, no trailing space), with
the usual harness '=' separator and one target word followed by NL.
Derivations with a literal target word already present in the prefix
or prefix longer than 34 bytes are rejected, leaving room for all 14
greedy decoding steps without changing the chassis or truncating cues.
The full generated sentence is not fed to the model. The grammar
produces fresh combinatorial draws, not a fixed list; bounded context
and vocabulary imply finite support and repeated draws are possible.

The held set deduplicates (prompt, answer) pairs as in the existing
tasks. It is independently seeded, not a guarantee that the same
sample can never appear in training. At evaluation, report overall EM,
EM on the critical subset, and a position-type frequency baseline:
choose the modal word per type on 4096 independently seeded,
deduplicated calibration examples (held_seed + 1), lexicographic
tie-break; predict it on the held set without looking at the prefix
or held answers. Types are copula, adjective, adverb, preposition;
the baseline does not get number or tense. `GRAMMAR EVAL` prints rates,
numerators, denominators, and modes. Results expose full-precision
`overall_em`, `agreement_critical_em`, `frequency_baseline` and
`grammar_curve`, as well as the ordinary rounded `exact_match` and
`curve`. The per-eval history survives checkpoint resume.

## 500-example audit

```sh
python -m training.experiments.micro_grammar
```

Seed 777002: 500 unique sentences, prompts and pairs; no literal
answer copies, conflicting prompts or critical conflicting prompts;
maximum prefix 34 bytes. Pattern counts: agreement 110, tense 96,
PP agreement 104, subordinate 69, action 121. Position counts:
copula 216, adjective 163, adverb 54, preposition 67. Critical share:
216/500 (43.2%). The 4096-row held exam has 4084 distinct prompts
and 11 prompts with different free answers; none has a conflicting
critical answer. These are stochastic lexical slots, not copies of
the target or violations of agreement.

## Build-only smoke

One ungated 200-step run, seed 0, standard configuration shown above,
Torch 2.15.0+cpu, one thread. No 2000-step grammar experiment was run.

| Metric | Hits / count | Rate |
|---|---:|---:|
| Overall EM | 2139/4096 | 52.2217% |
| Agreement-critical EM | 1882/1899 | 99.1048% |
| Position-type frequency baseline | 995/4096 | 24.2920% |

Modes: copula=are, adjective=glad, adverb=slowly, preposition=behind.
Fixed-probe CE at step 100: 0.3390; final: 0.2697. 55,451 committed
flips, 61.5 seconds (training + final eval). This is a functionality
check, not a claim of general language ability or held-out syntax
generalization.

## Regression verification

- New grammar suite: **18 passed** (six generator/eval/harness tests,
  twelve same-environment state-digest comparisons). The digest
  comparison executes the exact parent source at 2e5a785 with both
  rawgate settings for each of add, sub, mul, logic, copyrev and mix5.
  **12/12 equal**.
- All micro-lab tests except the legacy 2000-step ADD test: 127 passed,
  10 failed, 1 deselected (exit 1). On the exact parent with the same
  command: 109 passed, 10 failed, 1 deselected (exit 1). The identical
  ten pre-existing failures compare against recorded historical fixed
  digests, rather than the actual parent on this machine.
- Full `pytest -q tests` cannot collect on either revision: four
  pre-existing collection errors in test_gate_split, test_hours,
  test_slice_deadline and test_talk_saved (missing grow.yml and
  work-order-cases.json in the base tree; exit 2). No unrelated fixes
  were made.
