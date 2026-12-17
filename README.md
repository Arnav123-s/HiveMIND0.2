# HiveMIND0.2

**HiveMIND is a research project to build a system that does useful work, learns from it, and keeps what it has learned on ordinary hardware.** It starts with specialists that can tackle a task together. It goes down to the individual binary switches that make up a model, and asks how those switches can learn, remember, and be computed efficiently.

The long-term ambition is **one learning system**, not just a collection of agents handing reports to each other. A new skill should make the whole system more capable without erasing useful older skills. The repository contains both the working pieces and the experiments that test that ambition. It does not contain a finished self-improving assistant.

**Start here:** [What is in this repository](#what-is-in-this-repository) · [How the system works](#how-the-system-works) · [Research across branches](#research-across-branches) · [Run and reproduce](#run-and-reproduce)

## How the system works

### 1. Do the work, then check what reaches the user

The original HiveMIND was a team of small models with distinct jobs: coordinate the task, research sources, read pages, calculate or write code, verify evidence, and write the result. The [shared board](team/board.py) records steps, dependencies, facts, files, and decisions. The [delivery layer](team/deliverables.py) checks the actual artifact, not just the text the worker reports. The [archived end-to-end demo](demo/README.md) shows both what the team accomplished and where the benchmark failed.

The next design used one shared ternary base with small learned edits instead of making every specialist a separate large model. In the project's vocabulary, the **DNA** is the shared base, a **cell** is a learned adapter, the **trunk** is a shared version, and the **body** is the set of specialists that tackles a job together. The historical runtime tests when to use a specialist and when another attempt or a deterministic check is needed. Agreement between workers can help, but it is not a substitute for a checker.

### 2. Learn from failures without starting over

The historical generation loop practiced tasks, gathered checked lessons and corrections, trained child adapters, combined selected updates, and compared parent and candidate on the same tasks. The [generation reads](docs/reads/) and [progress graphs](docs/PROGRESS.md) preserve those comparisons, including failures. This was an experiment in growth, not a service currently running from this repo.

HiveMIND also tested a different kind of memory: a bank of **verified methods** that can be called again without retraining a model. A later request can use an older method when its examples support that convention. When two plausible methods disagree and the request does not settle it, the system can withhold the result. See the [invoice and shipping experiments](training/reports/retained-skills/README.md). The separate research on cell lineage and consolidation asks how specialists could share what they learn while still retaining distinct abilities; the [historical synthesis](docs/RESEARCH_SYNTHESIS.md) records designs, attempted mechanisms, and negative results.

### 3. Make learning and inference fit on a CPU

The newer binary-model research goes below the team and adapter layers: model weights are represented by one-bit switches, with accumulators supplying evidence for when to flip. Per-row calibration can still be learned; this is not a claim that the entire training loop is one bit. Branches explore how to spend fewer updates, represent more with binary weights, preserve old behavior during new training, and run packed inference efficiently on ordinary CPUs. The grid-storage work asks a companion question: which structure can be represented exactly, and what is its true bit cost?

These tracks do not all share a checkpoint or belong to one integrated build. Together they test the same goal from different directions: **useful work, verifiable improvement, and bounded cost.**

## What is in this repository

| Where | What you will find |
| --- | --- |
| [`hive`](hive), [`team/`](team/) | Local entry point, planning and conversation, specialists and tools, shared state, verification and file delivery, and the ternary runtime. The CLI is the simplest entry point; service and API code are not a hosted product. |
| [`cells/`](cells/), [`adapters/`](adapters/) | Specialist definitions, lineage and adapter layout, including the historical body and school configurations. Definitions and source do not imply the matching model assets are bundled. |
| [`training/`](training/), [`training/kinds/`](training/kinds/), [`training/experiments/`](training/experiments/) | Task generators, lessons, adapter training, growth, merging, exams, and research harnesses. The code distinguishes taught tasks, held-out tasks, and checks of individual workers and final deliveries. |
| [`training/reports/`](training/reports/), [`docs/reads/`](docs/reads/), [`demo/`](demo/) | Evaluation records, generation-by-generation decisions, artifact checks, worked examples, and documented failures. Some historical reports refer to raw inputs that are not included here. |
| [`docs/`](docs/), [`tests/`](tests/) | Design and history, the research record, project policy, and regression tests. Start with the current policy before following setup instructions in older notes. |
| [`scripts/`](scripts/), [`manifests/`](manifests/), [`colab/`](colab/), [`archive/`](archive/) | Preflight, experiment and recovery tooling; historical artifact manifests and notebooks; inactive workflow definitions. These files document earlier infrastructure, not an instruction to use it today. |
| [`memory/`](memory/) | Documentation of local preferences, session state, and learned lessons. Personal run state is not part of the source distribution. |

## Research across branches

`main` holds the runtime and research record. Many later experiments live on separate branches, often in stacks. The links below point to specific commits, not the latest moving branch tip. A design, a passing preflight, and a scored experiment are different levels of evidence.

| Research area | Questions and starting points |
| --- | --- |
| **Specialization and joint work** | Can several small workers cover different failure modes, rather than repeat the same mistake? See the [historical architecture](docs/TRUE_ARCHITECTURE.md), [specialist evaluations](training/reports/SUMMARY.md), and [checked deliveries](training/reports/checked-work.md). |
| **Skill growth, selection and forgetting** | Can a new generation learn more without silently trading away older skills? See [parent/candidate records](docs/reads/latest.md), [verified method reuse](training/reports/retained-skills/README.md), [switch retention](https://github.com/Arnav123-s/HiveMIND0.2/blob/a892d0747f0e7b2d2aba0c06590d3c2b1a408e5b/training/experiments/CORE_K13.md), and [bounded replay](https://github.com/Arnav123-s/HiveMIND0.2/blob/2b58a72bb6897eed79b7ad904747546075b54a33/results/k27-simhash-replay/README.md). |
| **Binary learning rules** | Test the training loop itself: evidence accumulation, flip scheduling and timing, controls that preserve the baseline, and diagnostics of which switch edits matter. See the [binary trainer design](https://github.com/Arnav123-s/HiveMIND0.2/blob/0e6a5462adb3e7bc6333409639345a75361406ea/training/experiments/BINARY_SPEC.md) and [first-loss discriminator](https://github.com/Arnav123-s/HiveMIND0.2/blob/8efe430eb8e722e90c9f78997f9a31eccc60b997/training/BITNATIVE_DISCRIMINATOR.md). |
| **Representation, context and capability** | Test what a small model can express: new ways to pair binary features, context beyond the short window, and causal document-local memory. See [paired binary features](https://github.com/Arnav123-s/HiveMIND0.2/blob/fdda97fb7af72be0a8f936d5988d8edfe732a2e4/docs/k23-architecture-representation.md), [long-range capability](https://github.com/Arnav123-s/HiveMIND0.2/blob/00f3255c786219a5515799bbc2d29d6c6984ea43/docs/k20b-learned-long-range.md), and the [document-local counter preflight](https://github.com/Arnav123-s/HiveMIND0.2/blob/08c84b8404e9d99c31f8ee94c5df2e79767ac3f6/results/k29-perdoc-count-mixer/README.md). |
| **Systems and laptop runtime** | Measure packed matrix operations, CPU cache and memory cost, incremental inference, bounded local adaptation, and platform parity. See [ternary kernel measurements](docs/KERNELS.md), the [binary CPU engine](https://github.com/Arnav123-s/HiveMIND0.2/blob/0f5f17475dfc8895d1cd4d3c9e96122e31e3bfe2/bench/cpu/S-W2.md), and the [standalone runtime notes](https://github.com/Arnav123-s/HiveMIND0.2/blob/f18d25843ffb49b1eb6726a5716e5943396e57de/bench/cpu/STANDALONE.md). GPU experiments are research comparisons, not a laptop deployment requirement. |
| **Exact representation and compression** | Can boundaries and local structure describe a grid exactly? How much of the gain survives a matched control? See the [Round 11 ablation](https://github.com/Arnav123-s/HiveMIND0.2/blob/836a4b4d8482f58772b9dea3342c17c89b1f1df4/training/reports/FRACTAL_ROUND11_BOUNDARY_MATCHED_ABLATION.md) and [999-shuffle control](https://github.com/Arnav123-s/HiveMIND0.2/blob/0628f4746f546232bd519b76a28317698b968578/training/reports/FRACTAL_ROUND11_WIRE_SHUFFLE_NULL.md). |

For the full set of existing lines, browse [branches](https://github.com/Arnav123-s/HiveMIND0.2/branches). For the earlier history, start with [the project overview](docs/OVERVIEW.md). Old architecture and experiment notes are historical evidence; the [current repository policy](docs/REPO-POLICY.md) takes precedence over their infrastructure instructions.

## Three findings that shaped the project

- **A capable worker does not guarantee a correct delivery.** Two workers printed the same correct rainfall total, but one wrote a malformed CSV. Checking the file let the revised coordinator deliver the valid CSV in that replay with no new model calls. The [delivery report](training/reports/checked-work.md) also records cases where both workers made the same mistake.
- **The same score can hide learning and forgetting at once.** A [generation 47 recount](training/reports/retained-skills/README.md) found 47 of 64 for both parent and candidate, yet each solved two tasks the other missed. That is why retaining earlier abilities needs its own tests.
- **A structure claim needs a control that keeps everything else fixed.** Holding the improved boundary fixed, the [grid experiment](https://github.com/Arnav123-s/HiveMIND0.2/blob/836a4b4d8482f58772b9dea3342c17c89b1f1df4/training/reports/FRACTAL_ROUND11_BOUNDARY_MATCHED_ABLATION.md) reduced indexed record cost from 3,349 to 2,460 bits while retaining all 160 tested scales. The shuffled controls did not show a comparable gain. This is evidence about the tested fixture, not arbitrary data or trained models.

## Run and reproduce

From the repository root, on a system with a POSIX shell and Python 3, use this no-model smoke check:

```sh
sh ./hive exposure --help
```

This checks the CLI and prints its CSV interface; it does not run a model or reproduce the tide result. Some older examples require a saved rule, dataset, model weights, or runtime artifacts not distributed on `main`. To reproduce a specific result, start from its pinned revision and read the report's prerequisites, commands, and expected outputs. Match the hardware, workload, and baseline before comparing speed or quality. [Local development](LOCAL-DEVELOPMENT.md) · [Repository policy](docs/REPO-POLICY.md)

Use local or explicitly permitted experiment infrastructure; GitHub Actions does not run this project's training or evaluations. Isolate the local runtime from credentials and signed-in browser profiles. Generated Python is disabled by default, the API binds to loopback, and persistent service installation is opt-in. Inspect any setup or recovery script before running it.
