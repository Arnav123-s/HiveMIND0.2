# HiveMIND0.2

**Can a model built from binary switches learn new skills on a laptop without losing the ones it already has?**

HiveMIND is a CPU-first machine learning research project. It builds and tests one-bit training methods, packed CPU inference, and ways to retain useful skills while learning new ones. Earlier work explored a related question at the system level: can small specialist models share a base model, divide up a task, and check the result before delivering it?

The goal is useful learning on ordinary hardware. The evidence here is a collection of specific experiments, not a claim that the system has reached that goal.

## Research map

| Track | What it studies | Start here |
| --- | --- | --- |
| **Binary training** | One-bit weights, integer evidence counters, and rules for when a weight should flip. Experiments separate changes to the optimizer from changes to the architecture or data. | [Binary training design](https://github.com/Arnav123-s/HiveMIND0.2/blob/0e6a5462adb3e7bc6333409639345a75361406ea/training/experiments/BINARY_SPEC.md) |
| **CPU inference and on-device learning** | Packed bit operations, CPU-specific kernels, memory and latency budgets, and bounded updates on a laptop. Some development branches use GPU runs as research comparisons, not as the deployment target. | [CPU engine experiments](https://github.com/Arnav123-s/HiveMIND0.2/blob/0f5f17475dfc8895d1cd4d3c9e96122e31e3bfe2/bench/cpu/S-W2.md) |
| **Continual learning** | Whether switch edits, constrained updates, or replay preserve old behavior while learning new data. The evaluations distinguish retention, new learning, and the cost of each. | [Switch-retention experiment](https://github.com/Arnav123-s/HiveMIND0.2/blob/a892d0747f0e7b2d2aba0c06590d3c2b1a408e5b/training/experiments/CORE_K13.md) |
| **Lossless binary structure** | Whether local patterns and boundary information can encode binary grids exactly, and how much each part actually costs. | [Matched compression ablation](https://github.com/Arnav123-s/HiveMIND0.2/blob/836a4b4d8482f58772b9dea3342c17c89b1f1df4/training/reports/FRACTAL_ROUND11_BOUNDARY_MATCHED_ABLATION.md) · [999-shuffle control](https://github.com/Arnav123-s/HiveMIND0.2/blob/0628f4746f546232bd519b76a28317698b968578/training/reports/FRACTAL_ROUND11_WIRE_SHUFFLE_NULL.md) |
| **Small-model teams** | A historical role-based runtime and a later ternary model with small learned adapters. Separate checks ask whether a worker found the right answer and whether the system delivered the right artifact. | [Checked deliveries](training/reports/checked-work.md) · [Keeping and choosing old methods](training/reports/retained-skills/README.md) |

## What the experiments found

- **Agreement is not enough.** Two workers both printed the correct rainfall total, but one wrote a malformed CSV. Checking the file rather than the printed answer let the revised coordinator deliver the valid CSV in that replay, with no extra model calls. The [delivery report](training/reports/checked-work.md) also records cases where both workers contained the same error.
- **An unchanged score can conceal forgetting.** In [generation 47](docs/reads/g47.md), the parent and candidate both scored 47/64 on the same tasks. They each solved two tasks the other missed. The recount also found a gain on taught hard families and a loss on held-out ones. In a later [matched comparison](docs/reads/latest.md), g83 was rejected after scoring 54/64 against its parent's 56/64.
- **Spatial structure helped on a specific binary-grid fixture.** With the improved boundary fixed, a causal interior model reduced indexed record cost from 3,349 to 2,460 bits while preserving all 160 tested scales. The [shuffle study](https://github.com/Arnav123-s/HiveMIND0.2/blob/0628f4746f546232bd519b76a28317698b968578/training/reports/FRACTAL_ROUND11_WIRE_SHUFFLE_NULL.md) found no comparable saving after shuffling interiors under matched boundary conditions. This is evidence about that fixture, not a compression result for arbitrary data or trained models.

## Explore the repository

- **`main`:** [local CLI](team/cli.py), [ternary runtime](team/ternary.py), [experiment code](training/experiments/), [test suite](tests/), and [historical generation reports](docs/PROGRESS.md). The ternary reports describe an earlier research line, not the current direction of the binary programme.
- **Research branches:** the linked experiments are pinned to specific commits. Not every branch is merged, and a passing component check or a packaged notebook is not the same as a completed scientific run. Read each result with its test conditions and controls.
- **Try the CLI without a model:** from the repository root, on a system with a POSIX shell and Python 3, run `sh ./hive exposure --help`. This checks the local CLI and shows the sensor CSV interface. The archived tide example requires a CSV and a saved rule not bundled on `main`; full model runs also require separately obtained, trusted assets. This repository is not a hosted assistant or a turnkey model download.

## Running experiments safely

Follow the [repository policy](docs/REPO-POLICY.md). GitHub Actions is not used for training or evaluation; [archived workflows](archive/workflows/) are historical. Keep local runs isolated from credentials and signed-in browser profiles. The local API is loopback-only and generated Python is disabled by default. Review setup scripts before running them.
