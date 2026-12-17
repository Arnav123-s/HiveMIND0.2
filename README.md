# HiveMIND0.2

HiveMIND is a CPU-first research project on making small models more useful together. This repository is a recovered **source and research record**, not a hosted assistant or a turnkey model download. It contains the agent runtime, training and evaluation code, tests, and selected experiment records. Model weights, raw datasets, and the original Git history are not bundled.

## Start here

- [Repository policy](docs/REPO-POLICY.md): run experiments locally, on Kaggle, or on Hugging Face. Do not use GitHub Actions for training or evaluation.
- [Checked work](training/reports/checked-work.md): examples of evaluated tasks and file deliveries, including what the checks did and did not establish.
- [Historical project overview](docs/OVERVIEW.md): background on the earlier runtime and experiments. Follow current policy over any old setup guidance.
- [Generation records](docs/reads/latest.md): historical experiment results, not live service status. The recorded g83 candidate was dropped after scoring 54 versus 56 on matched deliveries.
- [Tests](tests/) and [experiment code](training/experiments/): what is available to inspect in this checkout.

## How the research fits together

The repository contains an older role-based team and a later ternary-model research line. In the latter, small adapter edits specialize a shared model for different work. The code compares candidate changes on paired tasks and checks selected outputs before delivery. Agreement between models is evidence to inspect, not a guarantee that an answer is correct.

The local command entry point is [`hive`](hive), which calls [`team/cli.py`](team/cli.py). For a no-model smoke check on a Linux shell with Python 3:

```sh
sh ./hive exposure --help
```

That command shows the CSV interface. The old tide demo cannot be reproduced from this checkout alone: the example CSV and saved rule are not tracked. Full model runs likewise need separately restored, trusted assets.

## Runtime and safety

- **Do not dispatch GitHub workflows.** Old growth, chat, and evaluation workflows under [`archive/workflows/`](archive/workflows/) are historical. The K11b workflow is archived there too; there are no active workflow files in this checkout.
- **Review setup before running it.** Setup installs dependencies and checks the test suite; it does not fetch old state or start a service by default. Persistent installation requires `HIVE_INSTALL_SERVICE=1`. These scripts are not a turnkey quickstart.
- **Keep the runtime isolated.** Use a separate low-privilege account or disposable environment with no access to personal credentials or signed-in browser profiles. The API binds only to IPv4 loopback. Generated Python is disabled until there is an isolated runner. Local checkpoint loading is restricted to tensor-compatible data, and older packed cells are preserved separately if rejected; they may need regeneration. Stop any running service and back up local state before restoring. Restore only local archives with a SHA-256 obtained separately from a trusted record.
- **Keep private inputs out of reports and logs.** Task traces, generated files, and browser screenshots may contain data from a run. Review them before sharing.

The older project guides and workflow references remain useful as research history. If they conflict with the current repository policy, follow the policy.
