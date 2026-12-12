"""From the original source tree, check the first two training losses only, without scoring."""
import json
import os
from pathlib import Path

root = Path(__file__).resolve().parent
current = json.loads((root / "pilot/falsifier.json").read_bytes())["body"]["treatment"]
archived = json.loads(Path("results/k20b-learned-long-range/pilot.json").read_bytes())["body"]["treatment"]
for name in ("initial", "rng", "panels", "batches", "seed", "targets", "capacity"):
    assert current[name] == archived[name]
print("Matched original seed, capacity, initial shared state, final common RNG, batches, panels and target count")
os.sched_setaffinity(0, {current["placements"][0]})
import torch
from training.experiments.k20b import data, model, measure
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
books, _ = data.load_data(os.environ["K13_ARCHIVE"], pilot=True)
m, tr = model.start(977, True)
assert measure.identity(m, tr) == current["initial"]
assert measure.digest(tr.bits[-1], tr.evid[-1], tr.alpha[-1], tr.beta[-1],
                      tr.extra_rng.get_state()) == current["initial_head"]
losses = [model.update(m, tr, row, i) for i, row in enumerate(books["A"][:2])]
print("Archived pilot first two training losses", archived["losses"][:2])
print("Original code on current host           ", losses)
print("Treated lane on current host            ", current["losses"][:2])
assert losses == current["losses"][:2]
print("Current-host prefix matches original code. No evaluation or timing.")
