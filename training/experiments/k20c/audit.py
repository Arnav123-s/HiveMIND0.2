"""Optional post-hoc interventions on saved final weights. Never train here."""
import hashlib
import io
from pathlib import Path
from statistics import fmean

import torch

from ..k20b import pilot
from ..k20b.attribution import reach
from ..k20b.decision import check, positive
from ..k20b.measure import digest
from ..k20b.model import start
from . import panels


def _path(folder, arm):
    return Path(folder) / f"{arm['seed']}-{arm['arm']}.pt"


def _tensors(trainer):
    # install() reconstructs the dense projections, so store only their
    # switches and scales plus the shared embedding and normalization weights.
    return [*trainer.bits, *trainer.alpha, *trainer.beta, *trainer.opt.param_groups[0]["params"]]


def save(folder, arm, trainer, initial):
    buffer = io.BytesIO()
    torch.save([initial, *_tensors(trainer)], buffer)
    with _path(folder, arm).open("xb") as f:
        f.write(buffer.getbuffer())
    return hashlib.sha256(buffer.getbuffer()).hexdigest()


def replay(folder, arm, archive):
    raw = _path(folder, arm).read_bytes()
    check(hashlib.sha256(raw).hexdigest() == arm["snapshot"], "snapshot digest mismatch")
    initial, *saved = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    train, held = panels.load_data(archive, arm["seed"])
    model, trainer = start(arm["seed"], True)
    with torch.no_grad():
        for dest, src in zip(_tensors(trainer), saved, strict=True):
            dest.copy_(src)
        trainer.install()
    check(digest(initial) == arm["initial_head_bits"] and digest(*trainer.bits) == arm["final_bits"]
          and digest(trainer.alpha[-1], trainer.beta[-1]) == arm["final_scales"]
          and digest(*held.values()) == arm["panels"], "wrong snapshot or text")
    check(pilot.score(model, held["A"]) == arm["a_after_b"], "different Emma replay")
    try:
        model.span = 0
        check(pilot.score(model, held["A"]) == arm["a_after_b_off"], "different head-off Emma replay")
    finally:
        model.span = None
    gradients = reach(model, train["A"][0])
    check([g["size"] for g in gradients] == [128**2 * n for n in (3, 1, 4, 4, 1)]
          and all(0 < g["changed"] <= g["size"] and positive(g["delta_norm"]) for g in gradients),
          "missing distant gradients")
    primary = torch.cat((held["B"], held["C"]))
    d = pilot.intervene(model, trainer, initial, primary, arm["b_c"])
    check(d["changes"] == arm["changes"], "different final switches")
    if arm["arm"] == "trained":
        check(d["trained_near"] == arm["distant_off"], "different distant-off replay")
    else:
        check(all(d["trained"+s] == d["reset"+s] for s in ("", "_near", "_far_shuffle")),
              "fixed reset differs")
    if arm["pilot"]:
        check(d["trained_far_shuffle"] == arm["shuffled"], "different shuffle replay")
    return dict(reach=gradients, ablation=d,
                shuffle_cost=fmean(d["trained_far_shuffle"]) - fmean(d["trained"]))
