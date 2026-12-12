"""Matched real 2x512 updates and single-row forwards on the full CPU graph."""
from pathlib import Path


from .data import load_data
from .measure import Timer, identity, digest
from .model import start


def worker(seed, treated, barrier, args):
    timer = Timer(args["cpus"], barrier)
    train, _ = load_data(args["archive"], pilot=True)
    model, trainer = start(seed, treated, full=True)
    initial = identity(model, trainer)
    if treated:
        before = trainer.bits[-1].clone()
    losses = []
    for i in range(8):
        if i % 2 == 0:
            timer.pin((i // 2) % 2)
        losses.append(timer.step(model, trainer, train["A"][i], i))
    timer.forward(model, train["A"][8:], warm=2, count=12)
    result = dict(seed=seed, treated=treated, initial=initial, clocks=trainer.clocks(),
                  losses=losses, capacity=trainer.capacity, rng=digest(trainer.rng.get_state()),
                  **timer.receipt())
    if treated:
        from .packed import export
        result["head_changes"] = [int(x.sum()) for x in (before != trainer.bits[-1]).chunk(2)]
        result["grad_norms"] = [float(g.norm()) for g in model.memory.weight.grad.chunk(2)]
        result["files"] = export(Path(args["out"]) / "checkpoint", model, trainer, train["A"][17, 0])
    return result
