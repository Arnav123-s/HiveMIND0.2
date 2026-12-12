"""Exactly one learning trajectory per (seed, arm), on at most two CPU lanes."""
from time import process_time

import torch

from ..k20b import data, lanes, pilot
from ..k20b.attribution import reach
from ..k20b.measure import Timer, digest, identity
from ..k20b.model import start

ARMS = ("bare", "frozen", "trained")
STEPS = 2 * pilot.UPDATES
WAITS = 387  # 256 steps + 8 placements + 2 scores + 121 replay rendezvous


def schedule(local):
    """Keep the timed comparison simultaneous. Pack two frozen jobs per wave."""
    seeds = (pilot.PILOT_SEED,) if local else pilot.SEEDS
    for i in range(0, len(seeds), 2):
        group = seeds[i:i+2]
        for j, seed in enumerate(group):
            yield i+j, [(seed, "bare"), (seed, "trained")]
        yield i, [(seed, "frozen") for seed in group]


class SwitchTrace:
    """Count actual bit transitions, including any later undone. Never time this."""
    def __init__(self, model, trainer, frozen):
        self.frozen = frozen
        self.initial = trainer.bits[-1].clone()
        self.previous = self.initial
        self.alpha = trainer.alpha[-1].detach().clone()
        self.beta = trainer.beta[-1].detach().clone()
        self.head = digest(self.initial, trainer.evid[-1], self.alpha, self.beta,
                           trainer.extra_rng.get_state())
        self.updates = []
        if frozen:
            pilot.freeze_head(model, trainer)

    def observe(self, trainer):
        bits = trainer.bits[-1]
        changes = int(torch.count_nonzero(bits != self.previous))
        self.updates.append(changes)
        if self.frozen and (changes or trainer.eta_mult[-1] != 0 or not torch.equal(bits, self.initial)):
            raise RuntimeError("frozen switches moved or were re-enabled")
        self.previous = bits.clone()

    def receipt(self, trainer):
        return dict(initial_head=self.head, initial_head_bits=digest(self.initial),
                    final_head_bits=digest(trainer.bits[-1]), head_updates_by_step=self.updates,
                    head_updates=sum(self.updates), extra_rng=digest(trainer.extra_rng.get_state()),
                    alpha_changed=int((self.alpha != trainer.alpha[-1]).sum()),
                    beta_changed=int((self.beta != trainer.beta[-1]).sum()))


def worker(first_seed, second, barrier, args):
    jobs = args["jobs"]
    if first_seed != jobs[0][0] or any(arm not in ARMS or
            (seed != pilot.PILOT_SEED if args["pilot"] else seed not in pilot.SEEDS)
            for seed, arm in jobs):
        raise ValueError("unregistered seed or arm")
    if second and len(jobs) == 1:
        # Pilot only. A passive socket peer preserves the same pin/barrier code.
        # It never builds a model or touches the data. Its costs are charged.
        if not args["pilot"]:
            raise ValueError("incomplete screen wave")
        for _ in range(WAITS):
            barrier.wait()
        return dict(arm="idle")

    seed, arm = jobs[int(second)]
    timer = Timer(args["cpus"], barrier)
    train, panels = data.load_data(args["archive"], pilot=args["pilot"])
    has_head = arm != "bare"
    model, trainer = start(seed, has_head)
    result = dict(seed=seed, arm=arm, pilot=args["pilot"], initial=identity(model, trainer),
                  capacity=trainer.capacity, batches=digest(*(w[:pilot.UPDATES] for w in train.values())),
                  panels=digest(*panels.values()), targets=len(panels["B"]) * (data.CTX-data.BURN) * 2)
    if has_head:
        trace = SwitchTrace(model, trainer, arm == "frozen")

    losses, eval_cpu = [], 0.
    for role in "AB":
        for i, w in enumerate(train[role][:pilot.UPDATES]):
            if i % 32 == 0:
                timer.pin((i // 32) % 2)
            losses.append(timer.step(model, trainer, w, len(losses)))
            if has_head:
                trace.observe(trainer)
        barrier.wait()
        tick = process_time()
        result["a_after_" + role.lower()] = pilot.score(model, panels["A"])
        eval_cpu += process_time() - tick

    timer.forward(model, train["A"], warm=10, count=96)
    result.update(timer.receipt(), clocks=trainer.clocks(), rng=digest(trainer.rng.get_state()),
                  losses=losses, final_bits=digest(*trainer.bits))
    tick = process_time()
    primary = torch.cat((panels["B"], panels["C"]))
    result["b_c"] = pilot.score(model, primary)
    if has_head:
        result.update(trace.receipt(trainer))
        result["reach"] = reach(model, train["A"][0])
        result["ablation"] = pilot.intervene(model, trainer, trace.initial, primary, result["b_c"])
        result["shuffled"] = result["ablation"]["trained_far_shuffle"]
    else:
        # No lagged head, hence the intervention is the identity. Actually replay it.
        result["shuffled"] = pilot.score(model, primary)
    result["eval_cpu_s"] = eval_cpu + process_time() - tick
    return result


def run_wave(index, jobs, cpus, archive, local, wall_s, cpu_s):
    args = dict(archive=archive, cpus=cpus, pilot=local, jobs=jobs)
    pair = lanes.run_pair(worker, jobs[0][0], index, cpus, args, timeout=wall_s, cpu_budget=cpu_s)
    # The K20b transport calls its two sockets control/treatment. Use lane order
    # only here. All scientific receipts identify the arm and seed explicitly.
    resources = pair["resources"]
    resources["workers"] = [resources.pop(side) for side in lanes.ARMS]
    return dict(arms=[pair[side] for side in lanes.ARMS], resources=resources)
