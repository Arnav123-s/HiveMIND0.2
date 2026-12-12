"""Exactly one learning trajectory per (seed, arm), on at most two CPU lanes."""
from time import process_time

import torch

from ..k20b import data, lanes, pilot
from ..k20b.attribution import FarShuffle
from ..k20b.measure import Timer, digest, identity
from ..k20b.model import start
from . import audit, panels

ARMS = ("bare", "fixed", "trained")
STEPS = 2 * pilot.UPDATES
WAITS = 387  # 256 steps + 8 placements + 2 scores + 121 replay rendezvous
DISTANT_AGE = 128
FIXED_BITS = digest(torch.eye(128, dtype=torch.uint8))


def schedule(local):
    """Keep the timed comparison simultaneous. Pack two fixed jobs per wave."""
    seeds = (pilot.PILOT_SEED,) if local else panels.SEEDS
    for i in range(0, len(seeds), 2):
        group = seeds[i:i+2]
        for j, seed in enumerate(group):
            yield i+j, [(seed, "bare"), (seed, "trained")]
        yield i, [(seed, "fixed") for seed in group]


def fix_match_table(model, trainer):
    """Use the existing lagged k[s] = q[s-1] read with identity switches.

    On a centered embedding z, (alpha I + beta 11') z = alpha z. The
    attention keys and queries therefore compare the same coordinates.
    The original following-byte value, signed gate and RNG draws stay intact.
    """
    pilot.freeze_head(model, trainer)
    # Exclude both parameters entirely, including their Adam state. BiVote
    # still computes their raw gradients and runs the normal backbone step.
    opt = trainer.opt
    a, b = opt.param_groups[-1]["params"]
    if a is not trainer.alpha[-1] or b is not trainer.beta[-1]:
        raise ValueError("unexpected head optimizer group")
    opt.param_groups.pop()
    del opt.moments[-2:]
    trainer.bits[-1].copy_(torch.eye(model.d, dtype=torch.uint8))
    trainer.install()


class SwitchTrace:
    """Count transitions between consecutive steps, including later reversals."""
    def __init__(self, model, trainer, fixed):
        self.fixed = fixed
        self.alpha = trainer.alpha[-1].detach().clone()
        self.beta = trainer.beta[-1].detach().clone()
        self.draw = digest(trainer.bits[-1], trainer.evid[-1], self.alpha, self.beta,
                           trainer.extra_rng.get_state())
        if fixed:
            fix_match_table(model, trainer)
        self.initial = trainer.bits[-1].clone()
        self.previous = self.initial, self.alpha, self.beta
        self.updates, self.scale_updates = [], []

    @torch.no_grad()
    def observe(self, trainer):
        current = trainer.bits[-1], trainer.alpha[-1], trainer.beta[-1]
        bits, a, b = [int(torch.count_nonzero(x != y))
                      for x, y in zip(current, self.previous, strict=True)]
        self.updates.append(bits)
        self.scale_updates.append([a, b])
        if self.fixed:
            if bits or trainer.eta_mult[-1] != 0:
                raise RuntimeError("fixed switches moved or were re-enabled")
            if a or b:
                raise RuntimeError("fixed scales moved")
        else:
            self.previous = tuple(x.clone() for x in current)

    def receipt(self, trainer):
        return dict(initial_draw=self.draw, initial_head_bits=digest(self.initial),
                    final_head_bits=digest(trainer.bits[-1]), head_updates_by_step=self.updates,
                    head_updates=sum(self.updates), extra_rng=digest(trainer.extra_rng.get_state()),
                    initial_scales=digest(self.alpha, self.beta),
                    final_scales=digest(trainer.alpha[-1], trainer.beta[-1]),
                    scale_updates_by_step=self.scale_updates,
                    scale_updates=sum(map(sum, self.scale_updates)),
                    changes=[int(c.sum()) for c in (trainer.bits[-1] != self.initial).chunk(2)],
                    alpha_changed=int((self.alpha != trainer.alpha[-1]).sum()),
                    beta_changed=int((self.beta != trainer.beta[-1]).sum()))


def score_span(model, rows, span):
    """Use K20b's existing bypass (0) or null-preserving near mask (128)."""
    if model.span is not None:
        raise ValueError("expected intact read")
    try:
        model.span = span
        return pilot.score(model, rows)
    finally:
        model.span = None


def score_final(model, arm, held, result):
    # Only panel work common to pilot and screen enters the expansion term.
    tick = process_time()
    result["a_after_b_off"] = (result["a_after_b"] if arm == "bare"
                               else score_span(model, held["A"], 0))
    primary = torch.cat((held["B"], held["C"]))
    result["b_c"] = pilot.score(model, primary)
    if arm == "trained":
        result["distant_off"] = score_span(model, primary, DISTANT_AGE)
    elapsed = process_time() - tick
    if result["pilot"] and arm != "bare":
        result["shuffled"] = pilot.score(FarShuffle(model), primary)
    return elapsed


def worker(first_seed, second, barrier, args):
    jobs = args["jobs"]
    if first_seed != jobs[0][0] or any(arm not in ARMS or
            (seed != pilot.PILOT_SEED if args["pilot"] else seed not in panels.SEEDS)
            for seed, arm in jobs):
        raise ValueError("unregistered seed or arm")
    if second and len(jobs) == 1:
        # Pilot only. A passive socket peer preserves the same pin/barrier code.
        if not args["pilot"]:
            raise ValueError("incomplete screen wave")
        for _ in range(WAITS):
            barrier.wait()
        return dict(arm="idle")

    seed, arm = jobs[int(second)]
    timer = Timer(args["cpus"], barrier)
    train, held = panels.load_data(args["archive"], seed)
    has_head = arm != "bare"
    model, trainer = start(seed, has_head)
    result = dict(seed=seed, arm=arm, pilot=args["pilot"], initial=identity(model, trainer),
                  capacity=trainer.capacity, batches=digest(*(w[:pilot.UPDATES] for w in train.values())),
                  panels=digest(*held.values()), targets=len(held["B"]) * (data.CTX-data.BURN) * 2)
    if has_head:
        trace = SwitchTrace(model, trainer, arm == "fixed")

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
        result["a_after_" + role.lower()] = pilot.score(model, held["A"])
        eval_cpu += process_time() - tick

    timer.forward(model, train["A"], warm=10, count=96)
    result.update(timer.receipt(), clocks=trainer.clocks(), rng=digest(trainer.rng.get_state()),
                  losses=losses, final_bits=digest(*trainer.bits))
    result["eval_cpu_s"] = eval_cpu + score_final(model, arm, held, result)
    if has_head:
        result.update(trace.receipt(trainer))
        result["snapshot"] = audit.save(args["out"], result, trainer, trace.initial)
    return result


def run_wave(index, jobs, cpus, archive, local, wall_s, cpu_s, out):
    args = dict(archive=archive, cpus=cpus, pilot=local, jobs=jobs, out=str(out))
    pair = lanes.run_pair(worker, jobs[0][0], index, cpus, args, timeout=wall_s, cpu_budget=cpu_s)
    # Only the transport uses the K20b control/treatment names.
    resources = pair["resources"]
    resources["workers"] = [resources.pop(side) for side in lanes.ARMS]
    return dict(arms=[pair[side] for side in lanes.ARMS], resources=resources)
