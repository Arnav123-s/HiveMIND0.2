"""Paired checkpoint-swap retention harness for synchronous MuonBiVote.

Run explicitly with python -m training.experiments.micro_lab_swap. Nothing
calls this driver from the existing micro-lab or generation path.
"""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random

import torch

from training.experiments import micro_lab as lab


PAIRS = {"add-mul": ("add", "mul"), "copyrev-logic": ("copyrev", "logic")}
ARMS = ("P", "C", "R", "C2")


@dataclass(frozen=True)
class Config:
    pair: str
    seed: int
    phase1: int
    phase2: int
    savings_max: int
    dim: int = 64
    bs: int = 256
    held_seed: int = 777000
    held_n: int = 4096

    def __post_init__(self):
        if self.pair not in PAIRS or min(self.phase1, self.phase2, self.bs, self.held_n) < 1:
            raise ValueError("invalid task pair or nonpositive phase/batch/held size")
        if self.savings_max < 0:
            raise ValueError("savings_max must be nonnegative")

    @property
    def horizon(self):
        return self.phase1 + self.phase2


def snapshot_steps(total):
    if total < 1:
        raise ValueError("phase 2 must be positive")
    return sorted({s for s in (10, 30, 100, 300, 1000, total) if s <= total})


class Cell:
    """Same initialization and ungated update as run_cell, with a step clock.

    Full state at update boundaries, including RNGs, optimizer moments, shared
    float model parameters and installed weights. Checkpoints are trusted local
    files. Telemetry is external to the trainer and never affects the updates.
    """
    def __init__(self, config):
        self.config = config
        torch.manual_seed(config.seed)
        self.model = lab.Tiny(d=config.dim)
        self.tr = lab.BiVote(self.model, gamma=.98, tau=64, ortho=True,
                            total_steps=config.horizon, seed=config.seed)
        self.rng = random.Random(config.seed)
        self.step = 0
        self.spec = {**asdict(config), "trainer": "bin-muonbivote",
                     "gamma": .98, "tau": 64, "margin_gate": False}

    def train(self, task, *, skip_correct=False):
        x, y = lab.make_batch(task, self.rng, self.config.bs)
        self.step += 1
        _, skipped = lab._sync_update(self.model, self.tr, x, y,
                                      min(1., self.step / self.config.horizon),
                                      skip_correct=skip_correct)
        return int(skipped.sum()) if skipped is not None else 0

    def state(self):
        # The legacy helper returns live references; detach the snapshot from
        # ongoing training (including optimizer tensor storage).
        return copy.deepcopy(lab._cell_state(
            self.model, self.tr, self.rng, self.spec, self.step, {}))

    def restore(self, state):
        state = copy.deepcopy(state)
        lab._restore_cell(state, self.model, self.tr, self.rng, self.spec)
        self.step = state["step"]

    def save(self, path):
        torch.save(self.state(), path)

    def load(self, path):
        self.restore(torch.load(path, map_location="cpu", weights_only=True))

    def score(self, held):
        return lab.exact_match(self.model, held)


def reset_counters(cell):
    """Resample the trainer's original iid uniform(-32, 32) distribution.

    Use a separate reproducible RNG domain (no advance of vote/data RNG).
    """
    gen = torch.Generator().manual_seed(cell.config.seed + 1000003)
    for c in cell.tr.evid:
        c.copy_(torch.randint(-32, 33, c.shape, dtype=c.dtype, generator=gen))


# Each tuple selects S1 (True) or the phase-2 snapshot (False), in
# (bits, alpha/beta, all other floats) order. Keep the original three keys.
SWAP_GROUPS = {
    "as_is": (False, False, False),
    "s1_bits": (True, False, False),
    "s1_floats": (False, True, True),
    "s1_ab": (False, True, False),
    "s1_other": (False, False, True),
    "s1_bits_ab": (True, True, False),
    "s1_bits_other": (True, False, True),
    "s1_all": (True, True, True),
}


def _swap_optimizer(ab_source, other_source):
    """BiVote's group 0 owns shared floats, group 1 owns log(alpha)/beta."""
    out = {"state": {}, "param_groups": []}
    for i, source in enumerate((other_source, ab_source)):
        opt = source["optimizer"]
        group = copy.deepcopy(opt["param_groups"][i])
        out["param_groups"].append(group)
        for param in group["params"]:
            if param in opt["state"]:
                out["state"][param] = copy.deepcopy(opt["state"][param])
    return out


def swapped_state(snapshot, bit_source, ab_source, other_source, bit_names):
    """Counter-preserving hybrid of independent bits, alpha/beta, other floats.

    QLinear weight tensors are derived caches, not independent float weights.
    Reinstall them after restoring the hybrid. Optimizer moments follow their
    respective float groups. Integer counters/clocks and RNGs stay on snapshot.
    """
    out = copy.deepcopy(snapshot)
    out["trainer"]["state"] = copy.deepcopy(bit_source["trainer"]["state"])
    out["trainer"]["_inst_bits"] = copy.deepcopy(bit_source["trainer"]["state"])
    for name, value in other_source["model"].items():
        if name not in bit_names and value.is_floating_point():
            out["model"][name] = value.clone()
    for name in ("log_a", "alpha", "alpha_0", "beta", "log_s"):
        if name in ab_source["trainer"]:
            out["trainer"][name] = copy.deepcopy(ab_source["trainer"][name])
    for name in ("eta_mult", "thresholds", "flip_ema", "margin_scale", "_lowbit_grads"):
        if name in other_source["trainer"]:
            out["trainer"][name] = copy.deepcopy(other_source["trainer"][name])
    out["optimizer"] = _swap_optimizer(ab_source, other_source)
    out["grads"] = copy.deepcopy(other_source["grads"])
    return out


def swap_evaluate(cell, s1, held, *, existing=None):
    """Evaluate the full 2^3 factorial; preserve any already-computed scores."""
    snapshot = cell.state()
    names = {name + ".weight" for name, m in cell.model.named_modules()
             if isinstance(m, lab.QLinear)}
    scores = dict(existing or {})
    try:
        for key, groups in SWAP_GROUPS.items():
            if key in scores:
                continue
            if key == "as_is":
                scores[key] = cell.score(held)
                continue
            bits, ab, other = (s1 if use_s1 else snapshot for use_s1 in groups)
            cell.restore(swapped_state(snapshot, bits, ab, other, names))
            cell.tr.install()
            scores[key] = cell.score(held)
        return scores
    finally:
        cell.restore(snapshot)


def refit_scales(cell, task, held, *, steps=50):
    """Fit only log(alpha)/beta with the snapshot's AdamW moments and LR.

    The supplied cell is an evaluation copy. Bits, counters, shared weights
    and shared optimizer state stay fixed; the trainer clock and RNGs are not
    advanced. All arms see the same independent, paired task-A refit stream.
    """
    seed = cell.config.seed + 2000003
    rng = random.Random(seed)
    tr = cell.tr
    shared = tr.opt.param_groups[0]["params"]
    saved_grads = [p.grad for p in shared]
    for p in shared:
        p.grad = None
    try:
        for _ in range(steps):
            x, y = lab.make_batch(task, rng, cell.config.bs)
            loss = torch.nn.functional.cross_entropy(
                cell.model(x).reshape(-1, lab.VOCAB), y.reshape(-1))
            grads = torch.autograd.grad(loss, [m.weight for m in tr.layers])
            with torch.no_grad():
                for i, g in enumerate(grads):
                    a = tr._alpha(i)
                    tr.log_a[i].grad = (g * (a[:, None] * tr.state[i])).sum(dim=1)
                    tr.beta[i].grad = g.sum(dim=1)
                tr.opt.step()
                tr.install()
        return {"steps": steps, "exact_match": cell.score(held), "data_seed": seed}
    finally:
        for p, grad in zip(shared, saved_grads):
            p.grad = grad


class VoteHistogram:
    """Streaming histogram of absolute incoming (pre-rounding) votes.

    Width 0.125 evidence units, 128-unit overflow bin; percentiles report bin
    midpoints (overflow lower bound). Mean is computed from the actual votes.
    """
    width = .125
    bins = 1024

    def __init__(self):
        self.counts = torch.zeros(self.bins + 1, dtype=torch.int64)
        self.sum = 0.

    def __call__(self, vote):
        v = vote.detach().abs().flatten()
        self.sum += v.sum(dtype=torch.float64).item()
        idx = (v / self.width).clamp(0, self.bins).long()
        self.counts += torch.bincount(idx, minlength=self.bins + 1)

    def summary(self):
        n = int(self.counts.sum())
        result = {"count": n, "mean": self.sum / n if n else None,
                  "overflow": int(self.counts[-1]), "bin_width": self.width}
        cumulative = self.counts.cumsum(0)
        for p in (50, 90, 99):
            idx = int(torch.searchsorted(cumulative, math.ceil(n * p / 100))) if n else 0
            result[f"p{p}"] = min(self.bins, idx + .5) * self.width if n else None
        return result


def relative_change(current, initial):
    a, b = torch.cat([t.detach().flatten() for t in current]), torch.cat(
        [t.detach().flatten() for t in initial])
    denom = b.norm().item()
    return (a - b).norm().item() / denom if denom else None


def run_arm(config, arm, s1_path, held, out):
    cell = Cell(config)
    cell.load(s1_path)
    s1 = cell.state()
    before = s1["trainer"]["state"]
    alpha0 = [a.exp() for a in s1["trainer"]["log_a"]]
    beta0 = s1["trainer"]["beta"]
    task_a, task_b = PAIRS[config.pair]
    task = task_a if arm in ("C", "C2") else task_b
    if arm == "R":
        reset_counters(cell)
    votes = VoteHistogram()
    cell.tr.vote_observer = votes
    flips = back = skipped = 0
    records = []
    names = [name for name, m in cell.model.named_modules() if isinstance(m, lab.QLinear)]
    for step in range(1, config.phase2 + 1):
        prev = list(cell.tr.state)  # BiVote replaces rather than mutates these tensors
        skipped += cell.train(task, skip_correct=arm == "C2")
        for old, new, initial in zip(prev, cell.tr.state, before):
            changed = old != new
            flips += int(changed.sum())
            back += int((changed & (new == initial)).sum())
        if step not in snapshot_steps(config.phase2):
            continue
        record = {
            "step": step,
            "swap": swap_evaluate(cell, s1, held),
            "hamming": {name: int((v != initial).sum()) for name, v, initial
                        in zip(names, cell.tr.state, before)},
            "flips": flips, "flips_per_step": flips / step,
            "back_flip_fraction": back / flips if flips else None,
            "relative_alpha": relative_change([cell.tr._alpha(i) for i in range(len(before))], alpha0),
            "relative_beta": relative_change(cell.tr.beta, beta0),
            "vote_magnitude": votes.summary(), "skipped_examples": skipped,
            "digest": lab._state_digest(cell.state()),
        }
        records.append(record)
        cell.save(out / f"{arm}-{step}.pt")
        print(f"{arm} {step}: {json.dumps(record)}", flush=True)
    refit = Cell(config)
    refit.load(out / f"{arm}-{config.phase2}.pt")
    records[-1]["refit"] = refit_scales(refit, task_a, held)
    print(f"{arm} refit: {json.dumps(records[-1]['refit'])}", flush=True)
    return records


@torch.no_grad()
def scored_exact_match(model, held):
    """Teacher-forced exact sequence incl. EOS, equivalent to greedy EM.

    All answer tokens must agree with greedy choices on their true prefixes.
    Right-padding only; causal attention makes unscored suffixes irrelevant.
    Batch to bound memory; use only for per-step savings scans.
    """
    correct = 0
    for start in range(0, len(held), 256):
        examples = held[start:start + 256]
        seqs = [lab.enc(p + "=" + a) + [lab.NL] for p, a in examples]
        size = max(map(len, seqs)) - 1
        x = torch.zeros((len(seqs), size), dtype=torch.long)
        y = torch.full_like(x, -100)
        for i, ((p, _), seq) in enumerate(zip(examples, seqs)):
            x[i, :len(seq)-1] = torch.tensor(seq[:-1])
            y[i, len(p):len(seq)-1] = torch.tensor(seq[len(p)+1:])
        pred = model(x).argmax(-1)
        correct += int(((pred == y) | (y == -100)).all(dim=1).sum())
    return correct / len(held)


def first_crossing(cell, task, held, target, limit):
    """First observed step at/above target, including step zero; null if censored."""
    for step in range(limit + 1):
        score = scored_exact_match(cell.model, held)
        if score >= target:
            # Confirm the crossing with the canonical free-running evaluator.
            canonical = cell.score(held)
            if canonical >= target:
                return {"steps": step, "score": canonical, "limit": limit}
        if step != limit:
            cell.train(task)
    return {"steps": None, "score": cell.score(held), "limit": limit}


def run(config, output, *, jobs=1):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    task_a, _ = PAIRS[config.pair]
    held = lab.held_set(task_a, config.held_n, seed=config.held_seed)
    cell = Cell(config)
    for _ in range(config.phase1):
        cell.train(task_a)
    s1_path = output / "S1.pt"
    cell.save(s1_path)
    score = cell.score(held)
    digest = lab._state_digest(cell.state())
    cell.load(s1_path)
    if lab._state_digest(cell.state()) != digest or cell.score(held) != score:
        raise RuntimeError("S1 checkpoint round-trip failed")
    print(f"S1: EM={score} digest={digest}", flush=True)
    result = {"config": cell.spec, "s1_exact_match": score, "s1_digest": digest,
              "swap_groups": SWAP_GROUPS, "arms": {}}
    if jobs == 1:
        for arm in ARMS:
            result["arms"][arm] = run_arm(config, arm, s1_path, held, output)
    else:
        with ProcessPoolExecutor(max_workers=min(jobs, len(ARMS)),
                                 mp_context=multiprocessing.get_context("spawn"),
                                 initializer=torch.set_num_threads, initargs=(1,)) as pool:
            futures = {arm: pool.submit(run_arm, config, arm, s1_path, held, output)
                       for arm in ARMS}
            result["arms"] = {arm: f.result() for arm, f in futures.items()}
    target = .95 * score
    cell = Cell(config)
    cell.load(output / f"P-{config.phase2}.pt")
    relearn = first_crossing(cell, task_a, held, target, config.savings_max)
    fresh = first_crossing(Cell(config), task_a, held, target, config.phase1)
    result["savings"] = {"target": target, "retrain": relearn, "from_scratch": fresh}
    (output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Savings:", json.dumps(result["savings"]), flush=True)
    return result


def augment_report(output):
    """Add split swaps/refits to an older report from its saved checkpoints.

    No phase training, original swap evaluations, or savings runs are repeated.
    """
    output = Path(output)
    path = output / "report.json"
    report = json.loads(path.read_text())
    cfg = Config(**{k: report["config"][k] for k in Config.__dataclass_fields__})
    cell = Cell(cfg)
    cell.load(output / "S1.pt")
    s1 = cell.state()
    if lab._state_digest(s1) != report["s1_digest"]:
        raise ValueError("S1 digest does not match report")
    task_a, _ = PAIRS[cfg.pair]
    held = lab.held_set(task_a, cfg.held_n, seed=cfg.held_seed)
    report["swap_groups"] = SWAP_GROUPS
    for arm, records in report["arms"].items():
        for record in records:
            cell.load(output / f"{arm}-{record['step']}.pt")
            if lab._state_digest(cell.state()) != record["digest"]:
                raise ValueError("snapshot digest does not match report")
            record["swap"] = swap_evaluate(cell, s1, held, existing=record["swap"])
            print(f"{arm} {record['step']} split: {json.dumps(record['swap'])}", flush=True)
        if "refit" not in records[-1]:
            records[-1]["refit"] = refit_scales(cell, task_a, held)
            print(f"{arm} refit: {json.dumps(records[-1]['refit'])}", flush=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    return report



def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pair", choices=PAIRS, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--phase1", type=int, required=True)
    ap.add_argument("--phase2", type=int, required=True)
    ap.add_argument("--savings-max", type=int, required=True,
                    help="maximum task-A retraining steps; report null if censored")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(Config(args.pair, args.seed, args.phase1, args.phase2, args.savings_max), args.output, jobs=args.jobs)


if __name__ == "__main__":
    main()
