"""Paired micro-lab commit-gate screen. Never tune on the final held exam.

Run: python -m training.experiments.move1_consensus --scratch DIR
Completed cells are journaled separately so the full 60-cell grid can be
distributed across workers (use --task and --arm after --pilot).
"""
import argparse
import copy
import json
import math
import os
import random
import statistics
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from training.experiments import micro_lab as lab

BASE = "1cf7834734cd60b312cf216fd8cc2d02f5ba8dad"
FROZEN = "3b1df6c7f1ecba47771de0b1d8e84e6b272ccf9d"
STANDARD = dict(trainer="bin-muonbivote", steps=2000, bs=256, dim=64,
                gamma=0.98, tau=64, held_seed=777000, held_n=4096)
TASKS = ("sub", "add", "mul")
SEEDS = (101, 202, 303, 404, 505)
ARMS = {"A": (False, False), "B": (True, False),
        "C": (False, True), "D": (True, True)}
PILOT_STEPS = 200
SAMPLE_DENOMINATOR = 256
AUDIT_N = 256
REPORTS = Path(__file__).resolve().parents[1] / "reports"


def pack(examples):
    """Use the original training answer mask and batch packing."""
    stream = iter(examples)
    with patch.object(lab, "gen_example", lambda task, rng: next(stream)):
        return lab.make_batch("add", None, len(examples))


def batch_prompts(batch):
    return {bytes(row.tolist()).split(b"=", 1)[0].decode("ascii")
            for row in batch[0]}


def fresh_batches(task, rng, current, n=4):
    """Independent draws from the same generator, reject current prompts.
    Batches also exclude one another's prompts; repeats within a batch retain
    the stream's with-replacement distribution.
    """
    excluded = batch_prompts(current)
    out = []
    for _ in range(n):
        examples = []
        while len(examples) < current[0].shape[0]:
            p, a = lab.gen_example(task, rng)
            if p not in excluded:
                examples.append((p, a))
        excluded.update(p for p, _ in examples)
        out.append(pack(examples))
    return out


# Adapted from frozen_checkpoint.HeldPrefix at FROZEN: cache only untouched
# prefixes, recompute the complete affected suffix. Each loss is token-weighted
# cross entropy, FP32 logits and FP64 summation.
class HeldPrefix:
    """Cache only activations preceding a changed weight, never a changed suffix.

    Micro-lab's actual blocks are executed for the baseline; their pre-hooks
    retain the untouched inputs. Every candidate recomputes its full affected
    causal suffix and cross-entropy, with the original tensor shapes.
    """
    def __init__(self, model, batch):
        self.chunks = []
        self.count = int((batch[1] != -100).sum())
        hooks = []
        observed = {}
        def hook(key):
            def save(module, args):
                observed[key] = args[0]
            return save
        for i, block in enumerate(model.blocks):
            for name, module in [("block", block), ("proj", block.proj),
                                 ("residual", block.ln2), ("fc1", block.fc1),
                                 ("fc2", block.fc2)]:
                hooks.append(module.register_forward_pre_hook(hook((i, name))))
        total = 0.
        try:
            with torch.inference_mode():
                for x, y in zip(batch[0].split(256), batch[1].split(256)):
                    observed.clear()
                    logits = model(x)
                    total += self.loss_sum(logits, y)
                    self.chunks.append((dict(observed), y))
        finally:
            for h in hooks:
                h.remove()
        self.baseline = total / self.count

    @staticmethod
    @torch.no_grad()
    def loss_sum(logits, y):
        return float(F.cross_entropy(logits.reshape(-1, lab.VOCAB), y.reshape(-1),
                                     reduction="none").sum(dtype=torch.float64))

    @torch.inference_mode()
    def loss(self, model, layer):
        block_idx, kind = divmod(layer, 4)
        block = model.blocks[block_idx]
        total = 0.
        for inputs, y in self.chunks:
            def at(name):
                return inputs[block_idx, name]
            if kind == 0:
                x = block(at("block"))
            elif kind == 1:
                x = at("block") + block.proj(at("proj"))
                x = x + block.fc2(F.gelu(block.fc1(block.ln2(x))))
            elif kind == 2:
                x = at("residual") + block.fc2(F.gelu(block.fc1(at("fc1"))))
            else:
                x = at("residual") + block.fc2(at("fc2"))
            for subsequent in model.blocks[block_idx + 1:]:
                x = subsequent(x)
            logits = F.linear(model.lnf(x), model.tok.weight)
            total += self.loss_sum(logits, y)
        return total / self.count

    @torch.inference_mode()
    def losses(self, model, layer, weights):
        """One complete affected suffix per independent candidate weight matrix.

        vmap only batches independent forwards: no linearization, joint flip,
        or approximation. Include an unmodified matrix in the same batch.
        """
        block_idx, kind = divmod(layer, 4)
        block = model.blocks[block_idx]
        total = weights.new_zeros(weights.shape[0], dtype=torch.float64)
        for inputs, y in self.chunks:
            def at(name):
                return inputs[block_idx, name]

            def loss_for(weight):
                if kind == 0:
                    x = torch.func.functional_call(block, {"qkv.weight": weight}, (at("block"),))
                elif kind == 1:
                    x = at("block") + F.linear(at("proj"), weight)
                    x = x + block.fc2(F.gelu(block.fc1(block.ln2(x))))
                elif kind == 2:
                    x = at("residual") + block.fc2(F.gelu(F.linear(at("fc1"), weight)))
                else:
                    x = at("residual") + F.linear(at("fc2"), weight)
                for subsequent in model.blocks[block_idx + 1:]:
                    x = subsequent(x)
                logits = F.linear(model.lnf(x), model.tok.weight)
                return F.cross_entropy(logits.reshape(-1, lab.VOCAB), y.reshape(-1),
                                       reduction="none").sum(dtype=torch.float64)

            total = total + torch.vmap(loss_for)(weights)
        return total / self.count


class ExactScorer:
    """Evaluate a single installed scalar change and restore it in finally."""
    def __init__(self, trainer, batches, device="cpu"):
        self.trainer, self.device = trainer, device
        self.model = trainer.model if device == "cpu" else copy.deepcopy(trainer.model).to(device)
        self.layers = self.model.qlinears()
        self.batches = [tuple(t.to(device) for t in batch) for batch in batches]
        self.prefixes = [HeldPrefix(self.model, batch) for batch in self.batches]

    @torch.no_grad()
    def delta(self, coord):
        layer, row, col = coord
        tr = self.trainer
        weight = self.layers[layer].weight[row, col]
        old = weight.clone()
        bit = tr.state[layer][row, col]
        # Materialize with the original trainer's expression, not old +/-alpha.
        new = tr._alpha(layer)[row] * (1 - bit) + tr.beta[layer][row]
        weight.copy_(new)
        try:
            return math.fsum(p.loss(self.model, layer) - p.baseline for p in self.prefixes)
        finally:
            weight.copy_(old)

    @torch.inference_mode()
    def batched_deltas(self, coords, chunk_size=16):
        """Group by layer for CUDA throughput, keeping each flip isolated.

        Different GEMM batch shapes can round differently. Check each
        vectorized baseline against the scalar path, and use scalar exact
        forwards for near-zero sums, rather than deciding on roundoff.
        """
        result = [None] * len(coords)
        groups = {}
        for n, (layer, row, col) in enumerate(coords):
            groups.setdefault(layer, []).append((n, row, col))
        for layer, entries in groups.items():
            tr = self.trainer
            original = self.layers[layer].weight.detach()
            alpha, beta = tr._alpha(layer), tr.beta[layer]
            for start in range(0, len(entries), chunk_size):
                group = entries[start:start + chunk_size]
                rows = torch.tensor([r for _, r, _ in group])
                cols = torch.tensor([c for _, _, c in group])
                new = alpha[rows] * (1 - tr.state[layer][rows, cols]) + beta[rows]
                weights = original.unsqueeze(0).repeat(len(group) + 1, 1, 1)
                weights[torch.arange(1, len(group) + 1, device=original.device),
                        rows.to(original.device), cols.to(original.device)] = new.to(original.device)
                deltas = original.new_zeros(len(group), dtype=torch.float64)
                baseline_errors = []
                for prefix in self.prefixes:
                    losses = prefix.losses(self.model, layer, weights)
                    deltas += losses[1:] - losses[0]
                    baseline_errors.append((losses[0] - prefix.baseline).abs())
                errors = torch.stack(baseline_errors).cpu()
                # FP32 arithmetic, FP64 loss sum. Refuse a materially different
                # baseline, instead of silently measuring a different model.
                if not bool(torch.isfinite(errors).all()) or float(errors.max()) > 2e-5:
                    raise RuntimeError(f"batched/scalar baseline mismatch in layer {layer}: {errors}")
                for (index, row, col), delta in zip(group, deltas.tolist()):
                    if not math.isfinite(delta) or abs(delta) <= 2e-5:
                        delta = self.delta((layer, row, col))
                    result[index] = delta
        return result

    def deltas(self, coords):
        if self.device == "cuda":
            return self.batched_deltas(coords)
        return [self.delta(coord) for coord in coords]


class CommitPolicy:
    def __init__(self, task, seed, *, consensus=False, cap=None,
                 sample_denominator=SAMPLE_DENOMINATOR, device="cpu", progress=False):
        self.task, self.seed, self.consensus, self.cap = task, seed, consensus, cap
        self.device, self.sample_denominator = device, sample_denominator
        self.progress = progress
        self.gate_rng = random.Random(f"move1/gate/{task}/{seed}")
        self.sample_rng = random.Random(f"move1/sample/{task}/{seed}")
        self.audit_rng = random.Random(f"move1/audit/{task}/{seed}")
        self.counts = []
        self.nominated = self.gate_rejected = self.deferred = 0
        self.sample = []

    def __call__(self, tr, planned, current):
        accepted = {i: up | dn for i, (_, up, dn) in planned.items()}
        rejected = {i: torch.zeros_like(mask) for i, mask in accepted.items()}
        # Stable canonical order; ranking tie-breaks are layer, row, column.
        coords = [(i, r, c) for i, mask in accepted.items()
                  for r, c in mask.nonzero().tolist()]
        self.nominated += len(coords)
        batches = []
        if self.consensus and coords:
            batches = fresh_batches(self.task, self.gate_rng, current)
            scorer = ExactScorer(tr, batches, self.device)
            for (i, r, c), delta in zip(coords, scorer.deltas(coords)):
                if not delta < 0:
                    accepted[i][r, c] = False
                    rejected[i][r, c] = True
                    self.gate_rejected += 1
        winners = [coord for coord in coords if accepted[coord[0]][coord[1], coord[2]]]
        if self.cap is not None and len(winners) > self.cap:
            winners.sort(key=lambda coord: (-abs(int(planned[coord[0]][0][coord[1], coord[2]])), coord))
            for i, r, c in winners[self.cap:]:
                accepted[i][r, c] = False
                self.deferred += 1
            winners = winners[:self.cap]
        winners.sort()
        self.counts.append(len(winners))
        sampled = [coord for coord in winners if self.sample_denominator
                   and self.sample_rng.randrange(self.sample_denominator) == 0]
        if sampled:
            # Independently seeded audit, never used by the decision. Exclude
            # current and gate prompts. No exam data used for nominations.
            excluded = batch_prompts(current)
            for batch in batches:
                excluded.update(batch_prompts(batch))
            held, seen = [], set()
            while len(held) < AUDIT_N:
                p, a = lab.gen_example(self.task, self.audit_rng)
                if p not in excluded and p not in seen:
                    held.append((p, a))
                    seen.add(p)
            audit = ExactScorer(tr, [pack(held)], self.device)
            for coord, delta in zip(sampled, audit.deltas(sampled)):
                self.sample.append(dict(step=tr.step_n, coordinate=coord,
                                        fresh_delta=delta))
        if self.progress and (tr.step_n <= 2 or tr.step_n % 50 == 0):
            print(f"step={tr.step_n} cumulative_nominated={self.nominated} "
                  f"commits={sum(self.counts)} gate_rejected={self.gate_rejected}", flush=True)
        return {i: (accepted[i], rejected[i]) for i in accepted}

    def state_dict(self):
        return dict(config=(self.task, self.seed, self.consensus, self.cap,
                            self.sample_denominator, self.device),
                    rng=[r.getstate() for r in (self.gate_rng, self.sample_rng, self.audit_rng)],
                    counts=self.counts, nominated=self.nominated,
                    gate_rejected=self.gate_rejected, deferred=self.deferred, sample=self.sample)

    def load_state_dict(self, state):
        if state["config"] != self.state_dict()["config"]:
            raise ValueError("commit policy configuration mismatch")
        for r, saved in zip((self.gate_rng, self.sample_rng, self.audit_rng), state["rng"]):
            r.setstate(saved)
        for key in ("counts", "nominated", "gate_rejected", "deferred", "sample"):
            setattr(self, key, state[key])

    def summary(self):
        n = len(self.sample)
        harm = sum(x["fresh_delta"] > 0 for x in self.sample)
        return dict(commits_per_step=self.counts, nominated=self.nominated,
                    gate_rejected=self.gate_rejected, budget_deferred=self.deferred,
                    audit_n=n, audit_harm=harm,
                    fresh_harm_fraction=harm / n if n else None,
                    samples=self.sample)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def pilot(scratch):
    path = scratch / "pilot.json"
    if path.exists():
        return json.loads(path.read_text())
    policy = CommitPolicy("sub", SEEDS[0], sample_denominator=0)
    result = lab.run_cell("sub", seed=SEEDS[0], **STANDARD,
                          checkpoint_path=scratch / "pilot.pt", checkpoint_step=PILOT_STEPS,
                          stop_at_checkpoint=True, commit_policy=policy,
                          flip_telemetry_window=(1, PILOT_STEPS))
    counts = policy.counts
    assert sum(counts) == result["flip_telemetry"]["total_window_flips"] == result["flips"]
    value = dict(task="sub", seed=SEEDS[0], steps=PILOT_STEPS,
                 schedule_horizon=STANDARD["steps"], cap=int(statistics.median(counts)),
                 median=statistics.median(counts), commits_per_step=counts, run=result)
    atomic_json(path, value)
    print("PILOT", value["cap"], flush=True)
    return value


def run(scratch, task, seed, arm, cap, device):
    stem = f"{task}-{seed}-{arm}"
    output = scratch / f"{stem}.json"
    if output.exists():
        return json.loads(output.read_text())
    gate, budget = ARMS[arm]
    policy = CommitPolicy(task, seed, consensus=gate, cap=cap if budget else None,
                          device=device, progress=True)
    checkpoint = scratch / f"{stem}.pt"
    kwargs = dict(checkpoint_path=checkpoint, checkpoint_step=STANDARD["steps"],
                  checkpoint_interval=50)
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True)
        # An existing completed legacy cell already has a journal; this path
        # recovers a crash between saving final weights and the result JSON.
        if state["step"] == STANDARD["steps"]:
            kwargs = {}
        kwargs["resume_from"] = checkpoint
    result = lab.run_cell(task, seed=seed, **STANDARD, commit_policy=policy,
                          flip_telemetry_window=(1, STANDARD["steps"]),
                          state_digest=True, **kwargs)
    assert sum(policy.counts) == result["flip_telemetry"]["total_window_flips"] == result["flips"]
    assert policy.nominated == sum(policy.counts) + policy.gate_rejected + policy.deferred
    result.update(arm=arm, seed=seed, cap=cap if budget else None, scorer_device=device,
                  **policy.summary())
    atomic_json(output, result)
    print(f"DONE {stem} em={result['exact_match']} flips={result['flips']} wall={result['wall_s']}", flush=True)
    return result


def summarize(cells):
    by = {(c["task"], c["seed"], c["arm"]): c for c in cells}
    output = {}
    for arm in ARMS:
        row = {}
        for task in TASKS:
            pairs = [(by.get((task, seed, "A")), by.get((task, seed, arm))) for seed in SEEDS]
            selected = [c for c in cells if c["task"] == task and c["arm"] == arm]
            def em(c):
                return round(c["exact_match"] * STANDARD["held_n"]) / STANDARD["held_n"]
            deltas = [100 * (em(c) - em(a))
                      for a, c in pairs if a is not None and c is not None]
            n = sum(c["audit_n"] for c in selected)
            harm = sum(c["audit_harm"] for c in selected)
            row[task] = dict(completed=len(selected), paired=len(deltas),
                             exact_match_mean=statistics.fmean(em(c) for c in selected) if selected else None,
                             delta_points=statistics.fmean(deltas) if deltas else None,
                             seed_wins=sum(d > 0 for d in deltas),
                             paired_deltas=deltas, total_flips=sum(c["flips"] for c in selected) if selected else None,
                             audit_n=n, audit_harm=harm, fresh_harm_fraction=harm/n if n else None)
        sub, add = row["sub"], row["add"]
        complete = sub["paired"] == add["paired"] == len(SEEDS)
        row["passes"] = (sub["delta_points"] >= 3 and sub["seed_wins"] >= 4
                         and add["delta_points"] >= -1) if complete else None
        row["total_flips"] = sum(row[t]["total_flips"] or 0 for t in TASKS) if any(
            row[t]["completed"] for t in TASKS) else None
        row["audit_n"] = sum(row[t]["audit_n"] for t in TASKS)
        row["audit_harm"] = sum(row[t]["audit_harm"] for t in TASKS)
        row["fresh_harm_fraction"] = row["audit_harm"]/row["audit_n"] if row["audit_n"] else None
        output[arm] = row
    return output


def publish(scratch, pilot_result, report_path):
    report_path.parent.mkdir(parents=True, exist_ok=True)
    cells = [json.loads(p.read_text()) for task in TASKS for seed in SEEDS for arm in ARMS
             if (p := scratch / f"{task}-{seed}-{arm}.json").exists()]
    arms = summarize(cells)
    complete = len(cells) == 60
    result = dict(base=BASE, frozen_reference=FROZEN, standard=STANDARD, seeds=SEEDS,
                  arms=arms, pilot=pilot_result, completed_cells=len(cells), expected_cells=60,
                  audit_batch_n=AUDIT_N, audit_sample_probability=1/SAMPLE_DENOMINATOR,
                  torch_version=torch.__version__, gate_batches=4,
                  status="complete" if complete else "incomplete", cells=cells)
    evaluated = [a for a in ARMS if arms[a]["passes"] is not None]
    if evaluated:
        passing = [a for a in evaluated if arms[a]["passes"]]
        eligible = passing or [a for a in evaluated if arms[a]["add"]["delta_points"] >= -1]
        result["passing_arms"] = passing
        result["best_selection"] = "highest subtraction mean among passing arms" if passing else (
            "highest subtraction mean among addition-safe arms; none passed")
        best = max(eligible, key=lambda a: arms[a]["sub"]["exact_match_mean"])
        label = "best" if complete else "best-completed"
        result["best_arm" if complete else "provisional_best_arm"] = best
        key = "best_checkpoint" if complete else "provisional_checkpoint"
        result[key] = f"move1-consensus-{label}-{best}-sub-{SEEDS[0]}.pt"
        # First paired seed, never select a lucky individual seed.
        target = report_path.parent / result[key]
        saved = torch.load(scratch / f"sub-{SEEDS[0]}-{best}.pt", weights_only=True)
        torch.save(dict(model=saved["model"], config=saved["config"],
                        task="sub", arm=best, seed=SEEDS[0], cap=pilot_result["cap"]), target)
    atomic_json(report_path, result)
    report_path.with_suffix(".md").write_text(markdown(result))
    return result



def markdown(result):
    def fmt(x, digits=2):
        return "—" if x is None else f"{x:.{digits}f}"

    lines = [
        "# Move 1 — consensus at commit", "",
        f"**{result['status'].upper()}: {result['completed_cells']}/60 cells.**",
        "", "Base: `" + BASE + "`. Frozen scorer reference: `" + FROZEN + "`.",
        "", "Standard: bin-muonbivote, dim 64, steps 2,000, batch 256, gamma 0.98, "
        "tau 64, held seed 777000, 4,096 examples. Paired seeds 101, 202, 303, 404, 505 "
        "(fallback: no five-seed micro-lab set was defined).",
        "", f"Pilot: subtraction seed 101, first {PILOT_STEPS} steps of the **2,000-step** "
        f"schedule; median {result['pilot']['median']}, frozen integer cap **{result['pilot']['cap']}** "
        "(floor; no retuning). A is control, B gate, C cap, D gate then cap.",
        "", "| Arm | Task | Cells / 5 | EM (%) | Paired delta (points) | Wins | Committed flips | Fresh harms / sampled | Harm (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, row in result["arms"].items():
        for task in TASKS:
            t = row[task]
            lines.append(f"| {arm} | {task} | {t['completed']} | "
                         f"{fmt(None if t['exact_match_mean'] is None else 100*t['exact_match_mean'])} | "
                         f"{fmt(t['delta_points'])} | {t['seed_wins']}/{t['paired']} | "
                         f"{t['total_flips'] if t['total_flips'] is not None else '—'} | "
                         f"{t['audit_harm']}/{t['audit_n']} | "
                         f"{fmt(None if t['fresh_harm_fraction'] is None else 100*t['fresh_harm_fraction'])} |")
    lines += ["", "## Predeclared bars", "",
              "| Arm | Sub +3 points | Sub wins ≥4/5 | Add ≥−1 point | Verdict | Total flips | Harm / sampled |",
              "|---|---|---|---|---|---:|---:|"]
    for arm, row in result["arms"].items():
        sub, add = row["sub"], row["add"]
        bar1 = "—" if sub["paired"] < 5 else ("yes" if sub["delta_points"] >= 3 else "no")
        bar2 = "—" if sub["paired"] < 5 else ("yes" if sub["seed_wins"] >= 4 else "no")
        bar3 = "—" if add["paired"] < 5 else ("yes" if add["delta_points"] >= -1 else "no")
        verdict = "not evaluated" if row["passes"] is None else ("PASS" if row["passes"] else "FAIL")
        if arm == "A": verdict += " (reference)"
        lines.append(f"| {arm} | {bar1} | {bar2} | {bar3} | {verdict} | "
                     f"{row['total_flips'] if row['total_flips'] is not None else '—'} | "
                     f"{row['audit_harm']}/{row['audit_n']} |")
    if result["status"] == "complete":
        lines += ["", f"Best arm: {result['best_arm']}; final weights checkpoint: "
                  f"`{result['best_checkpoint']}` (subtraction, seed {SEEDS[0]}). "
                  f"Selection: {result['best_selection']}."]
    elif "provisional_checkpoint" in result:
        lines += ["", f"Provisional best among evaluated arms only: {result['provisional_best_arm']}; "
                  f"`{result['provisional_checkpoint']}`. No overall winner is established."]
    lines += ["", "## Instrument and reproduction", "",
              "- All crossing deltas use the same pre-commit model and four independently drawn "
              "training-generator batches of 256, disjoint from the current prompt set and each other. "
              "A strict negative sum of mean answer-token CE deltas passes; zero fails and resets evidence.",
              "- Cap ranks accepted nominations globally by absolute evidence, then layer/row/column. "
              "Budget deferrals retain counter evidence; committed flips use the original signed reset and governor.",
              "- A separate diagnostic RNG includes each committed event with probability 1/256. "
              "An independent 256-example fresh audit batch excludes nomination/gate prompts. "
              "Actual single-bit installed-scalar CE changes are evaluated before commit; positive is harm. "
              "Totals are checked against the original cumulative flip-window telemetry.",
              "- `python -m training.experiments.move1_consensus --scratch /path/to/scratch --device cuda` "
              "runs all 60 cells on a GPU-equipped host (training stays CPU; only the exact scorer uses CUDA). "
              "Use `--pilot` once, then `--task`, `--seed`, and/or `--arm` for separate workers sharing the frozen pilot; "
              "`--report-only` consolidates. Checkpoints are atomic every 50 steps and carry policy RNGs and observations. "
              "Resume a cell on the same scorer backend. CUDA evaluates independent candidate matrices in "
              "batched full suffix forwards; each group includes its scalar-baseline check, with scalar fallback "
              "for near-zero sums.",
              "", "## Disclaimer", "",
              "The gate scores isolated flips at the live pre-update model, not their interactions or later drift. "
              "Fresh samples share the finite arithmetic distribution; independently seeded does not guarantee "
              "disjointness from all past/future training examples. The diagnostic is sampled, not a census. "
              "The extra exclusion changes the small-number frequency distribution, and fixed seeds are only a screen. "
              "FP32 score comparisons may differ near zero across CPU/CUDA kernels. "
              "Distrust the build if gate-off state digests differ, cached and full-forward CE disagree, audited flip totals "
              "differ from the existing telemetry, or resumed runs diverge. Distrust the result if incomplete, "
              "sensitive to seed/pilot choice, or accompanied by addition regressions. "
              "No claim of a passing consensus arm is justified without all paired cells.", ""]
    return "\n".join(lines)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--task", choices=TASKS)
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--no-publish", action="store_true",
                    help="journal cells only; an external orchestrator publishes reports")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--output", type=Path, default=REPORTS / "move1-consensus.json")
    args = ap.parse_args()
    torch.set_num_threads(1)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    p = pilot(args.scratch)
    if not args.pilot and not args.report_only:
        for task in TASKS:
            if args.task and task != args.task: continue
            for seed in SEEDS:
                if args.seed and seed != args.seed: continue
                for arm in ARMS:
                    if args.arm and arm != args.arm: continue
                    run(args.scratch, task, seed, arm, p["cap"], args.device)
    if not args.no_publish and (not (args.task or args.seed or args.arm) or args.report_only):
        publish(args.scratch, p, args.output)


if __name__ == "__main__":
    main()
