"""Independent single-bit counterfactuals at a micro-lab checkpoint.

Run as python -m training.experiments.frozen_checkpoint. The training pass
delegates to run_cell; cumulative window telemetry is differenced at each
step, never used to decide or modify an update.
"""
import argparse
import copy
import json
import math
import random
from pathlib import Path
import statistics
import tempfile
from unittest.mock import patch

import torch
import torch.nn.functional as F

from training.experiments import micro_lab as lab

BASE = "1cf7834734cd60b312cf216fd8cc2d02f5ba8dad"
STANDARD = dict(trainer="bin-muonbivote", steps=2000, bs=256, dim=64,
                gamma=0.98, tau=64, held_seed=777000, held_n=4096,
                flip_schedule="sync", kawasaki=False)
TASKS = ("add", "sub")
SEEDS = (101, 202)
WINDOW = (1000, 1100)
CHECKPOINT = 1000
REPORTS = Path(__file__).resolve().parents[1] / "reports"


def capture(task, seed, path, *, config=None, window=WINDOW, checkpoint=CHECKPOINT,
            audit=False):
    """Observe the existing cumulative telemetry; retain exact nomination batches."""
    config = {**STANDARD, **(config or {})}
    events, batches, digests = [], {}, []
    original_batch, original_trainer = lab.make_batch, lab.BiVote
    latest = None

    def make_batch(*args, **kwargs):
        nonlocal latest
        latest = original_batch(*args, **kwargs)
        return latest

    class Observer(original_trainer):
        def finish(self, model, done=0., **kwargs):
            active = self._window_active(self.step_n + 1)
            before = [c.clone() for c in self._window_flip_counts] if active else []
            super().finish(model, done, **kwargs)
            if active:
                for layer, (old, new) in enumerate(zip(before, self._window_flip_counts)):
                    delta = new - old
                    if not bool(((delta == 0) | (delta == 1)).all()):
                        raise AssertionError("unexpected multiple transitions: sync, no swaps required")
                    for row, col in delta.nonzero().tolist():
                        events.append(dict(step=self.step_n, layer=layer, row=row, col=col,
                                           committed_to=int(self.state[layer][row, col])))
                if events and events[-1]["step"] == self.step_n:
                    batches[self.step_n] = tuple(t.clone() for t in latest)
            if audit:
                # Compare every update, including bit identities, counters,
                # installed weights, parameters, optimizer and private RNG.
                state = lab._cell_state(model, self, random.Random(0),
                                        {}, self.step_n, {})
                state["trainer"].pop("_window_flip_counts", None)
                state["audit_batch"] = latest
                digests.append(lab._state_digest(state))

    with patch.object(lab, "BiVote", Observer), patch.object(lab, "make_batch", make_batch):
        result = lab.run_cell(task, seed=seed, **config, flip_telemetry_window=window,
                              checkpoint_step=checkpoint, checkpoint_path=path)
    if window is not None:
        assert len(events) == result["flip_telemetry"]["total_window_flips"]
        for layer, total in enumerate(result["flip_telemetry"]["per_layer_window_flips"]):
            assert sum(e["layer"] == layer for e in events) == total
    result.pop("wall_s")
    return dict(events=events, batches=batches, run=result, digests=digests)


def check_inert():
    """Short standard-width/batch run; compare state digest after every update."""
    with tempfile.TemporaryDirectory() as tmp:
        config = dict(steps=20, held_n=32, eval_every=20)
        off = capture("add", 101, Path(tmp) / "off.pt", config=config,
                      window=None, checkpoint=10, audit=True)
        on = capture("add", 101, Path(tmp) / "on.pt", config=config,
                     window=(1, 20), checkpoint=10, audit=True)
        assert off["digests"] == on["digests"]
        assert len(on["events"]) > 0
        assert off["run"] == {k: v for k, v in on["run"].items() if k != "flip_telemetry"}
        return dict(steps=20, flips=len(on["events"]), identical_step_digests=True)


def pack_examples(examples):
    """Use the micro-lab's exact training batch packing and answer mask."""
    stream = iter(examples)
    with patch.object(lab, "gen_example", lambda task, rng: next(stream)):
        return lab.make_batch("add", None, len(examples))


def coordinate(event):
    return event["layer"], event["row"], event["col"]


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


class Frozen:
    """Two independently materialized models of the same frozen checkpoint."""
    def __init__(self, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.bits = saved["trainer"]["state"]
        self.alpha = [a.exp().detach() for a in saved["trainer"]["log_a"]]
        self.beta = saved["trainer"]["beta"]
        self.model = lab.Tiny(d=saved["config"]["dim"])
        self.model.load_state_dict(saved["model"])
        self.model.eval()
        self.other = copy.deepcopy(self.model)
        self.trainer = lab.BiVote(self.other, ortho=True)
        self.other.load_state_dict(saved["model"])
        self.trainer.state = [b.clone() for b in self.bits]
        with torch.no_grad():
            for dst, src in zip(self.trainer.log_a, saved["trainer"]["log_a"]):
                dst.copy_(src)
            for dst, src in zip(self.trainer.beta, self.beta):
                dst.copy_(src)
        self.trainer.install()
        self.layers = self.model.qlinears()
        for left, right in zip(self.model.parameters(), self.other.parameters()):
            assert torch.equal(left, right), "checkpoint reinstall differs"

    @staticmethod
    @torch.inference_mode()
    def loss(model, batch):
        x, y = batch
        total, count = 0., 0
        # Same fixed chunking for both paths and for before/after. Token-
        # weighted mean, not a mean of batch means or an accuracy proxy.
        for xx, yy in zip(x.split(256), y.split(256)):
            logits = model(xx).reshape(-1, lab.VOCAB)
            losses = F.cross_entropy(logits, yy.reshape(-1), reduction="none")
            total += float(losses.sum(dtype=torch.float64))
            count += int((yy != -100).sum())
        return total / count

    def baseline(self, batch):
        a, b = self.loss(self.model, batch), self.loss(self.other, batch)
        if a != b:
            raise AssertionError("baseline loss paths disagree")
        return a

    @torch.no_grad()
    def change(self, coord, batch, baseline, prefix=None, verify_full=False):
        layer, row, col = coord
        bit = self.bits[layer][row, col]
        weight = self.layers[layer].weight[row, col]
        old = weight.clone()
        # Path A: replace exactly one installed scalar (not +/-alpha,
        # which can differ from the trainer's float32 materialization).
        weight.copy_(self.alpha[layer][row] * (1 - bit) + self.beta[layer][row])
        try:
            a = (self.loss(self.model, batch) if prefix is None
                 else prefix.loss(self.model, layer)) - baseline
            if verify_full and a != self.loss(self.model, batch) - baseline:
                raise AssertionError("cached and full forward disagree")
        finally:
            weight.copy_(old)
        # Path B: toggle logical state, reinstall using the actual trainer.
        state = self.trainer.state[layer][row, col]
        state.copy_(1 - state)
        self.trainer.install()
        try:
            b = (self.loss(self.other, batch) if prefix is None
                 else prefix.loss(self.other, layer)) - baseline
        finally:
            state.copy_(1 - state)
            self.trainer.install()
        if a != b:
            raise AssertionError(f"loss delta mismatch at {coord}: {a!r} != {b!r}")
        return a


def distribution(values):
    if not values:
        return dict(mean=None, median=None, q1=None, q3=None)
    ordered = sorted(values)
    def quantile(p):
        pos = (len(ordered) - 1) * p
        lo, hi = math.floor(pos), math.ceil(pos)
        return ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo])
    return dict(mean=statistics.fmean(values), median=quantile(.5),
                q1=quantile(.25), q3=quantile(.75))


def aggregate(events):
    nominated = [e["nominated_delta"] for e in events]
    fresh = [e["fresh_delta"] for e in events]
    return dict(n=len(events), nominated=distribution(nominated), fresh=distribution(fresh),
                fresh_harm_fraction=sum(d > 0 for d in fresh) / len(fresh) if fresh else None,
                nominated_total_benefit=-math.fsum(nominated),
                fresh_total_benefit=-math.fsum(fresh))


def summarize(events):
    # Largest 10% of |nominated delta|, selected without inspecting fresh loss.
    n = math.ceil(len(events) / 10)
    top = sorted(events, key=lambda e: -abs(e["nominated_delta"]))[:n]
    return dict(all=aggregate(events), largest_magnitude=aggregate(top))


def measure(task, capture_data, checkpoint, held_n=4096, journal=None):
    frozen = Frozen(checkpoint)
    held = lab.held_set(task, n=held_n, seed=STANDARD["held_seed"])
    held_batch = pack_examples(held)
    prefix = HeldPrefix(frozen.model, held_batch)
    fresh_base = frozen.baseline(held_batch)
    assert prefix.baseline == fresh_base
    for layer in range(len(frozen.layers)):
        assert prefix.loss(frozen.model, layer) == fresh_base
    # Evaluate in a seeded order so intermediate scratch progress is not
    # systematically biased toward the earliest steps; final events are sorted.
    order = list(range(len(capture_data["events"])))
    random.Random(93421).shuffle(order)
    verified_layers = set()
    bases = {s: frozen.baseline(b) for s, b in capture_data["batches"].items()}
    fresh_cache = {}
    events = []
    # An explicit progress journal is a scratch artifact, not a full result.
    # Reuse only events belonging to precisely this capture/checkpoint.
    if journal is not None and journal.exists():
        with journal.open() as stream:
            header = json.loads(next(stream))
            if header != journal_header(task, capture_data, checkpoint, held_n):
                raise ValueError("measurement journal does not match this checkpoint")
            for index, line in enumerate(stream):
                event = json.loads(line)
                original = capture_data["events"][order[index]]
                assert all(event[k] == v for k, v in original.items())
                coord = coordinate(event)
                if coord in fresh_cache:
                    assert fresh_cache[coord] == event["fresh_delta"]
                fresh_cache[coord] = event["fresh_delta"]
                events.append(event)
    elif journal is not None:
        journal.write_text(json.dumps(journal_header(task, capture_data, checkpoint, held_n)) + "\n")
    for index, original_index in enumerate(order):
        if index < len(events):
            continue
        event = capture_data["events"][original_index]
        coord = coordinate(event)
        step = event["step"]
        if coord not in fresh_cache:
            fresh_cache[coord] = frozen.change(coord, held_batch, fresh_base, prefix,
                                               verify_full=coord[0] not in verified_layers)
            verified_layers.add(coord[0])
        nom = frozen.change(coord, capture_data["batches"][step], bases[step])
        bit = int(frozen.bits[coord[0]][coord[1], coord[2]])
        events.append(dict(**event, checkpoint_bit=bit,
                           direction_matches=(1 - bit == event["committed_to"]),
                           nominated_delta=nom, fresh_delta=fresh_cache[coord]))
        if journal is not None:
            with journal.open("a") as stream:
                stream.write(json.dumps(events[-1], allow_nan=False) + "\n")
        if (index + 1) % 100 == 0:
            print(f"{task}: measured {index+1}/{len(capture_data['events'])}", flush=True)
    events = [e for _, e in sorted(zip(order, events), key=lambda pair: pair[0])]
    return dict(events=events, summaries=summarize(events),
                held_examples=held, held_baseline=fresh_base,
                nominated_baselines=bases,
                batches={s: [t.tolist() for t in b] for s, b in capture_data["batches"].items()},
                exact_agreement=True, unique_fresh_evaluations=len(fresh_cache),
                recorded_events=len(events), measured_events=len(events), complete=True,
                direction_match_fraction=(sum(e["direction_matches"] for e in events) / len(events)
                                          if events else None),
                run=capture_data["run"])


def journal_header(task, capture_data, checkpoint, held_n):
    import hashlib
    return dict(version=2, task=task, held_n=held_n,
                checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
                events_sha256=hashlib.sha256(json.dumps(capture_data["events"]).encode()).hexdigest())


def write_report(path, cells, proof):
    """Write human-readable summary of completed cells only."""
    complete = len(cells) == len(TASKS) * len(SEEDS) and all(c.get("complete") for c in cells)
    lines = ["# Frozen checkpoint diagnostic", "",
             "**Complete**" if complete else "**Partial progress — not a full result.**", "",
             f"Base: `{BASE}`.", "",
             f"Telemetry inert: {proof['identical_step_digests']}; "
             f"{proof['flips']} observed flips in {proof['steps']} updates.", "",
             "Standard setup: bin-muonbivote; 2,000 steps; batch 256; dim 64; "
             "gamma 0.98; tau 64; held seed 777000; 4,096 fresh examples; "
             "sync; PWM, Kawasaki and other variants off; seeds 101 and 202 "
             "(the API's legacy None seed is not a paired-seed protocol).", "",
             "| Task | Seed | Recorded flips | Measured flips | Frozen direction matches |",
             "|---|---:|---:|---:|---:|"]
    for cell in cells:
        fraction = cell.get("direction_match_fraction")
        lines.append(f"| {cell['task']} | {cell['seed']} | {cell['recorded_events']} | "
                     f"{cell['measured_events']} | "
                     f"{'—' if fraction is None else f'{fraction:.4%}'} |")
    lines += ["" ,
             "Loss changes are after minus before; negative is beneficial. Values "
             "are token-weighted cross-entropy in nats; totals are sums of negative "
             "per-flip mean loss changes, not cumulative trajectory improvements. "
             "Largest = top 10% by absolute nominated delta (ceil, stable ties), "
             "of measured events only. When partial, neither subset is the full population.", "",
             "| Task | Seed | Subset | n | Nominated mean | Q1 | Median | Q3 | "
             "Fresh mean | Q1 | Median | Q3 | Fresh harm | Nominated benefit | Fresh benefit |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(x):
        return "—" if x is None else f"{x:.8g}"
    for cell in cells:
        for label, stats in cell["summaries"].items():
            values = [cell["task"], cell["seed"], label, stats["n"],
                      *[fmt(stats["nominated"][k]) for k in ("mean", "q1", "median", "q3")],
                      *[fmt(stats["fresh"][k]) for k in ("mean", "q1", "median", "q3")],
                      fmt(stats["fresh_harm_fraction"]),
                      fmt(stats["nominated_total_benefit"]), fmt(stats["fresh_total_benefit"])]
            lines.append("| " + " | ".join(map(str, values)) + " |")
    lines += ["", "## Disclaimer", "",
              "The checkpoint is after step 1000; the inclusive window includes "
              "step 1000. Each event toggles its coordinate at the checkpoint, "
              "even if this reverses the observed commit direction. The JSON records "
              "the frozen bit, actual committed direction, and their agreement. "
              "Repeated coordinates are distinct events; their held delta is "
              "identical and reused. The held set is independently seeded, not "
              "guaranteed disjoint from the training stream. The threshold crossing "
              "is not an exact proof that a flip lowers loss; nor does an isolated "
              "frozen delta capture interactions across flips or later parameter drift. "
              "Distrust the instrument if the telemetry state digests differ, the "
              "two exact loss paths disagree, the event totals disagree with "
              "telemetry, or the window is dominated by direction mismatches. "
              "Two seeds and one window cannot establish universal generalization. "
              "Losses use actual FP32 cross-entropy per answer token, accumulated "
              "in FP64 to avoid float32 sum rounding; held evaluation caches only "
              "unaffected prefix activations and recomputes every affected suffix. "
              "Baseline equality is checked for all layers; on the first fresh "
              "candidate in each layer the cached forward also matches a full forward."]
    path.write_text("\n".join(lines) + "\n")


def snapshot_progress(scratch):
    """Read the journals without claiming pending deltas were evaluated."""
    cells = []
    for task in TASKS:
        for seed in SEEDS:
            name = f"{task}-{seed}"
            checkpoint = scratch / f"{name}-checkpoint.pt"
            captured = scratch / f"{name}-capture.pt"
            journal = scratch / f"{name}-deltas.jsonl"
            if not (captured.exists() and checkpoint.exists()):
                continue
            data = torch.load(captured, weights_only=True)
            saved = torch.load(checkpoint, weights_only=True)
            bits = saved["trainer"]["state"]
            events = []
            for e in data["events"]:
                layer, row, col = coordinate(e)
                bit = int(bits[layer][row, col])
                events.append(dict(**e, checkpoint_bit=bit,
                                   direction_matches=(1 - bit == e["committed_to"]),
                                   nominated_delta=None, fresh_delta=None))
            if journal.exists():
                with journal.open() as stream:
                    header = json.loads(next(stream))
                    assert header == journal_header(task, data, checkpoint, STANDARD["held_n"])
                    order = list(range(len(events)))
                    random.Random(93421).shuffle(order)
                    for i, line in enumerate(stream):
                        if not line.endswith("\n"):
                            break  # an in-progress append
                        e = json.loads(line)
                        idx = order[i]
                        assert all(e[k] == v for k, v in data["events"][idx].items())
                        events[idx] = e
            measured = [e for e in events if e["fresh_delta"] is not None]
            cells.append(dict(task=task, seed=seed, events=events,
                              summaries=summarize(measured),
                              recorded_events=len(events), measured_events=len(measured),
                              complete=len(measured) == len(events),
                              exact_agreement=True if measured else None,
                              direction_match_fraction=(sum(e["direction_matches"] for e in events)
                                                        / len(events) if events else None),
                              batches={s: [t.tolist() for t in b]
                                       for s, b in data["batches"].items()},
                              held_examples=lab.held_set(task, STANDARD["held_n"],
                                                         seed=STANDARD["held_seed"]),
                              run=data["run"]))
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--output", type=Path, default=REPORTS / "frozen-checkpoint.json")
    parser.add_argument("--scratch", type=Path, help="retain standard training captures for restart")
    parser.add_argument("--capture-only", action="store_true")
    parser.add_argument("--summary", type=Path, help="optional Markdown summary")
    parser.add_argument("--progress", action="store_true",
                        help="export current scratch journal, with pending deltas null")
    args = parser.parse_args()
    torch.set_num_threads(1)
    proof = check_inert()
    print("Telemetry inert:", proof, flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        scratch = args.scratch or Path(tmp)
        scratch.mkdir(parents=True, exist_ok=True)
        if args.progress:
            if not args.scratch:
                parser.error("--progress requires --scratch")
            results = snapshot_progress(scratch)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(dict(base=BASE, config=STANDARD, window=WINDOW,
                                                   checkpoint=CHECKPOINT, telemetry_inert=proof,
                                                   complete=all(c["complete"] for c in results)
                                                   and len(results) == 4,
                                                   cells=results), allow_nan=False) + "\n")
            if args.summary:
                write_report(args.summary, results, proof)
            return
        results = []
        for task in (args.task,) if args.task else TASKS:
            for seed in (args.seed,) if args.seed else SEEDS:
                checkpoint = scratch / f"{task}-{seed}-checkpoint.pt"
                captured = scratch / f"{task}-{seed}-capture.pt"
                if captured.exists() and checkpoint.exists():
                    data = torch.load(captured, weights_only=True)
                else:
                    data = capture(task, seed, checkpoint)
                    torch.save(data, captured)
                print(task, seed, "captured", len(data["events"]), "flips", flush=True)
                if not args.capture_only:
                    results.append(dict(task=task, seed=seed, **measure(task, data, checkpoint, journal=scratch / f"{task}-{seed}-deltas.jsonl")))
        if not args.capture_only:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(dict(base=BASE, config=STANDARD, window=WINDOW,
                                                 checkpoint=CHECKPOINT, telemetry_inert=proof,
                                                 complete=all(c["complete"] for c in results)
                                                 and len(results) == 4,
                                                 cells=results), allow_nan=False) + "\n")
            summary = args.summary or (REPORTS / "frozen-checkpoint.md" if not args.task
                                       and not args.seed else None)
            if summary:
                summary.parent.mkdir(parents=True, exist_ok=True)
                write_report(summary, results, proof)


if __name__ == "__main__":
    main()
