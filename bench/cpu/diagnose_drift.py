"""Replay S-W8 and isolate the effects of parameter groups on its worst drift."""
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

import bench_device as bench
from bench_device import device


def snapshot(update):
    return {k: v.detach().clone() for k, v in device.overlay(update).items()}


@torch.no_grad()
def ablate(model, update, tokens, base, state, curve, step):
    """Score interventions on the same fitted state, without retraining."""
    rope = device.train.rotary_tables(512, model.d // model.heads, "cpu")
    rows = []
    for x in tokens.split(1):
        h = model.tok(x)
        for block in model.blocks[:-1]:
            h = block(h, rope)
        rows.append((h, x))

    def bpb(candidate):
        bench.restore(update, candidate)
        nats = sum(bench.score(F.linear(model.lnf(update.model(h, rope)), model.tok.weight), x)
                   for h, x in rows)
        return nats / (4088 * math.log(2))

    before = bpb(base)

    def drift(candidate):
        return bpb(candidate) - before

    result = {"full": drift(state)}
    if not (abs(before - curve[0]) < 1e-12 and abs(result["full"] + before - curve[step]) < 1e-12):
        raise ValueError("S-W8 domain scores do not match the original measurements")
    groups = {str(i): [f"alpha_{i}", f"beta_{i}"] for i in range(44, 48)}
    groups["norms"] = [k for k in base if "ln" in k]
    for label, keys in groups.items():
        result[label + "_only"] = drift({**base, **{k: state[k] for k in keys}})
        result["without_" + label] = drift({**state, **{k: base[k] for k in keys}})

    # W = alpha * B + beta. Changing beta alone can reproduce (or remove)
    # the change in row mean while leaving the centered component untouched.
    means = {}
    for i, bits in enumerate(update.bits, 44):
        alpha, beta = f"alpha_{i}", f"beta_{i}"
        delta = bits.float().mean(dim=1) * (state[alpha] - base[alpha]) + state[beta] - base[beta]
        means[beta] = base[beta] + delta
        result[f"mean_{i}_only"] = drift({**base, beta: means[beta]})
        result[f"without_mean_{i}"] = drift({**state, beta: state[beta] - delta})
    result["means_only"] = drift({**base, **means})
    centered = {k: state[k] - (v - base[k]) for k, v in means.items()}
    result["without_means"] = drift({**state, **centered})
    return result


def diagnose(directory, baseline, readme, domains, seed, offset):
    if (baseline["seed"], baseline["offset"], baseline["readme_sha256"]) != (
            seed, offset, bench.README_SHA):
        raise ValueError(f"wrong original window for seed {seed}")
    model, update, _ = device.load(directory, seed)
    base = snapshot(update)
    states = []

    def observe(model, update):
        state = snapshot(update)
        digest = bench.digest([*state.values(), *(q.weight for q in update.layers)])
        expected = baseline["step_equivalence"]["steps"][update.step_n - 1]
        if digest != expected["parameters_sha256"]:
            raise ValueError(f"S-W8 replay mismatch at seed {seed}, step {update.step_n}")
        states.append(state)

    device.adapt(model, update, readme[offset:offset+1025], observe=observe)
    # Include the original cold-share failure and the first step of the worst case.
    cases = [(baseline["worst_domain"], 8)]
    if seed == 8:
        cases.extend(("psychiatry_bibliography", step) for step in (2, 8))
    if seed == 9:
        cases.append(("csv", 1))
    return {f"{seed}_{name}_step_{step}": ablate(
        model, update, domains[name], base, states[step-1], baseline["domain_bpb"][name], step)
        for name, step in cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("baseline", type=Path, help="original S-W8 results directory")
    parser.add_argument("output", type=Path, help="ablation JSON file")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    verification = json.loads((args.baseline / "verification.json").read_text())
    data, sources = bench.domains(args.export / "p3b_eval_slice.bin")
    path = bench.ROOT / "README.md"
    if sources != verification["domains"] or bench.sha256_file(path) != bench.README_SHA:
        raise ValueError("S-W8 domain or README hashes changed")
    domains = dict(zip(sources, data.split(8), strict=True))
    report = {}
    for seed, offset in bench.WINDOWS:
        baseline = json.loads((args.baseline / f"seed-{seed}.json").read_text())
        report.update(diagnose(args.export, baseline, path.read_bytes(), domains, seed, offset))
    bench.write_json(args.output, report)


if __name__ == "__main__":
    main()
