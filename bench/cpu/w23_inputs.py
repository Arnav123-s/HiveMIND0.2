"""Check pre-scale dots again using the actual FP32 inputs of the training projections."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from w23_parity import BASE, HERE
from w23_worker import training


def capture(tree, export, mode, threads, dest):
    sys.path[0] = str(tree / "bench/cpu")
    from standalone import Standalone
    import torch

    with tempfile.TemporaryDirectory() as folder, Standalone(
            export, folder, threads=threads, deep_adapt=mode == "deep") as machine:
        forward, digest, kernels = training(machine, tree, mode)
        model = machine.store.update.model if mode == "deep" else machine.store.model
        layers = model.qlinears()
        if len(layers) != 48:
            raise RuntimeError("expected 48 training projections")
        panels = {layer: [] for layer in layers}
        direct = {layer: [] for layer in layers}

        # Packed projections bypass nn.Module.forward. Keep their inputs
        # separate from the dense BLAS probes that check the reduction order.
        def record(layer, args):
            direct[layer].append(args[0].detach())

        project = kernels.project

        def trace(layer, x):
            panels[layer].append(x.detach())
            return project(layer, x)

        for layer in layers:
            layer.register_forward_pre_hook(record)
        kernels.project = trace
        forward()
        batch = 8 if mode == "default-session" else 1
        values = [torch.cat(panels[layer] or direct[layer]) for layer in layers]
        if any(x.shape != (batch, 128, layer.weight.shape[1]) for x, layer in zip(values, layers)):
            raise RuntimeError("incomplete projection capture")
        hashes = []
        with dest.open("wb") as stream:
            for i in range(batch):
                sha = hashlib.sha256()
                for x in values:
                    data = x[i].contiguous().numpy()
                    sha.update(data)
                    stream.write(data)
                hashes.append(sha.hexdigest())
        print(json.dumps(dict(inputs=hashes, logits_loss=digest())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--capture", choices=("default", "deep", "default-session"))
    args = parser.parse_args()
    if args.capture:
        return capture(args.base.resolve(), args.export, args.capture, args.threads, args.output)
    from p3b_gate import prepare
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.base, text=True).strip() != BASE:
        parser.error("wrong base")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "activations.bin"
        shared = Path(tmp) / "shared.bin"
        prepare(args.export, shared)
        results = {}
        for mode in ("default", "deep", "default-session"):
            arms = [json.loads(subprocess.check_output([
                sys.executable, __file__, tree, args.export, path, "--threads", str(args.threads),
                "--capture", mode])) for tree in (args.base, HERE.parents[1])]
            if arms[0] != arms[1]:
                raise RuntimeError(f"{mode} FP32 training mismatch")
            results[mode] = arms[0]
        # Both single-window cases must use the exact first window of the
        # full session. Replay each unique input once across all three ISAs.
        for mode in ("default", "deep"):
            if results[mode]["inputs"] != results["default-session"]["inputs"][:1]:
                raise RuntimeError(f"{mode} activation mismatch")
        counts = subprocess.check_output([
            HERE / "replay_prefill", args.export / "p3b_packed_weights.bin",
            args.export / "p3b_scales.json", shared, str(args.threads), path])
        results["dots_per_path"] = sum(map(int, counts.split()))
        if results["dots_per_path"] != 8*128*12*9*768:
            raise RuntimeError("incomplete training replay")
        results["differences"] = 0
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
