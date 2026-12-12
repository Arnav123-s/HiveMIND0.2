"""One warmed, isolated arm of w23_pairs.py. Read length and repeat count on stdin."""
import hashlib
import json
from pathlib import Path
import resource
import sys
import tempfile
from time import perf_counter
from types import SimpleNamespace


def training(machine, tree, mode):
    store = machine.attach()
    import torch
    import ondevice as device
    from full48 import check_training

    data = (tree / "README.md").read_bytes()[4096:5121]
    check_training(machine.export, data)
    x, y = device.windows(data)
    update = store.update
    model = update.model if mode == "deep" else store.model
    if mode != "default-session":
        x, y = x[:1], y[:1]

    # Capture the actual pre-head FP32 values without keeping a previous graph.
    outputs = []
    model.lnf.register_forward_hook(lambda _, args, h: outputs.append(h.detach()))

    def record(loss, done=0.):
        if not loss.requires_grad:
            raise RuntimeError("training graph missing")
        outputs.append(loss.detach())

    # Keep the same frozen-prefix selection and fallback as adapt_windows.
    # Substitute just the backward/optimizer step, so all windows see P3b.
    forward_only = SimpleNamespace(kernels=update.kernels, step=record, step_n=0)

    def forward():
        outputs.clear()
        if mode != "deep":
            device.adapt_windows(model, forward_only, x, y)
        else:
            # FullModel.advance up to backward, including its projection hooks.
            update.begin()
            h = model.tok(x)
            rope = device.train.rotary_tables(device.WIDTH, model.d // model.heads, x.device)
            for block in model.blocks:
                h = block(h, rope, project=update.project)
            loss, _, update.margin_scale = device.train.margin_loss_from_hidden(model, model.lnf(h), y)
            record(loss)
            # No backward or vote will consume the 48 saved inputs.
            update.project.inputs.clear()

    @torch.no_grad()
    def digest():
        # The loss function only returns a scalar. Replay its tied FP32 head
        # outside the timer for an exact digest of every logit and loss.
        if len(outputs) != 2 * len(x):
            raise RuntimeError("missing training outputs")
        sha = hashlib.sha256()
        for h, loss in zip(outputs[::2], outputs[1::2]):
            logits = torch.nn.functional.linear(h.reshape(-1, model.d), model.tok.weight)
            if not (torch.isfinite(logits).all() and torch.isfinite(loss)):
                raise FloatingPointError("nonfinite training result")
            sha.update(logits.numpy())
            sha.update(loss.numpy())
        return sha.hexdigest()

    return forward, digest, update.kernels


def main():
    root, export, mode, threads = sys.argv[1:]
    tree = Path(root)
    # Even though this script lives in the candidate, all engine and trainer
    # imports must resolve to the selected arm's tree.
    sys.path[0] = str(tree / "bench" / "cpu")
    from cpu_steal import elapsed, snapshot
    from standalone import Standalone

    with tempfile.TemporaryDirectory() as folder, Standalone(
            export, folder, threads=int(threads), simd="auto", deep_adapt=mode == "deep") as machine:
        prefill = mode == "prefill"
        if prefill:
            with (machine.export / "p3b_eval_slice.bin").open("rb") as stream:
                prompt = stream.read(512)
        else:
            forward, digest, kernels = training(machine, tree, mode)
        print("ready", flush=True)
        for line in sys.stdin:
            length, repeats = map(int, line.split())
            if prefill:
                data = prompt[:length]
            elif length != (1024 if mode == "default-session" else 128):
                raise ValueError("unexpected training length")
            before = snapshot()
            start = perf_counter()
            if prefill:
                for _ in range(repeats):
                    logits = machine.engine.forward(data)
            else:
                for _ in range(repeats):
                    forward()
            seconds = perf_counter() - start
            timing = elapsed(before)
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            sha = hashlib.sha256(logits).hexdigest() if prefill else digest()
            row = dict(seconds=seconds, sha256=sha, peak_rss_kib=peak, **timing)
            if not prefill:
                row.update(update_backend=kernels.backend, fast_prefix=kernels.fast_prefix)
            else:
                row.update(backend=machine.engine.plan["prefill_backend"])
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
