"""Offline S-W12b ablation of the final unmodified boundary, first 32 held blocks only."""
import argparse
import json
from pathlib import Path

import bench_full48_continual as run


def recenter(u, *, reset_scales):
    """Keep the original P3b row means and both S-W12 level constraints."""
    torch = run.torch
    lo, hi = run.device.train.LOCKED["alpha_clamp"]
    clipped = 0
    for i, (p0, a0, b0) in enumerate(u.anchors):
        p = u.density[i] = u.bits[i].float().mean(1)
        a, b, init = u.alpha[i], u.beta[i], u.alpha_0[i]
        requested = a0 if reset_scales else a.clone()
        mean = b0 + p0 * a0
        floor = torch.maximum(mean / (1 + p), -mean / (2 - p))
        a.copy_(requested.clamp(min=torch.maximum(floor, lo * init), max=hi * init))
        clipped += int(torch.count_nonzero(a != requested))
        b.copy_(b0 + (p0 - p) * a0 - p * (a - a0)).clamp_(min=-2*a, max=a)
    u.install()
    return clipped


def diagnose(args):
    rev = run.source_info(args)["revision"]
    run.check(rev == run.read(args.baseline / "config.json")["revision"], "wrong revision")
    run.bind(args)
    torch = run.torch
    torch.set_num_threads(1)
    _, _, held, info = run.bench.inputs(args.export)
    run.check(tuple(held.shape) == (256, 512), "wrong P3b slice")
    sample = held[:32]
    u = run.create(args.export, 1200 + run.COUNT)
    base_bits = [v.clone() for v in u.bits]
    runs = {}

    def measure(name, clipped=0):
        errors, deltas = [], []
        for i, (p0, a0, b0) in enumerate(u.anchors):
            errors.append((u.beta[i] + u.density[i]*u.alpha[i] - (b0 + p0*a0)).abs().max())
            deltas.append((u.alpha[i] - a0) / u.alpha_0[i])
        error = float(torch.stack(errors).max())
        run.check(error <= 1e-7, "row mean changed")
        changed = sum(int(torch.count_nonzero(v != v0))
                      for v, v0 in zip(u.bits, base_bits, strict=True))
        score = run.w12.score(u.model, sample)
        runs[name] = dict(bpb=score, drift_bpb=score-runs["frozen"]["bpb"] if runs else 0.,
                          model_sha256=run.weights(u), bits_from_p3b=changed,
                          scale_rms_fan_in=float(torch.cat(deltas).double().square().mean().sqrt()),
                          scales_clipped=clipped, max_abs_row_mean_error=error)

    with torch.no_grad():
        measure("frozen")
        meta = run.reopen(args.baseline / "store", run.COUNT, u)
        measure("full")
        for dest, src in zip(u.bits, base_bits, strict=True):
            dest.copy_(src)
        measure("scales_only", recenter(u, reset_scales=False))
        run.reopen(args.baseline / "store", run.COUNT, u)
        measure("bits_only", recenter(u, reset_scales=True))
    return dict(revision=rev, session=run.COUNT, boundary_sha256=meta["boundary_sha256"],
                scope="Diagnostic only. First 32 official blocks. No updates or selection.",
                held_slice_sha256=info["held_slice_sha256"], blocks=len(sample),
                targets=len(sample)*511, threads=torch.get_num_threads(),
                total_bits=sum(v.numel() for v in u.bits), total_scales=sum(v.numel() for v in u.alpha),
                scale_units="Pooled RMS of (alpha - alpha_P3b) / (2 / sqrt(fan_in))",
                runs=runs, interaction_bpb=runs["full"]["drift_bpb"]
                - runs["scales_only"]["drift_bpb"] - runs["bits_only"]["drift_bpb"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(guarded=False)
    for name in ("source", "export", "baseline", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = json.dumps(diagnose(args), allow_nan=False, indent=2) + "\n"
    run.publish(args.output, result.encode())
    print(result, end="")
