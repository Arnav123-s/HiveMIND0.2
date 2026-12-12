"""Optional explanatory probe. Hold the entire stock trajectory fixed, score no text."""
from collections import defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training/experiments/k21"))
import run


def audit():
    import torch
    from model import data, fingerprint, start, stock
    from oracle import predict
    from protocol import check

    stream = data()[0]["A"]
    m, tr = start(977)
    groups = defaultdict(lambda: dict(count=0, sum_alpha_sq=0., sum_relative_sq=0.))
    for i in range(128):
        w = stream.next()
        loss, _, tr.margin_scale = stock.chunked_margin_gated_loss(m, w[:, :-1], w[:, 1:])
        tr.begin()
        loss.backward()
        with torch.no_grad():
            # Clone the rounding stream inside predict. Advance only the stock optimizer.
            alt = predict(tr, i/768)
            before = tr.bits.copy()
            alpha = [a.double() for a in tr.alpha]
            tr.finish(done=i/768)
            check(torch.equal(alt[-1], tr.rng.get_state()), "unmatched rounding")
            for old, c, k, a, a0 in zip(before, tr.bits, alt[0], alpha, tr.alpha_0, strict=True):
                dc, dk = old != c, old != k
                for name, mask in (("both", dc & dk), ("control_only", dc & ~dk), ("k21_only", dk & ~dc)):
                    count = mask.sum(1)
                    g = groups[name]
                    g["count"] += count.sum().item()
                    g["sum_alpha_sq"] += (count * a.square()).sum().item()
                    g["sum_relative_sq"] += (count * (a/a0).square()).sum().item()
    check(stream.pos == 131072 and tr.flips == groups["both"]["count"] + groups["control_only"]["count"],
          "wrong training exposure or flip count")
    return dict(seed=977, book="Emma", steps=128, scored=False, groups=groups,
                stock_switches=fingerprint(tr.bits), stock_flips=tr.flips)


if __name__ == "__main__":
    with TemporaryDirectory(prefix="k21-probe-") as tmp:
        context = run.context(Path(tmp))
        print(json.dumps(dict(source_sha256=context["source_sha256"], **audit()), indent=2,
                         allow_nan=False, sort_keys=True))
