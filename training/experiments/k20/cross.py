"""Audit every 512 × 256 logit, including native reduction drift."""
import json
from pathlib import Path

import numpy as np
import torch

from sources import sha
from suffix import apply, reference


def scores(name):
    return torch.from_numpy(np.fromfile(name+".bin", dtype="<f4")).view(1, 512, 256)


def exact(a, b):
    return torch.equal(a.view(torch.int32), b.view(torch.int32))


def compare():
    x = torch.tensor(list(Path("tokens.bin").read_bytes()))[None]
    dense = [scores(f"torch{i}") for i in (0, 1)]
    assert not exact(*dense)
    assert exact(scores("common"), dense[1]) and exact(apply(x, dense[0].clone()), dense[1])
    result = dict(common_sha256=sha(dense[1].numpy().tobytes()), changed=int((dense[0] != dense[1]).sum()))
    for backend in ("torch", "a", "b"):
        raw, actual = [scores(backend + str(i)) for i in (0, 1)]
        assert exact(reference(x, raw.clone()), actual), "not exact on native baseline"
        for i, logits in enumerate((raw, actual)):
            result[backend+str(i)] = dict(
                max_abs=(logits-dense[i]).abs().max().item(),
                argmax_matches=int((logits.argmax(-1) == dense[i].argmax(-1)).sum()))
    return result


if __name__ == "__main__":
    print(json.dumps(compare(), allow_nan=False))
