"""Full-size standalone acceptance checks, using the pinned P3b export."""
import hashlib
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from standalone import Standalone


def digest(s):
    h = hashlib.sha256()
    for k, a in sorted(s.state().items()):
        h.update(k.encode())
        h.update(a.tobytes())
    return h.hexdigest()


@pytest.fixture
def export():
    if not os.environ.get("P3B"):
        pytest.skip("set P3B to run the authenticated lifecycle")
    return Path(os.environ["P3B"])


def test_champion_rollback_and_resume(export, tmp_path):
    def machine():
        return Standalone(export, tmp_path, threads=1, arm="integrated")

    raw = np.random.default_rng(791).bytes(2049)
    x = raw[:512]
    with machine() as m:
        s = m.attach()
        assert len(s.model.blocks) == 12 and s.model.d == 768
        assert sum(q.weight.numel() for q in s.model.qlinears()) == 84_934_656
        assert s.read.bits.shape == s.read.vote.evid[0].shape == (768, 768)
        initial = s.read.bits.clone()
        m.learn(raw[:1025])
        first = s.head
        path = tmp_path / (first + ".npz")
        assert 262144 < path.stat().st_size <= s.max_bytes
        assert path.stat().st_size == len(path.read_bytes())
        assert s.state()["k20c_bits"].nbytes == 73728
        # Each of the 768 columns receives switches, including both halves.
        changed = initial != s.read.bits
        assert changed.any(0).all() and all(part.any() for part in changed.chunk(2))
        expected = digest(s)
        logits = m.infer(x)
        assert np.isfinite(logits).all()
        # Every streaming prefix vs full prefill, including positions >128.
        streamed = np.stack([m.engine.forward_step(token, i) for i, token in enumerate(x)])
        assert streamed.tobytes() == logits.tobytes()
        altered = x[:255] + bytes(v ^ 255 for v in x[255:])
        assert m.infer(altered)[:255].tobytes() == logits[:255].tobytes()
        assert m.infer(x[:255]).tobytes() == logits[:255].tobytes()
        with torch.no_grad():
            oracle = s.model(torch.tensor([list(x)]))[0].numpy()
        assert np.max(np.abs(oracle-logits)) < .05
        full = m.learn(raw[1024:], replay=True)
        final = digest(s), m.infer(x[:64]).tobytes()
        m.rollback(first)
        assert digest(s) == expected and m.infer(x).tobytes() == logits.tobytes()
        prefix = m.learn(raw[1024:], replay=True, stop=4)
    with machine() as m:
        assert prefix + m.learn(raw[1024:]) == full
        assert (digest(m.store), m.infer(x[:64]).tobytes()) == final
        m.rollback(first)
    with machine() as m:
        assert m.infer(x).tobytes() == logits.tobytes()
        assert digest(m.store) == expected


@pytest.mark.parametrize("arm", ["bare", "fixed", "integrated"])
def test_authenticated_paired_step(export, tmp_path, arm):
    raw = np.random.default_rng(914).bytes(8193)
    with Standalone(export, tmp_path, arm=arm, paired=True, threads=1) as m:
        s = m.attach()
        before = s.read.layer.weight.clone() if s.read else None
        logits = m.infer(raw[:64])
        with torch.no_grad():
            oracle = s.model(torch.tensor([list(raw[:64])]))[0].numpy()
        assert np.max(np.abs(oracle-logits)) < .05
        s.advance(raw, stop=1)
        assert (s.step, s.cursor) == (1, 1024)
        if s.read:
            assert torch.equal(before, s.read.layer.weight) == (arm == "fixed")
        assert logits.tobytes() == m.infer(raw[:64]).tobytes()
        s.save()
        state, logits = digest(s), m.infer(raw[:64])
    with Standalone(export, tmp_path, arm=arm, paired=True, threads=1) as m:
        assert state == digest(m.attach())
        assert logits.tobytes() == m.infer(raw[:64]).tobytes()
