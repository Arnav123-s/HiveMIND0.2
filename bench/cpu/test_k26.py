"""Full 12x768 CPU lifecycle. Fresh subprocess per pair of feature flags."""
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent


def synthetic(folder):
    """Independent six-payload export. Only fixture digests replace production pins."""
    import checkpoint_inputs as inputs
    import p3_engine
    rng = np.random.default_rng(7)
    packed = rng.bytes(10_616_832)
    sha = hashlib.sha256(packed).hexdigest()
    (folder / "p3b_packed_weights.bin").write_bytes(packed)
    meta = dict(n_layers=48, n_bits=84_934_656, packed_bytes=len(packed),
                n_scale_values=165_888, all_scales_finite=True, packed_sha256=sha)
    for i, (n, k) in enumerate(p3_engine.P3.shapes):
        prefix = f"layer_{i}_"
        alpha = rng.uniform(1.7, 2., n) / math.sqrt(k)
        meta[prefix+"shape"] = [n, k]
        meta[prefix+"alpha"] = alpha.tolist()
        meta[prefix+"beta"] = (-alpha / 2).tolist()
    (folder / "p3b_scales.json").write_text(json.dumps(meta))
    shared = {k: np.full(shape, float(k.endswith("weight")), np.float32)
              for k, shape in p3_engine.P3.shared_shapes.items()}
    shared["tok.weight"] = rng.normal(0, 768**-.5, (256, 768)).astype(np.float32)
    np.savez(folder / "p3b_fp32_tensors.npz", **shared)
    (folder / "p3b_eval_slice.bin").write_bytes(rng.bytes(2**21))
    (folder / "p3b_summary.json").write_text(json.dumps(dict(packed_sha256=sha)))
    (folder / "p3b_run.py").write_text("raise AssertionError('data only')\n")
    paths = sorted(folder.glob("p3b_*"))
    hashes = {p.name: inputs.sha256_file(p) for p in paths}
    pin = folder / "p3b_hashes.txt"
    pin.write_text("".join(f"{h}  {n}\n" for n, h in hashes.items()))
    return inputs.sha256_file(pin), hashes


def digest(state):
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        h.update(k.encode())
        h.update(v.tobytes())
    return h.hexdigest()


def run(folder, mask):
    import gc
    import torch
    import checkpoint_inputs
    import p3b_gate
    from standalone import Standalone
    torch.set_num_threads(1)
    pin, hashes = synthetic(folder)
    checkpoint_inputs.P3B_HASHES = pin
    p3b_gate.HASHES = {k: hashes[k] for k in p3b_gate.HASHES}
    raw = np.random.default_rng(915).bytes(2049)
    probes = [bytes(range(64)), bytes(range(256))*2]

    def machine(initialize=False):
        return Standalone(folder, folder / "store", threads=1, initialize=initialize,
                          k20c=bool(mask & 1), k24=bool(mask & 2))

    def request(s):
        return dict(expected_parent=s.head, request_id=(s.uuid, s.sequence+1))

    def probe(m):
        result = []
        with torch.no_grad():
            for data in probes:
                a = m.infer(data)
                assert a.shape == (len(data), 256) and a.dtype == np.float32
                assert np.isfinite(a).all() and a.flags.c_contiguous
                x = torch.tensor([list(data)])
                b = m.store.model.next_piece(x)[0]
                assert np.max(np.abs(a-b.numpy())) <= .05
                def score(t):
                    return torch.nn.functional.cross_entropy(t[:-1].double(), x[0, 1:]).item()/math.log(2)
                nll = score(torch.from_numpy(a))
                assert abs(nll-score(b)) <= .0005
                result.append((hashlib.sha256(a).hexdigest(), nll, hashlib.sha256(b.numpy()).hexdigest()))
        return digest(m.store.state()), result

    with machine(True) as m:
        s = m.attach()
        assert len(s.model.qlinears()) == 48
        assert sum(x.weight.numel() for x in s.model.qlinears()) == 84_934_656
        base = probe(m)
        initial = s.state()
        weights = [v.numpy().tobytes() for v in s.update.bits]
        req = request(s)
        steps, staged = [], []
        def evaluate(engine):
            assert engine is m.engine
            staged.append(hashlib.sha256(engine.forward(probes[0])).hexdigest())
            return True
        losses, key = m.learn(raw[:1025], **req, observe=lambda t: steps.append(t.step), evaluate=evaluate)
        assert len(losses) == 8 and steps == list(range(1, 9))
        assert weights == [v.numpy().tobytes() for v in s.update.bits]
        saved = probe(m)
        assert staged == [saved[1][0][0]] and saved[1] != base[1]
        state = s.state()
        for name in ("k20c", "k24"):
            assert any(k.startswith(name) for k in state) == (name == "k20c" and bool(mask&1)
                                                              or name == "k24" and bool(mask&2))
        if mask & 1:
            assert state["k20c_alpha"].tobytes() != initial["k20c_alpha"].tobytes()
            assert state["k20c_bits"].tobytes() != initial["k20c_bits"].tobytes()
            assert state["k20c_flips"].item() > 0
        if mask & 2:
            assert np.any(state["k24_45_slow"]) and state["k24_45_flips"].item() > 0
        assert m.generate(b"\0abc", 3) == m.generate(b"\0abc", 3)
        assert len(m.generate(probes[1], 2)) == 2
        size = (s.folder / (key+".npz")).stat().st_size
        assert size <= 262144
    del s, m
    gc.collect()
    with machine() as m:
        assert hashlib.sha256(m.infer(probes[0])).hexdigest() == saved[1][0][0]
        assert m.store is None and m.engine.plan["training_backend"] == "unresolved"
        s = m.attach()
        assert probe(m) == saved
        assert m.learn(raw[:1025], **req, evaluate=evaluate,
                       observe=lambda _: pytest.fail("duplicate learning")) == (losses, key)
        assert len(staged) == 1
        next_losses, _ = m.learn(raw[1024:], replay=True, **request(s))
        after = probe(m)
        rolled = m.rollback(key, **request(s))
        assert rolled != key and s.sequence == 3 and probe(m) == saved
        prefix, _ = m.learn(raw[1024:], replay=True, stop=4, **request(s))
    del s, m
    gc.collect()
    with machine() as m:
        s = m.attach()
        suffix, _ = m.learn(None, **request(s))
        assert prefix + suffix == next_losses and probe(m) == after
        assert s.step == 16 and s.cursor == 1792 and len(s.pending_session().tail) == 257
        m.rollback(**request(s))
        assert probe(m) == base
    del s, m
    gc.collect()
    with machine() as m:
        assert hashlib.sha256(m.infer(probes[0])).hexdigest() == base[1][0][0]
        assert m.store is None
        m.attach()
        assert probe(m) == base
    assert not torch.cuda.is_initialized()
    return dict(mask=mask, peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                snapshot_bytes=size, base=base[1][0][0], learned=saved[1][0][0],
                state=saved[0], losses=losses)


@pytest.fixture(scope="module", autouse=True)
def native():
    subprocess.run(["make", "-C", HERE, "-j2", "standalone"], check=True)


@pytest.mark.parametrize("mask", range(4), ids=["bare", "k20c", "k24", "both"])
def test_full_cpu_round_trip(mask, tmp_path):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_CBWR="AVX2")
    output = subprocess.check_output([sys.executable, __file__, tmp_path, str(mask)], env=env, text=True)
    print(output, end="")
    assert json.loads(output)["peak_bytes"] < 2_000_000_000


def test_abi_rejects_invalid_inputs():
    from engine_b import _library, _Plan, _Request, _Spans
    lib, out = _library(), C.c_void_p()
    req = _Request(C.sizeof(_Request), 1, 1, 1, 1, 1, 1, 1, 2_000_000_000)
    plan = _Plan(C.sizeof(_Plan), 1)
    for item, field, bad in ((req, "struct_size", 39), (plan, "version", 2),
                             (req, "decode_backend", 25), (req, "prefill_threads", 5)):
        old = getattr(item, field)
        setattr(item, field, bad)
        with pytest.raises(RuntimeError, match="request|backend|threads"):
            lib.hmb_open_v1(C.byref(out), C.byref(_Spans()), C.byref(req), C.byref(plan))
        assert not out.value
        setattr(item, field, old)
    with pytest.raises(RuntimeError, match="spans"):
        lib.hmb_open_v1(C.byref(out), C.byref(_Spans()), C.byref(req), C.byref(plan))
    with pytest.raises(RuntimeError, match="forward"):
        lib.hmb_forward_v1(None, b"\0", 1, None)
    lib.hmb_close_v1(None)


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]), int(sys.argv[2]))))
