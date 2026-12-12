"""Synthetic correctness tests only; no P3 quality/throughput claims."""
import hashlib
import json

import numpy as np
import pytest
import torch

from p3_engine import (BACKENDS, ExportError, ModelConfig, P3Model, extract_shared_state,
                       inspect_export, NativeLibrary, resolve_backend)
from p3_reference import Tiny


def fixture(tmp_path, order="big", config=ModelConfig(dim=64,layers=3,heads=4,ctx=256)):
    """Generate known trained-like FP32 tensors and a matching packed export."""
    rng = np.random.default_rng(9)
    bits = []
    meta = {}
    c = config
    torch.manual_seed(11)
    model = Tiny(layers=c.layers,dim=c.dim,heads=c.heads,rotary=True)
    # Vary the embedding and normalization scales/biases; identity/zero-only
    # tests could hide omission of trained shared tensors.
    with torch.no_grad():
        for name,p in model.named_parameters():
            if name in c.shared_shapes:
                if name=="tok.weight":
                    p.normal_(std=c.dim**-0.5)
                elif name.endswith(".bias"):
                    p.normal_(std=0.12)
                else:
                    p.uniform_(0.8,1.2)
        for i, (n,k) in enumerate(c.shapes):
            b = rng.integers(0,2,(n,k),dtype=np.uint8)
            alpha = rng.uniform(1.0,2.2,n).astype(np.float32) / np.float32(np.sqrt(k))
            beta = -alpha*rng.uniform(0.4,0.6,n).astype(np.float32)
            meta.update({f"layer_{i}_shape":[n,k], f"layer_{i}_alpha":alpha.tolist(),
                         f"layer_{i}_beta":beta.tolist()})
            packed = np.packbits(b,axis=1,bitorder=order)
            bits.append(packed.tobytes())
            m = model.qlinears()[i]
            m.weight.copy_(torch.from_numpy(alpha[:,None]*b.astype(np.float32)+beta[:,None]))
    packed = b"".join(bits)
    meta.update(n_layers=len(c.shapes),n_bits=len(packed)*8,packed_bytes=len(packed),
                n_scale_values=sum(2*n for n,k in c.shapes),all_scales_finite=True,
                packed_sha256=hashlib.sha256(packed).hexdigest(),bitorder=order)
    p = tmp_path/"bits.bin"; p.write_bytes(packed)
    s = tmp_path/"scales.json"; s.write_text(json.dumps(meta))
    f = tmp_path/"shared.npz"
    return c,p,s,f,model


def test_backend_mask(monkeypatch):
    monkeypatch.delenv("HM_CPU_DISABLE", raising=False)
    native = NativeLibrary()
    with pytest.raises(ValueError, match="backend"):
        native.backend("bogus")
    available = [name for name in ("avx512","avx2","neon","scalar")
                 if native.lib.hm_resolve_backend(BACKENDS[name]) == BACKENDS[name]]
    assert resolve_backend() == available[0]
    # Mask progressively. A forced, disabled path must never silently fall back.
    for masked in (["avx512"], ["avx512","avx2","neon"]):
        monkeypatch.setenv("HM_CPU_DISABLE", ",".join(masked))
        assert resolve_backend() == next(name for name in available if name not in masked)
        for backend in masked:
            assert native.lib.hm_resolve_backend(BACKENDS[backend]) == -2
            with pytest.raises(RuntimeError, match="unavailable"):
                native.backend(backend)


@pytest.mark.parametrize("order", ["big","little"])
def test_complete_forward(tmp_path, order):
    c,p,s,f,model = fixture(tmp_path,order)
    report = inspect_export(p,s,config=c)
    assert report["missing_shared_values"] == sum(np.prod(v) for v in c.shared_shapes.values())
    with pytest.raises(ExportError, match="missing trained shared state"):
        P3Model(p,s,config=c)
    info = extract_shared_state(model.state_dict(),p,s,f,config=c,bitorder=order)
    assert info["tensor_count"] == len(c.shared_shapes)
    assert info["fp32_values"] == report["missing_shared_values"]
    tokens = np.random.default_rng(10).integers(0,256,(1,256),dtype=np.int64)
    results = {}
    native = NativeLibrary()
    for backend in ("scalar","auto","avx512","avx2","neon"):
        if native.lib.hm_resolve_backend(BACKENDS[backend]) == -2:
            with pytest.raises(RuntimeError, match="unavailable"):
                native.backend(backend)
            continue
        with P3Model(p,s,f,config=c,threads=2,backend=backend) as engine:
            actual = engine(tokens)
            expected = engine.reference(tokens)
            assert actual.shape == (1,256,256)
            assert actual.dtype == np.float32
            match = np.mean(actual.argmax(-1)==expected.argmax(-1))*100
            err = np.max(np.abs(actual-expected))
            print(f"synthetic order={order} backend={engine.actual_backend}: argmax={match:.1f}%, max_abs={err:.9g}")
            assert match == 100
            assert err <= 1e-3
            results[backend] = actual
            assert actual.tobytes() == results["scalar"].tobytes()


def test_cache_and_validation(tmp_path):
    c,p,s,f,model = fixture(tmp_path,config=ModelConfig(dim=32,layers=2,heads=4,ctx=8))
    extract_shared_state(model.state_dict(),p,s,f,config=c)
    with P3Model(p,s,f,config=c,backend="scalar") as engine:
        with pytest.raises(ExportError, match="original P3b"):
            engine.swap_last_block(None)
        seq = np.array([[17,0,22,91,4,8]],dtype=np.int64)
        got = engine.generate(seq,5)
        ref = []
        for _ in range(5):
            nxt = engine.reference(seq)[:,-1:].argmax(-1)
            seq = np.concatenate((seq,nxt),axis=-1)[:,-c.ctx:]
            ref.append(nxt)
        np.testing.assert_array_equal(got,np.concatenate(ref,axis=1))
        with pytest.raises(ValueError, match="tokens out"):
            engine([256])
        with pytest.raises(ValueError, match="integers"):
            engine([1.5])
    with pytest.raises(ExportError, match="bitorder"):
        P3Model(p,s,f,config=c,bitorder="little")
    # Recovery refuses unrelated state even when it has the right shape.
    with torch.no_grad():
        model.qlinears()[0].weight[0,0] += 0.25
    with pytest.raises(ExportError,match="checkpoint not identical"):
        extract_shared_state(model.state_dict(),p,s,f,config=c)
    p.write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ExportError):
        inspect_export(p,s,config=c)


def test_swap_and_rollback(tmp_path, monkeypatch):
    """Use a small synthetic 12-block export as the pinned fixture."""
    import checkpoint_inputs
    import p3_engine

    c,p,s,f,model = fixture(tmp_path,config=ModelConfig(dim=32,layers=12,heads=4,ctx=8))
    extract_shared_state(model.state_dict(),p,s,f,config=c)
    p = p.rename(tmp_path/"p3b_packed_weights.bin")
    s = s.rename(tmp_path/"p3b_scales.json")
    f = f.rename(tmp_path/"p3b_fp32_tensors.npz")
    digest = checkpoint_inputs.sha256_file(p)
    (tmp_path/"p3b_summary.json").write_text(json.dumps({"packed_sha256": digest}))
    (tmp_path/"p3b_run.py").write_bytes(b"")
    (tmp_path/"p3b_eval_slice.bin").write_bytes(b"")
    hashes = tmp_path/"p3b_hashes.txt"
    hashes.write_text("".join(f"{checkpoint_inputs.sha256_file(q)}  {q.name}\n"
                              for q in tmp_path.glob("p3b_*")))
    monkeypatch.setattr(checkpoint_inputs, "P3B_HASHES", checkpoint_inputs.sha256_file(hashes))
    monkeypatch.setattr(p3_engine, "P3", c)
    duplicate = tmp_path/"other.npz"
    duplicate.write_bytes(f.read_bytes())
    with P3Model(p,s,duplicate,config=c,expected_packed_sha256=digest) as engine:
        with pytest.raises(ExportError, match="original P3b"):
            engine.swap_last_block(None)
    with P3Model(p,s,f,config=c,expected_packed_sha256=digest) as engine:
        tokens = [17,0,22,91]
        base = engine(tokens)
        base_dense = engine.reference(tokens)
        _, cache = engine._forward(engine._tokens(tokens), make_cache=True)
        overlay = {k: v.clone() for k,v in engine.shared.items() if k.startswith("blocks.11.ln")}
        overlay["blocks.11.ln2.bias"] += 0.4
        for i in range(44,48):
            _, a, b = engine.layers[i]
            overlay[f"alpha_{i}"] = a.numpy() * 1.25
            overlay[f"beta_{i}"] = b * 0.9
        with pytest.raises(ExportError):
            engine.swap_last_block(dict(overlay, beta_47=torch.full_like(b, float("nan"))))
        np.testing.assert_array_equal(engine(tokens), base)
        assert engine._dense is not None
        engine._forward(engine._tokens([12]), cache)

        engine.swap_last_block(overlay)
        assert engine._dense is None
        with pytest.raises(ValueError, match="stale KV"):
            engine._forward(engine._tokens([12]), cache)
        overlay["blocks.11.ln2.bias"].zero_()
        overlay["alpha_47"].fill(0)
        for i in range(44,48):
            _, a, b = engine.layers[i]
            assert (a > 0).all()
            assert torch.equal(engine.projections[i].w0, b)
            assert torch.equal(engine.projections[i].w1, a+b)
        assert engine.shared["blocks.11.ln2.bias"].count_nonzero()
        got = engine(tokens)
        assert not np.array_equal(got, base)
        np.testing.assert_allclose(got, engine.reference(tokens), atol=1e-3)

        _, cache = engine._forward(engine._tokens(tokens), make_cache=True)
        engine.swap_last_block(None)
        assert engine._dense is None
        with pytest.raises(ValueError, match="stale KV"):
            engine._forward(engine._tokens([12]), cache)
        np.testing.assert_array_equal(engine(tokens), base)
        np.testing.assert_array_equal(engine.reference(tokens), base_dense)


def test_optional_full_payload(tmp_path):
    """Real packed P3 binary and scales + ARTIFICIAL shared state, not P3 parity."""
    import os
    from pathlib import Path
    from p3_engine import P3

    path = os.environ.get("HIVEMIND_P3_ARTIFACT_DIR")
    if not path:
        pytest.skip("set HIVEMIND_P3_ARTIFACT_DIR for optional full-size mixed-state correctness")
    base = Path(path)
    rng = np.random.default_rng(42)
    shared = {}
    for name,shape in P3.shared_shapes.items():
        if name == "tok.weight":
            t = rng.normal(0,P3.dim**-0.5,shape)
        elif name.endswith(".bias"):
            t = rng.normal(0,0.12,shape)
        else:
            t = rng.uniform(0.8,1.2,shape)
        shared[name] = t.astype(np.float32)
    f = tmp_path/"ARTIFICIAL_SHARED.npz"
    np.savez(f,**shared)
    with P3Model(base/"p3_packed_weights.bin",base/"p3_scales.json",f,
                 threads=4,backend="auto") as model:
        ids = rng.integers(0,256,(1,256),dtype=np.int64)
        got = model(ids)
        ref = model.reference(ids)
        match = np.mean(got.argmax(-1)==ref.argmax(-1))*100
        err = float(np.max(np.abs(got-ref)))
        print(f"Full 85M mixed-state correctness ONLY; backend={model.actual_backend}, "
              f"argmax={match:.1f}%, max_abs={err:.12g}; NOT trained P3 parity")
        assert got.shape == (1,256,256)
        assert match == 100 and err <= 1e-3
