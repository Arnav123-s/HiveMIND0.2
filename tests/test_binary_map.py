"""J6: the binary map's maths checked by brute force, and its sources checked to fail closed."""
import csv
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import binary_map as bm  # noqa: E402

N = 6  # brute-force block size: 3^6 ternary and 2^6 binary patterns


def brute(x):
    """Best ||Px||^2 over every pattern, by least squares."""
    best = {"tern": 0.0, "aff": 0.0, "pure": 0.0}
    for t in itertools.product((-1, 0, 1), repeat=N):
        t = np.array(t, float)
        if t.any():
            best["tern"] = max(best["tern"], (x @ t) ** 2 / (t @ t))
    for t in itertools.product((0, 1), repeat=N):
        t = np.array(t, float)
        if t.any():
            best["pure"] = max(best["pure"], (x @ t) ** 2 / (t @ t))
        m = np.stack([np.ones(N), t], 1)
        coef, *_ = np.linalg.lstsq(m, x, rcond=None)
        p = m @ coef
        best["aff"] = max(best["aff"], float(p @ p))
    return best


@pytest.mark.parametrize("seed", range(12))
def test_projections_equal_brute_force(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(3, N)) * rng.choice([0.0, 1.0, 5.0], size=(3, N)) + rng.choice([0.0, 0.7])
    nx, pt, pa, pp = bm.projections(x, block=N)
    want = [brute(g) for g in x]
    assert nx == pytest.approx(float((x ** 2).sum()))
    assert pt == pytest.approx(sum(w["tern"] for w in want), rel=1e-9, abs=1e-12)
    assert pa == pytest.approx(sum(w["aff"] for w in want), rel=1e-9, abs=1e-12)
    assert pp == pytest.approx(sum(w["pure"] for w in want), rel=1e-9, abs=1e-12)


def test_ternary_dna_is_exact():
    """A DNA-like tensor (-s, 0, +s per 128-block) has cos_tern 1 and its exact stored fractions."""
    rng = np.random.default_rng(1)
    t = rng.choice([-1, 0, 1], size=(8, 256), p=[0.3, 0.4, 0.3]).astype(np.float32)
    s = np.repeat(rng.uniform(0.01, 0.1, size=(8, 2)), 128, axis=1).astype(np.float32)
    r = bm.site(t * s, "exact")
    assert r["cos_tern"] == pytest.approx(1.0, abs=1e-6)
    assert r["n"] == t.size and r["n_zero"] == int((t == 0).sum())
    assert r["f_0"] == pytest.approx((t == 0).mean()) and r["f_+1"] == pytest.approx((t > 0).mean())


def test_exact_and_absmean_states_differ():
    """Base fractions are never the adapters': a tiny non-zero value is a sign in W0's exact states, a 0 under AbsMean."""
    x = np.array([1e-9, -1e-9, 1.0, -1.0] * 32, np.float32)
    ex, ab = bm.site(x, "exact"), bm.site(x, "absmean")
    assert ex["f_0"] == 0.0 and ex["state_method"] == "exact"
    assert ab["f_0"] == pytest.approx(0.5) and ab["gamma"] == pytest.approx(0.25, rel=1e-6)


def test_psign():
    st = np.array([1] * 100 + [-1] * 28 + [1] * 64 + [-1] * 64 + [0] * 128, np.int8)
    blocks, signed, mean, frac = bm.psign(st)
    assert (blocks, signed) == (3, 2)
    assert mean == pytest.approx((100 / 128 + 0.5) / 2) and frac == 0.0


def test_full_tensor_only():
    with pytest.raises(ValueError):
        bm.site(np.ones(130, np.float32), "absmean")


def test_delta_scale_and_edit_vs_dna():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(4, 128)).astype(np.float32), rng.normal(size=(256, 4)).astype(np.float32)
    dw, r = bm.delta(a, b, alpha=8.0)
    assert r == 4 and np.allclose(dw, 2.0 * b @ a, rtol=1e-5)
    w0 = np.where(rng.random(dw.shape) < 0.5, 0.0, np.sign(rng.normal(size=dw.shape)) * 0.05).astype(np.float32)
    rel, opp = bm.edit_vs_dna(dw, w0)
    assert rel == pytest.approx(np.linalg.norm(dw) / np.linalg.norm(w0), rel=1e-5)
    nz = w0 != 0
    assert opp == pytest.approx(((np.sign(dw) == -np.sign(w0)) & nz).sum() / nz.sum())


def test_patterns():
    a = {"f_0": 0.10, "psign_mean": 0.60, "dcos_aff": 0.03, "dcos_pure": 0.30}
    b = {"f_0": 0.50, "psign_mean": 0.85, "dcos_aff": 0.20, "dcos_pure": 0.05}
    assert bm.patterns(a) == {"A": True, "B": False, "C": None}
    assert bm.patterns(b) == {"A": False, "B": True, "C": None}
    assert bm.patterns({**a, "psign_mean": 0.71})["A"] is False
    assert bm.patterns({**b, "f_0": 0.44})["B"] is False


def test_g81_adapters_from_the_manifest():
    names = bm.adapters_of("g81")
    assert sorted(names) == ["g81code", "g81code2", "g81data", "g81data2", "g81sources", "g81sources2", "g81trunk",
                             "g81words", "g81words2"]
    assert all(v["safetensors"][0].startswith("g81/") and len(v["safetensors"][1]) == 64 for v in names.values())


def _cell(path, rank=4, layers=(22, 23)):
    from safetensors.numpy import save_file
    rng = np.random.default_rng(3)
    t = {}
    for layer in layers:
        for organ in ("q_proj", "down_proj"):
            part = bm.PART[organ]
            t[f"base_model.model.model.layers.{layer}.{part}.{organ}.lora_A.weight"] = rng.normal(size=(rank, 128)).astype(np.float32)
            t[f"base_model.model.model.layers.{layer}.{part}.{organ}.lora_B.weight"] = rng.normal(size=(256, rank)).astype(np.float32)
    save_file(t, str(path))


class FakeDNA:
    def get(self, layer, organ):
        rng = np.random.default_rng(layer)
        return (rng.choice([-1, 0, 1], size=(256, 128)) * 0.02).astype(np.float32)


def test_audit_writes_every_view(tmp_path, monkeypatch):
    pytest.importorskip("safetensors")
    p = tmp_path / "t80.g99code.safetensors"
    _cell(p)
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    monkeypatch.setattr(bm, "adapters_of", lambda gen: {"g99code": {"safetensors": ("g99/" + p.name, sha)}})
    adapters = bm.fetch_adapters("g99", tmp_path / "c", local=tmp_path)
    rows = bm.audit("g99", adapters, FakeDNA(), tmp_path / "out", w0_layers=[22], log=lambda *_: None)
    views = {r["view"] for r in rows}
    assert views == {"W0", "A", "B", "dW"}
    assert len([r for r in rows if r["view"] == "W0"]) == 7
    assert len([r for r in rows if r["adapter"] == "g99code"]) == 2 * 2 * 3
    dw = [r for r in rows if r["view"] == "dW"]
    assert all(r["scale"] == 2.0 and r["state_method"] == "absmean" and r["rel_edit_norm"] > 0 for r in dw)
    table = list(csv.DictReader(open(tmp_path / "out" / "g99_binary_map.csv")))
    assert len(table) == len(rows) and set(table[0]) == set(bm.COLUMNS)
    rep = (tmp_path / "out" / "report.md").read_text()
    assert "g99code | dW" in rep and "Pattern C: not computed" in rep


def test_a_wrong_adapter_file_is_refused(tmp_path, monkeypatch):
    p = tmp_path / "t80.g99code.safetensors"
    p.write_bytes(b"not the pinned file")
    monkeypatch.setattr(bm, "adapters_of", lambda gen: {"g99code": {"safetensors": ("g99/" + p.name, "0" * 64)}})
    with pytest.raises(SystemExit, match="refusing"):
        bm.fetch_adapters("g99", tmp_path / "c", local=tmp_path)


def test_the_dna_is_checked_and_pinned(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "model.layers.0.self_attn.q_proj.weight": "model-00001.safetensors"}}))
    (tmp_path / "model-00001.safetensors").write_bytes(b"x")
    calls = []

    def download(**kw):
        calls.append(kw)
        return str(tmp_path / kw["filename"])

    class Api:
        def list_repo_tree(self, *a, **kw):
            calls.append(kw)
            return []

    d = bm.DNAWeights(tmp_path / "c", api=Api(), download=download)
    with pytest.raises(SystemExit, match="refusing"):
        d.get(0, "q_proj")
    assert all(c.get("revision") == bm.DNA_REVISION for c in calls)
    d2 = bm.DNAWeights(tmp_path / "c", api=None, local=tmp_path)
    with pytest.raises(SystemExit, match="refusing"):
        d2.get(0, "q_proj")
