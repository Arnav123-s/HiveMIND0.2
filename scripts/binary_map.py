"""J6: the binary map of a generation's body. Analysis only: it trains nothing, converts nothing, writes no stored file.

    python3 scripts/binary_map.py --gen g81 [--out runs/binary_map/g81] [--no-w0] [--w0-layers 0-35]
    python3 scripts/binary_map.py --gen g81 --adapters DIR [--w0 DIR]   files already on disk (still SHA-checked)

For every site (adapter, layer, projection) and every DNA site (layer, projection), it writes one row per view
(W0, A, B, dW) of g81_binary_map.csv (the spec is docs/specs/J6-binary-map.md):
  tri-state occupancy f_-1 / f_0 / f_+1, sign purity per 128-block, optimal-projection cosines (ternary, affine
  {0,1}, pure {0,1}) and, for dW, the edit's size against the DNA and the share of DNA signs it opposes.
Then report.md: per adapter and view, the n-weighted means and Pattern A / B as computed facts.

Every number is computed on the FULL tensor: each row records n, and n is asserted equal to the tensor's numel.
Base and adapter fractions are never mixed: the view is on every row, and W0's states are the exact stored states
(0 where the stored value is 0, else its sign) while A, B and dW use the AbsMean threshold gamma = 1/2 mean(|X|).

Sources are pinned and checked (fail closed): the adapters at the store's revision STORE_REVISION against
manifests/r1-files.json; the DNA at DNA_REVISION against Hugging Face's own LFS SHA-256 at that revision.
HF_TOKEN is read from Kaggle / Colab secrets or the environment, and never printed.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

STORE = "asrinna118/hivemind-cells"
STORE_REVISION = "71f3b5baad9042e785bca254e0190cbebb7de60f"  # verified 86/86 (manifests/g82.json, final.revision)
DNA = "prism-ml/Ternary-Bonsai-8B-unpacked"
DNA_REVISION = "ac20f03fc62e872399218b659c8e949dfca05769"  # the revision the R2 probe downloaded and recorded
BLOCK = 128
DNA_LAYERS = 36
ORGANS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PART = {o: ("self_attn" if o in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp") for o in ORGANS}
KEY = re.compile(r"base_model\.model\.model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+)\.lora_([AB])\.weight$")
CHUNK = 1 << 15  # blocks per pass of the projection maths (32768 x 129 float64: about 34 MB a buffer)

COLUMNS = ["generation", "adapter", "view", "layer", "organ", "shape", "n", "state_method", "gamma",
           "n_minus", "n_zero", "n_plus", "f_-1", "f_0", "f_+1", "blocks", "blocks_signed", "psign_mean", "psign_frac_ge_080",
           "cos_tern", "cos_aff01", "cos_pure01", "dcos_aff", "dcos_pure", "rel_edit_norm", "sign_oppose_frac",
           "rank", "alpha", "scale", "source", "source_sha256"]

# Pattern rules from the amendment (Part 1). C ("uniform tri-modal kill pattern") has no numeric rule in the brief.
PATTERN_A = {"f_0_max": 0.18, "psign_min": 0.50, "psign_max": 0.70, "dcos_aff_max": 0.04}
PATTERN_B = {"f_0_min": 0.45, "psign_min": 0.80, "dcos_pure_max": 0.05}


# ---------------------------------------------------------------------------------------------------- the maths
def states(x, method):
    """int8 array of -1 / 0 / +1 and gamma. 'exact': the stored state (0 iff the value is 0). 'absmean': 0 where
    |x| <= gamma, gamma = 1/2 mean(|x|) over the whole tensor, else the sign."""
    x = np.asarray(x)
    if method == "exact":
        return np.sign(x).astype(np.int8), 0.0
    if method != "absmean":
        raise ValueError(method)
    gamma = 0.5 * float(np.mean(np.abs(x), dtype=np.float64))
    st = np.sign(x).astype(np.int8)
    st[np.abs(x) <= gamma] = 0
    return st, gamma


def psign(st, block=BLOCK):
    """(blocks, blocks with a non-zero state, mean P_sign, share of those blocks with P_sign >= 0.80).
    P_sign of a block = max(n+, n-) / (n+ + n-) over its non-zero states; a block with none is left out."""
    b = st.reshape(-1, block)
    plus = (b > 0).sum(1)
    minus = (b < 0).sum(1)
    nz = plus + minus
    keep = nz > 0
    p = np.maximum(plus, minus)[keep] / nz[keep]
    if not len(p):
        return len(b), 0, float("nan"), float("nan")
    return len(b), int(keep.sum()), float(p.mean()), float((p >= 0.80 - 1e-12).mean())


def projections(x, block=BLOCK):
    """(||x||^2, ||P_tern x||^2, ||P_aff01 x||^2, ||P_pure01 x||^2) summed over blocks, each block with its own
    optimal scale (and offset for aff01). Exact, not searched:
      tern:   s * t, t in {-1,0,1}^n. For a support of size k the best t is sign(x) there and the best s the mean of
              |x| on it, so ||Px||^2 = (sum of the top-k |x|)^2 / k, maximised over k.
      pure01: s * t, t in {0,1}^n, s of either sign: the top-k of x (s > 0) or of -x (s < 0); (sum)^2 / k.
      aff01:  a + s * t: projection on span{1, t}; the best 2-level split is contiguous in sorted order,
              ||Px||^2 = j * mean(low)^2 + (n - j) * mean(high)^2, maximised over j = 0..n."""
    x = np.asarray(x).reshape(-1, block)
    k = np.arange(1, block + 1, dtype=np.float64)
    j = np.arange(0, block + 1, dtype=np.float64)
    tot = [0.0, 0.0, 0.0, 0.0]
    for i in range(0, len(x), CHUNK):
        g = x[i:i + CHUNK].astype(np.float64)
        tot[0] += float((g * g).sum())
        a = -np.sort(-np.abs(g), axis=1)
        tot[1] += float((np.cumsum(a, 1) ** 2 / k).max(1).sum())
        s = np.sort(g, axis=1)
        low = np.cumsum(s, 1)                    # sum of the k smallest
        high = np.cumsum(s[:, ::-1], 1)          # sum of the k largest
        tot[3] += float(np.maximum((high ** 2 / k).max(1), (low ** 2 / k).max(1)).sum())
        low0 = np.concatenate([np.zeros((len(g), 1)), low], 1)   # j = 0..n smallest in the low level
        up = low0[:, -1:] - low0
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(j > 0, low0 ** 2 / j, 0.0) + np.where(j < block, up ** 2 / (block - j), 0.0)
        tot[2] += float(v.max(1).sum())
    return tuple(tot)


def site(x, method, block=BLOCK):
    """The occupancy, sign purity and projection columns of one full tensor."""
    x = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    n = x.size
    if n == 0 or n % block:
        raise ValueError(f"a tensor of {n} values does not split into {block}-blocks")
    st, gamma = states(x, method)
    n_minus, n_zero, n_plus = int((st < 0).sum()), int((st == 0).sum()), int((st > 0).sum())
    assert n_minus + n_zero + n_plus == n == x.size, "every value is counted, none sampled"
    blocks, signed, pm, pf = psign(st, block)
    nx, pt, pa, pp = projections(x, block)
    ct, ca, cp = ((math.sqrt(v / nx) if nx > 0 else float("nan")) for v in (pt, pa, pp))
    return {"shape": "x".join(map(str, x.shape)), "n": n, "state_method": method, "gamma": gamma,
            "n_minus": n_minus, "n_zero": n_zero, "n_plus": n_plus,
            "f_-1": n_minus / n, "f_0": n_zero / n, "f_+1": n_plus / n,
            "blocks": blocks, "blocks_signed": signed, "psign_mean": pm, "psign_frac_ge_080": pf,
            "cos_tern": ct, "cos_aff01": ca, "cos_pure01": cp, "dcos_aff": ct - ca, "dcos_pure": ct - cp}


def edit_vs_dna(dw, w0):
    """(||dW||_F / ||W0||_F, of W0's non-zero entries the share where dW is non-zero and of the opposite sign)."""
    dw, w0 = np.asarray(dw, dtype=np.float32), np.asarray(w0, dtype=np.float32)
    if dw.shape != w0.shape:
        raise ValueError(f"the edit {dw.shape} and the DNA {w0.shape} differ in shape")
    n0 = float(np.linalg.norm(w0.astype(np.float64)))
    rel = float(np.linalg.norm(dw.astype(np.float64))) / n0 if n0 > 0 else float("nan")
    s0 = np.sign(w0)
    nz = s0 != 0
    opp = (np.sign(dw) == -s0) & nz
    return rel, (float(opp.sum()) / float(nz.sum()) if nz.any() else float("nan"))


def delta(a, b, alpha):
    """dW = (alpha / r) * B @ A, r = A's rows. A (r, in), B (out, r)."""
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    r = a.shape[0]
    if b.shape[1] != r:
        raise ValueError(f"lora_B {b.shape} does not match lora_A {a.shape}")
    return (alpha / r) * (b @ a), r


# ----------------------------------------------------------------------------------------------- classification
def summary(rows):
    """{(adapter, view): n-weighted means of f_0, psign_mean, dcos_aff, dcos_pure, cos_*; sites; n}."""
    out = {}
    for r in rows:
        key = (r["adapter"], r["view"])
        s = out.setdefault(key, {"sites": 0, "n": 0, "_w": {}})
        s["sites"] += 1
        s["n"] += r["n"]
        for c in ("f_-1", "f_0", "f_+1", "psign_mean", "psign_frac_ge_080", "cos_tern", "cos_aff01", "cos_pure01",
                  "dcos_aff", "dcos_pure", "rel_edit_norm", "sign_oppose_frac"):
            v = r.get(c)
            if v is None or v == "" or (isinstance(v, float) and math.isnan(v)):
                continue
            w = s["_w"].setdefault(c, [0.0, 0])
            w[0] += float(v) * r["n"]
            w[1] += r["n"]
    for s in out.values():
        for c, (tot, n) in s.pop("_w").items():
            s[c] = tot / n
    return out


def patterns(s):
    """The pattern facts of one summary entry: {'A': bool, 'B': bool, 'C': None (no numeric rule)}."""
    f0, ps = s.get("f_0"), s.get("psign_mean")
    da, dp = s.get("dcos_aff"), s.get("dcos_pure")
    ok = all(v is not None for v in (f0, ps, da, dp))
    a = ok and f0 <= PATTERN_A["f_0_max"] and PATTERN_A["psign_min"] <= ps <= PATTERN_A["psign_max"] and da <= PATTERN_A["dcos_aff_max"]
    b = ok and f0 >= PATTERN_B["f_0_min"] and ps >= PATTERN_B["psign_min"] and dp <= PATTERN_B["dcos_pure_max"]
    return {"A": bool(a), "B": bool(b), "C": None}


# --------------------------------------------------------------------------------------------------------- I/O
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def token():
    for get in (_kaggle_secret, _colab_secret):
        t = get()
        if t:
            return t
    return os.environ.get("HF_TOKEN") or None


def _kaggle_secret():
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None


def _colab_secret():
    try:
        from google.colab import userdata
        return userdata.get("HF_TOKEN")
    except Exception:
        return None


def adapters_of(gen):
    """{adapter name: {"safetensors": (store path, sha256), "gguf": (store path, sha256)}} for GEN from
    manifests/r1-files.json, e.g. 'g81' -> g81code ... g81words2 and g81trunk."""
    from training import hf_store
    spec = json.loads((ROOT / "manifests" / "r1-files.json").read_text())
    pat = re.compile(rf"t80\.({re.escape(gen)}(?:[a-z]+\d*|trunk))\.(safetensors|gguf)$")
    out = {}
    for a in spec["archives"].values():
        for f in a["files"]:
            m = pat.fullmatch(f["store_name"])
            if m:
                out.setdefault(m.group(1), {})[m.group(2)] = (hf_store.path_in_store(f["store_name"]), f["sha256"])
    return {k: v for k, v in sorted(out.items()) if "safetensors" in v}


def checked(path, want, what):
    got = sha256(path)
    if got != want:
        raise SystemExit(f"binary_map: {what}: SHA-256 {got[:12]}... is not the pinned {want[:12]}...: refusing to measure it")
    return got


def fetch_adapters(gen, folder, download=None, local=None):
    """{name: {"safetensors": path, "gguf": path or None, "sha256": ...}}, every file checked against the manifest."""
    want = adapters_of(gen)
    if not want:
        raise SystemExit(f"binary_map: manifests/r1-files.json names no adapter of {gen}")
    if download is None and local is None:
        from huggingface_hub import hf_hub_download
        tok = token()
        download = lambda **kw: hf_hub_download(token=tok, **kw)  # noqa: E731
    out = {}
    for name, files in want.items():
        got = {}
        for kind, (store_path, sha) in files.items():
            if local is not None:
                p = Path(local) / Path(store_path).name
            else:
                p = Path(download(repo_id=STORE, filename=store_path, repo_type="model", revision=STORE_REVISION,
                                  local_dir=str(folder)))
            got[kind] = (p, checked(p, sha, f"{name}.{kind}"))
        out[name] = {"safetensors": got["safetensors"][0], "sha256": got["safetensors"][1],
                     "gguf": got.get("gguf", (None,))[0]}
    return out


def alpha_of(gguf, rank):
    """lora_alpha from the cell's .gguf (adapter.lora.alpha). Without a .gguf: 2 * rank (training/merge.py write)."""
    if gguf is None:
        return 2.0 * rank, "2*rank (no gguf)"
    from training.gguf_to_peft import _reader
    for f in _reader(gguf).fields.values():
        if f.name == "adapter.lora.alpha":
            return float(f.parts[f.data[0]][0]), "gguf adapter.lora.alpha"
    raise SystemExit(f"binary_map: {gguf} holds no adapter.lora.alpha")


def factors(path):
    """{(layer, organ): {"A": array, "B": array}} of an adapter's .safetensors."""
    from safetensors.numpy import load_file
    out = {}
    for k, v in load_file(str(path)).items():
        m = KEY.fullmatch(k)
        if not m or m.group(3) not in ORGANS:
            raise SystemExit(f"binary_map: {path}: a tensor this audit does not know: {k}")
        out.setdefault((int(m.group(1)), m.group(3)), {})[m.group(4)] = v
    for key, ab in out.items():
        if set(ab) != {"A", "B"}:
            raise SystemExit(f"binary_map: {path}: layer {key[0]} {key[1]} lacks lora_A or lora_B")
    return out


class DNAWeights:
    """The DNA's weights one matrix at a time, from shards checked against HF's LFS SHA-256 at DNA_REVISION."""

    def __init__(self, folder, api=None, download=None, local=None):
        self.folder, self.local = Path(folder), local
        if local is None:
            from huggingface_hub import HfApi, hf_hub_download
            tok = token()
            api = api or HfApi(token=tok)
            download = download or (lambda **kw: hf_hub_download(token=tok, **kw))
        self.api, self.download = api, download
        self._lfs = None
        self._index = json.loads(self._file("model.safetensors.index.json", lfs=False).read_text())["weight_map"]
        self._checked = {}

    def _lfs_sha(self):
        if self._lfs is None:
            from huggingface_hub.hf_api import RepoFile
            self._lfs = {e.path: e.lfs.sha256 for e in self.api.list_repo_tree(DNA, repo_type="model", recursive=True,
                                                                             expand=True, revision=DNA_REVISION)
                         if isinstance(e, RepoFile) and e.lfs is not None}
        return self._lfs

    def _file(self, name, lfs=True):
        if self.local is not None:
            p = Path(self.local) / name
        else:
            p = Path(self.download(repo_id=DNA, filename=name, repo_type="model", revision=DNA_REVISION,
                                   local_dir=str(self.folder)))
        if lfs and self.api is not None:
            want = self._lfs_sha().get(name)
            if not want:
                raise SystemExit(f"binary_map: {DNA}@{DNA_REVISION[:12]} lists no LFS hash for {name}: refusing it")
            checked(p, want, f"DNA {name}")
        elif lfs:
            raise SystemExit(f"binary_map: no Hugging Face listing to check {name} against: refusing it (local DNA needs --w0-sha FILE)")
        return p

    def check_local(self, shas):
        """For --w0 DIR: {file: sha256} (e.g. from a listing saved where the network reached HF)."""
        self._lfs = dict(shas)
        self.api = True  # the checks in _file now run against SHAS

    def get(self, layer, organ):
        import torch
        from safetensors import safe_open
        key = f"model.layers.{layer}.{PART[organ]}.{organ}.weight"
        shard = self._index[key]
        if shard not in self._checked:
            self._checked[shard] = self._file(shard)
        with safe_open(str(self._checked[shard]), framework="pt") as f:
            return f.get_tensor(key).to(torch.float32).numpy()


# ------------------------------------------------------------------------------------------------------- the run
def _fmt(v):
    if isinstance(v, float):
        return "" if math.isnan(v) else f"{v:.6g}"
    return v


def audit(gen, adapters, dna, out, w0_layers=range(DNA_LAYERS), log=print):
    """Write OUT/g81_binary_map.csv (rows as they are made) and OUT/report.md. Returns the rows."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    table = out / f"{gen}_binary_map.csv"
    rows = []
    with open(table, "w", newline="") as fh:
        w = csv.DictWriter(fh, COLUMNS)
        w.writeheader()

        def put(r):
            rows.append(r)
            w.writerow({c: _fmt(r.get(c, "")) for c in COLUMNS})
            fh.flush()

        base_norm = {}
        if dna is not None:
            for layer in w0_layers:
                for organ in ORGANS:
                    w0 = dna.get(layer, organ)
                    put({"generation": gen, "adapter": "DNA", "view": "W0", "layer": layer, "organ": organ,
                         "source": f"{DNA}@{DNA_REVISION}", **site(w0, "exact")})
                    del w0
                log(f"W0 layer {layer} done")
        for name, info in adapters.items():
            ab = factors(info["safetensors"])
            ranks = {v["A"].shape[0] for v in ab.values()}
            if len(ranks) != 1:
                raise SystemExit(f"binary_map: {name} mixes ranks {sorted(ranks)}")
            rank = ranks.pop()
            alpha, alpha_from = alpha_of(info.get("gguf"), rank)
            common = {"generation": gen, "adapter": name, "rank": rank, "alpha": alpha, "scale": alpha / rank,
                      "source": f"{STORE}@{STORE_REVISION} ({alpha_from})", "source_sha256": info["sha256"]}
            for (layer, organ) in sorted(ab):
                a, b = ab[(layer, organ)]["A"], ab[(layer, organ)]["B"]
                for view, x in (("A", a), ("B", b)):
                    put({**common, "view": view, "layer": layer, "organ": organ, **site(x, "absmean")})
                dw, _ = delta(a, b, alpha)
                r = {**common, "view": "dW", "layer": layer, "organ": organ, **site(dw, "absmean")}
                if dna is not None:
                    w0 = dna.get(layer, organ)
                    r["rel_edit_norm"], r["sign_oppose_frac"] = edit_vs_dna(dw, w0)
                    del w0
                put(r)
                del dw
            log(f"{name} done ({len(ab)} sites, rank {rank}, alpha {alpha:g})")
    report(gen, rows, out / "report.md", w0=dna is not None)
    return rows


def report(gen, rows, path, w0=True):
    s = summary(rows)
    lines = [f"# {gen} binary map: report", "",
             f"Made by `scripts/binary_map.py` (spec: `docs/specs/J6-binary-map.md`). Adapters: `{STORE}` at `{STORE_REVISION}`, "
             f"each SHA-256-checked against `manifests/r1-files.json`. DNA: `{DNA}` at `{DNA_REVISION}`"
             + (", each shard checked against Hugging Face's LFS SHA-256." if w0 else " (not measured in this run: --no-w0)."),
             "", "Every row of the table is one full tensor (n = numel, nothing sampled). `W0` uses the exact stored states; "
             "`A`, `B` and `dW` use the AbsMean threshold γ = ½·mean(|X|). Site values below are n-weighted means.", "",
             "Pattern A: f₀ ≤ 0.18, P_sign ∈ [0.50, 0.70], Δcos_aff ≤ 0.04. Pattern B: f₀ ≥ 0.45, P_sign ≥ 0.80, Δcos_pure ≤ 0.05. "
             "Pattern C: not computed (the brief gives it no numeric rule). These are computed facts, not recommendations.", "",
             "| adapter | view | sites | f_-1 | f_0 | f_+1 | P_sign | P≥0.80 | cos_tern | cos_aff01 | cos_pure01 | Δcos_aff | Δcos_pure | rel_edit | oppose | A | B | C |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    order = {"W0": 0, "A": 1, "B": 2, "dW": 3}
    for (name, view), e in sorted(s.items(), key=lambda kv: (kv[0][0] != "DNA", kv[0][0], order[kv[0][1]])):
        p = patterns(e)
        g = lambda c: f"{e[c]:.4f}" if c in e else "—"  # noqa: E731
        lines.append(f"| {name} | {view} | {e['sites']} | {g('f_-1')} | {g('f_0')} | {g('f_+1')} | {g('psign_mean')} | "
                     f"{g('psign_frac_ge_080')} | {g('cos_tern')} | {g('cos_aff01')} | {g('cos_pure01')} | {g('dcos_aff')} | "
                     f"{g('dcos_pure')} | {g('rel_edit_norm')} | {g('sign_oppose_frac')} | {'yes' if p['A'] else 'no'} | "
                     f"{'yes' if p['B'] else 'no'} | n/a |")
    hits = [f"{n} {v}: {'+'.join(k for k in 'AB' if patterns(e)[k])}" for (n, v), e in sorted(s.items()) if patterns(e)["A"] or patterns(e)["B"]]
    lines += ["", "Pattern matches: " + ("; ".join(hits) if hits else "none") + ".", ""]
    Path(path).write_text("\n".join(lines))


def _layers(text):
    a, _, b = text.partition("-")
    return range(int(a), int(b or a) + 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cache", default=None, help="where downloads go (default OUT/files)")
    ap.add_argument("--adapters", default=None, help="a folder already holding the adapter files (still SHA-checked)")
    ap.add_argument("--w0", default=None, help="a folder already holding the DNA's shards; needs --w0-sha")
    ap.add_argument("--w0-sha", default=None, help="JSON {shard: sha256} saved from HF's listing at DNA_REVISION")
    ap.add_argument("--no-w0", action="store_true", help="adapters only: no W0 rows, no rel_edit_norm / sign_oppose_frac")
    ap.add_argument("--w0-layers", default=f"0-{DNA_LAYERS - 1}")
    o = ap.parse_args(argv)
    out = Path(o.out or ROOT / "runs" / "binary_map" / o.gen)
    cache = Path(o.cache or out / "files")
    adapters = fetch_adapters(o.gen, cache / "store", local=o.adapters)
    dna = None
    if not o.no_w0:
        if o.w0:
            if not o.w0_sha:
                raise SystemExit("binary_map: --w0 needs --w0-sha: no unchecked DNA is measured")
            dna = DNAWeights(cache / "dna", api=None, local=o.w0)
            dna.check_local(json.loads(Path(o.w0_sha).read_text()))
        else:
            dna = DNAWeights(cache / "dna")
    rows = audit(o.gen, adapters, dna, out, _layers(o.w0_layers))
    print(json.dumps({"table": str(out / f"{o.gen}_binary_map.csv"), "report": str(out / "report.md"), "rows": len(rows),
                      "adapters": sorted(adapters)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
