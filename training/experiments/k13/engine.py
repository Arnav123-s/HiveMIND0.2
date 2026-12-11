"""CPU port of the pinned Tiny/MuonBiVote path and switch-only interventions."""
import copy
import math
import random
import sys

from . import config as c
from . import data
from .resources import cpu_environment, pin_cpu

# Do this before importing either numerical library in any worker.
cpu_environment()
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from training.experiments import micro_lab as ml


def setup_cpu():
    pin_cpu()
    data.require(torch.version.cuda is None and getattr(torch.version, "hip", None) is None,
                 "K13 needs a CPU-only PyTorch build (install the CPU wheel)")
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_default_dtype(torch.float32)
    data.require(torch.get_num_threads() == torch.get_num_interop_threads() == 1,
                 "single-threaded Torch required")


def _numpy_rng():
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return (name, keys.tolist(), pos, has_gauss, cached)


def _set_numpy_rng(s):
    np.random.set_state((s[0], np.array(s[1], dtype=np.uint32), *s[2:]))


def _digest(state):
    # The pinned helper omits *top-level* python_rng; nesting includes it.
    return ml._state_digest({"complete_K13_state": state})


def _bits(s):
    a = np.asarray(s)
    data.require(np.all((a == 0) | (a == 1)), "nonbinary switch")
    return a.astype(np.uint8, copy=False)


def packed(mask):
    return np.packbits(np.asarray(mask, dtype=np.bool_).reshape(-1), bitorder="little").tobytes()


def unpack(raw, shape):
    n = math.prod(shape)
    data.require(len(raw) == (n+7)//8, "wrong packed-mask length")
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8), count=n,
                         bitorder="little").reshape(shape).view(np.bool_)


def lock_mask(bits, evidence, *, seed=0, rng=None, receipt=False):
    """Select floor(n/8) per bit group; sample a tied cutoff uniformly.

    A single Random(seed+55000) is passed across matrices in production.
    The raw seed argument is also useful for independently reproducible fixtures.
    """
    s = _bits(bits)
    e = np.asarray(evidence)
    data.require(s.shape == e.shape and np.issubdtype(e.dtype, np.integer) and
                 np.all((e >= -127) & (e <= 127)), "invalid integer evidence")
    score = ((2 * s.astype(np.int16) - 1) * e.astype(np.int16)).reshape(-1)
    data.require(score.dtype == np.int16, "support score must be signed int16")
    flat = s.reshape(-1)
    out = np.zeros(flat.shape, dtype=np.bool_)
    rng = random.Random(seed) if rng is None else rng
    groups = []
    for bit in (0, 1):
        idx = np.flatnonzero(flat == bit)  # ascending eligible indices
        k = len(idx) // 8
        if not k:
            groups.append({"bit": bit, "eligible": len(idx), "locked": 0, "threshold": None,
                           "threshold_candidates": 0, "tied_locked": 0, "randomized_locked": 0})
            continue
        scores = score[idx]
        threshold = int(np.partition(scores, len(scores)-k)[len(scores)-k])
        above = idx[scores > threshold]
        tied = idx[scores == threshold]
        remaining = k - len(above)
        data.require(0 < remaining <= len(tied), "invalid cutoff")
        chosen = (tied if remaining == len(tied) else
                  rng.sample(tied.tolist(), remaining))
        out[above] = True
        out[chosen] = True
        # Primary tied fraction counts selected threshold locations with a
        # duplicated threshold score. Also report the subset requiring a draw
        # (ties crossing the selection boundary).
        groups.append({"bit": bit, "eligible": len(idx), "locked": k, "threshold": threshold,
                       "threshold_candidates": len(tied),
                       "tied_locked": remaining if len(tied) > 1 else 0,
                       "randomized_locked": remaining if remaining < len(tied) else 0})
    m = out.reshape(s.shape)
    return (m, groups) if receipt else m


def sham_mask(bits, mask=None, *, seed=0, rng=None, counts=None):
    s = _bits(bits)
    flat = s.reshape(-1)
    if counts is None:
        if mask is None:
            counts = [int((flat == b).sum())//8 for b in (0, 1)]
        else:
            m = np.asarray(mask, dtype=np.bool_).reshape(-1)
            data.require(m.size == flat.size, "mask shape mismatch")
            counts = [int((m & (flat == b)).sum()) for b in (0, 1)]
    out = np.zeros(flat.shape, dtype=np.bool_)
    rng = random.Random(seed) if rng is None else rng
    for bit, n in zip((0, 1), counts):
        eligible = np.flatnonzero(flat == bit).tolist()
        data.require(0 <= n <= len(eligible), "invalid sham match count")
        out[rng.sample(eligible, n)] = True
    return out.reshape(s.shape)


class PackedPolicy:
    """The on-device state is only the packed masks and integer telemetry.

    The pinned commit_policy interprets 'rejected' as a destructive reset.
    A lock veto is a deferral: accepted=~mask, rejected=all-false.
    """
    def __init__(self, masks):
        self.masks = tuple(masks)
        self.stats = {}

    def __call__(self, trainer, planned):
        decisions = {}
        proposed = vetoed = temporary = 0
        for i, (_e, up, dn) in planned.items():
            mask = torch.from_numpy(unpack(self.masks[i], tuple(up.shape)))
            allowed = ~mask
            rejected = torch.zeros_like(allowed)
            crossing = up | dn
            proposed += int(crossing.sum())
            vetoed += int((crossing & mask).sum())
            temporary += mask.numel()*mask.element_size()
            decisions[i] = (allowed, rejected)
        self.stats = {"proposed": proposed, "vetoed": vetoed,
                      "committed": proposed-vetoed, "unpacked_payload_bytes": temporary,
                      "decision_tensor_bytes": 2*temporary}
        return decisions

    @property
    def bytes(self):
        return sum(len(m) for m in self.masks)


def build_policy(engine, arm, seed):
    data.require(arm in ("L", "H"), "mask only for L/H")
    rng = data.tape(seed, "lock" if arm == "L" else "sham")
    masks, layers, tied, randomized, total = [], [], 0, 0, 0
    for i, (state, evidence) in enumerate(zip(engine.bi.state, engine.bi.evid)):
        s = _bits(state)
        if arm == "L":
            m, groups = lock_mask(s, evidence.numpy(), rng=rng, receipt=True)
            tied += sum(g["tied_locked"] for g in groups)
            randomized += sum(g["randomized_locked"] for g in groups)
        else:
            m = sham_mask(s, rng=rng)
            groups = [{"bit": b, "eligible": int((s == b).sum()),
                       "locked": int((m & (s == b)).sum())} for b in (0, 1)]
        data.require(all(g["locked"] == g["eligible"]//8 for g in groups),
                     "per-matrix per-bit lock cardinality")
        total += int(m.sum())
        raw = packed(m)
        masks.append(raw)
        layers.append({"matrix": i, "shape": list(s.shape), "groups": groups,
                       "packed_bytes": len(raw), "sha256": data.sha(raw)})
    policy = PackedPolicy(masks)
    if engine.dim == c.DIM:
        data.require(policy.bytes == c.MASK_BYTES and len(policy.masks) == 12,
                     "registered mask storage mismatch")
    return policy, {"mask_sha256": data.sha(b"".join(masks)), "packed_bytes": policy.bytes,
                    "layers": layers, "locked_count": total,
                    "mask_python_allocation_bytes": sys.getsizeof(policy.masks)+sum(sys.getsizeof(m) for m in masks),
                    "tied_locked": tied if arm == "L" else None,
                    "tied_fraction": tied/total if arm == "L" and total else None,
                    "randomized_tied_locked": randomized if arm == "L" else None,
                    "randomized_tied_fraction": randomized/total if arm == "L" and total else None,
                    "score_dtype": "int16" if arm == "L" else None}


def prepare_mechanism(engine, arm, seed, timer, *, bank_path=None, bank_receipt=None):
    """The production timer begins BEFORE the A400 mechanism preparation."""
    policy, bank, receipt = None, None, {}
    with timer.measure("boundary_prepare"):
        if arm in ("L", "H"):
            policy, receipt = build_policy(engine, arm, seed)
        elif arm == "R":
            bank = data.Reservoir.from_frozen(seed, bank_path.read_bytes())
            data.require(bank.receipt()["raw_sha256"] == bank_receipt["raw_sha256"] and
                         bank.receipt()["draw_rng_sha256"] == bank_receipt["draw_rng_sha256"],
                         "frozen reservoir mismatch")
            receipt = bank.receipt()
        else:
            data.require(arm == "N", "unknown arm")
    return policy, bank, receipt


def as_windows(payload):
    data.require(len(payload) % c.WIDTH == 0, "invalid nine-byte payload")
    if not payload:
        return torch.empty((0, c.WIDTH), dtype=torch.long)
    return torch.frombuffer(bytearray(payload), dtype=torch.uint8).reshape(-1, c.WIDTH).long()


def _score_logits(logits, observed):
    l = torch.as_tensor(logits, device="cpu")
    y = torch.as_tensor(observed, dtype=torch.long, device="cpu")
    data.require(l.ndim == 2 and l.shape == (len(y), c.VOCAB), "score shape mismatch")
    # Use double for sums and precise equal-logit fixture boundaries.
    logp = F.log_softmax(l.double(), dim=-1)
    data.require(bool(torch.isfinite(logp).all()), "nonfinite scored log probability")
    pred = l.argmax(-1)  # Torch argmax takes the first/lowest index on a tie.
    nll = -logp.gather(1, y[:, None]).squeeze(1)
    return pred, pred == y, float(nll.sum())


def score(logits, observed):
    pred, ok, nll = _score_logits(logits, observed)
    data.require(len(pred) > 0, "empty score")
    return float(ok.double().mean()), nll/(len(pred)*math.log(2))


class Engine:
    """Thin CPU-only adapter; no rewrite of the training rule or scheduler."""
    def __init__(self, seed, *, dim=c.DIM):
        setup_cpu()
        self.seed, self.dim = seed, dim
        self.config = {"seed": seed, "dim": dim, "layers": c.LAYERS, "heads": c.HEADS,
                       "context": c.CONTEXT, "batch": c.BATCH, "total_steps": c.TOTAL_STEPS,
                       "gamma": .98, "tau": 64, "ortho": True, "flip_schedule": "sync"}
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.a_rng, self.b_rng = data.tape(seed, "A"), data.tape(seed, "B")
        self.model = ml.Tiny(d=dim, layers=c.LAYERS, heads=c.HEADS).cpu()
        self.bi = ml.BiVote(self.model, gamma=.98, tau=64, total_steps=c.TOTAL_STEPS,
                            seed=seed, ortho=True, flip_schedule="sync")
        data.require(len(self.bi.layers) == 12 and
                     sum(s.numel() for s in self.bi.state) == 36*dim*dim, "Tiny switches")
        data.require(self.model.tok.weight.device.type == "cpu", "non-CPU model")
        self.weight_keys = [name+".weight" for name, m in self.model.named_modules()
                            if isinstance(m, ml.QLinear)]

    def state(self):
        s = ml._cell_state(self.model, self.bi, self.b_rng, self.config, self.bi.step_n, [])
        s["a_rng"] = self.a_rng.getstate()
        s["numpy_rng"] = _numpy_rng()
        s["mode"] = self.model.training
        s["trainer_parameter_grads"] = [p.grad for p in self.bi.log_a+self.bi.beta+self.bi.alpha]
        return s

    def snapshot(self):
        return copy.deepcopy(self.state())

    def restore(self, state, *, clone=True):
        s = copy.deepcopy(state) if clone else state
        ml._restore_cell(s, self.model, self.bi, self.b_rng, self.config)
        self.a_rng.setstate(s["a_rng"])
        _set_numpy_rng(s["numpy_rng"])
        self.model.train(s["mode"])
        for p, g in zip(self.bi.log_a+self.bi.beta+self.bi.alpha, s["trainer_parameter_grads"]):
            p.grad = g
        self.bi.install()

    def digest(self):
        return _digest(self.state())

    def aux_digest(self):
        s = self.state()
        s["model"] = {k: v for k, v in s["model"].items() if k not in self.weight_keys}
        s["trainer"] = {k: v for k, v in s["trainer"].items() if k not in ("state", "_inst_bits")}
        return _digest(s)

    def next_batch(self, corpus, role):
        starts = data.draw_starts(self.a_rng if role == "A" else self.b_rng)
        return starts, corpus.batch(role, starts)

    def update(self, payload, *, policy=None):
        x = as_windows(payload)
        data.require(len(x) in (c.BATCH, c.BATCH+c.REPLAY_DRAW), "registered train batch width")
        self.model.train()
        # Pinned begin() zeros all model gradients (including QLinear) AND
        # every optimizer-owned parameter, including trainer alpha/beta.
        self.bi.begin()
        logits = self.model(x[:, :-1])
        data.require(logits.shape == (len(x), c.CONTEXT, c.VOCAB), "all-position logits")
        loss = F.cross_entropy(logits.reshape(-1, c.VOCAB), x[:, 1:].reshape(-1))
        data.require(bool(torch.isfinite(loss)), "nonfinite training CE")
        loss.backward()
        tick, previous = self.bi.step_n+1, self.bi.total_flip_count
        self.bi.finish(self.model, done=tick/c.TOTAL_STEPS, commit_policy=policy)
        data.require(self.bi.step_n == self.bi.t == tick, "optimizer/schedule clock mismatch")
        delta = self.bi.total_flip_count - previous
        stats = ({"proposed": delta, "vetoed": 0, "committed": delta,
                  "unpacked_payload_bytes": 0, "decision_tensor_bytes": 0} if policy is None else dict(policy.stats))
        data.require(stats["committed"] == delta and stats["proposed"] ==
                     stats["vetoed"]+delta, "commit telemetry mismatch")
        return {"step": tick, "loss": float(loss.detach()), "bpb": float(loss.detach())/math.log(2),
                "flips_total": self.bi.total_flip_count, "examples": len(x),
                "supervised_targets": len(x)*c.CONTEXT, **stats}

    @torch.no_grad()
    def evaluate(self, payload):
        x = as_windows(payload)
        previous_mode = self.model.training
        self.model.eval()
        preds, correct, nll = [], [], 0.
        try:
            for batch in x.split(c.BATCH):
                if not len(batch):
                    continue
                logits = self.model(batch[:, :-1])[:, -1]
                p, ok, n = _score_logits(logits, batch[:, -1])
                preds.extend(p.tolist())
                correct.extend(ok.tolist())
                nll += n
        finally:
            self.model.train(previous_mode)
        return {"correct": correct, "n": len(x), "num_correct": sum(correct),
                "top1": sum(correct)/len(x) if len(x) else None,
                "bpb": nll/(len(x)*math.log(2)) if len(x) else None,
                "prediction_sha256": data.sha(bytes(preds)), "log_probabilities_finite": True}

    def switch_arrays(self):
        return [_bits(s).copy() for s in self.bi.state]

    def allocation_receipt(self):
        tensors, seen = {}, set()
        logical = physical = 0

        def visit(value):
            nonlocal logical, physical
            if isinstance(value, torch.Tensor):
                dtype = str(value.dtype)
                r = tensors.setdefault(dtype, {"tensors": 0, "logical_bytes": 0,
                                               "unique_storage_bytes": 0})
                n = value.numel()*value.element_size()
                r["tensors"] += 1
                r["logical_bytes"] += n
                logical += n
                storage = value.untyped_storage()
                key = (str(value.device), storage.data_ptr(), storage.nbytes())
                if key not in seen:
                    seen.add(key)
                    r["unique_storage_bytes"] += storage.nbytes()
                    physical += storage.nbytes()
            elif isinstance(value, dict):
                for v in value.values():
                    visit(v)
            elif isinstance(value, (tuple, list)):
                for v in value:
                    visit(v)
        visit(self.state())
        visit(list(self.model.buffers()))
        # Logical count includes aliases, unique count de-duplicates storage;
        # whole-process memory.peak separately sees native/workspace allocations.
        return {"dtypes": tensors, "logical_bytes_with_aliases": logical,
                "unique_tensor_storage_bytes": physical,
                "switch_dtype": str(self.bi.state[0].dtype),
                "evidence_dtype": str(self.bi.evid[0].dtype),
                "installed_weight_dtype": str(self.bi.layers[0].weight.dtype),
                "switch_count": sum(x.numel() for x in self.bi.state),
                "model_parameters": sum(p.numel() for p in self.model.parameters())}


def probe(engine, corpus, roles=("A", "B")):
    before = engine.digest()
    out = {r: engine.evaluate(corpus.panel(r)) for r in roles}
    data.require(engine.digest() == before, "ordinary probe mutated full state/RNG")
    return out


def summarize_panel(panel):
    return {k: v for k, v in panel.items() if k != "correct"}


def acquired_ids(init, a384, a400):
    data.require(len(init) == len(a384) == len(a400), "cohort length mismatch")
    return [i for i, (x, y, z) in enumerate(zip(init, a384, a400)) if not x and y and z]


def correct_on_ids(correct, ids):
    return [int(correct[i]) for i in ids]


def natural_losses(cohort, ordinary_correct):
    return [i for i in cohort if not ordinary_correct[i]]


def retention(cohort, correct):
    n = len(cohort)
    k = sum(correct_on_ids(correct, cohort))
    return {"correct": k, "n": n, "retention": k/n if n else None}


def directions(old, new):
    old, new = _bits(old), _bits(new)
    return [int(((old == 0) & (new == 1)).sum()), int(((old == 1) & (new == 0)).sum())]


def installed_sha(arrays):
    return data.sha(b"".join(packed(a) for a in arrays))


@torch.no_grad()
def install_switches(engine, arrays):
    data.require(len(arrays) == len(engine.bi.state), "switch install matrix count")
    for i, (s, a) in enumerate(zip(engine.bi.state, arrays)):
        a = _bits(a)
        data.require(a.shape == tuple(s.shape), "switch install shape")
        engine.bi.state[i] = torch.from_numpy(a.copy()).to(dtype=s.dtype)
    engine.bi.install()  # Refresh _inst_bits AND effective weights with N's alpha/beta.
    for i, (m, s) in enumerate(zip(engine.bi.layers, engine.bi.state)):
        data.require(torch.equal(engine.bi._inst_bits[i], s) and
                     torch.equal(m.weight, engine.bi._alpha(i)[:, None]*s + engine.bi.beta[i][:, None]),
                     "stale cache or wrong hybrid effective weight")


def diagnostic_sham(old, target, seed, horizon):
    rng = random.Random(seed + c.RNG_OFFSETS["diagnostic"] + horizon)
    out = []
    for n, a in zip(old, target):
        counts = directions(n, a)
        mask = sham_mask(n, rng=rng, counts=counts)
        edited = _bits(n).copy()
        edited[mask] ^= 1
        data.require(directions(n, edited) == counts and int(edited.sum()) == int(a.sum()),
                     "diagnostic sham not direction/density matched")
        out.append(edited)
    return out


def diagnostic_pair(engine, a_bits, corpus, loss_ids, horizon, *, include_tensors=False):
    """Two disposable exact N(h) forks; only switch arrays are edited."""
    before = engine.digest()
    aux = engine.aux_digest()
    original = engine.snapshot()
    n_bits = engine.switch_arrays()
    true_bits = [_bits(a).copy() for a in a_bits]
    sham_bits = diagnostic_sham(n_bits, true_bits, engine.seed, horizon)
    loss_payload = corpus.panel("A", loss_ids)
    result = {"horizon": horizon, "loss_ids": list(loss_ids), "losses": len(loss_ids),
              "N_full_state": before, "N_aux_digest": aux,
              "N_switch_sha256": installed_sha(n_bits), "A_switch_sha256": installed_sha(true_bits),
              "directions": [directions(n, a) for n, a in zip(n_bits, true_bits)],
              "N_ones": [int(n.sum()) for n in n_bits],
              "A_ones": [int(a.sum()) for a in true_bits]}
    for kind, target in (("true", true_bits), ("sham", sham_bits)):
        clone = Engine(engine.seed, dim=engine.dim)
        clone.restore(original)
        data.require(clone.digest() == before, "diagnostic fork mismatch")
        install_switches(clone, target)
        edited = clone.switch_arrays()
        edited_aux = clone.aux_digest()
        data.require(edited_aux == aux, "hybrid changed nonswitch state")
        data.require(all(np.array_equal(a, b) for a, b in zip(edited, target)),
                     "hybrid switch install mismatch")
        data.require([directions(n, h) for n, h in zip(n_bits, edited)] == result["directions"] and
                     [int(h.sum()) for h in edited] == result["A_ones"], "hybrid match failed")
        edited_state = clone.digest()
        scored = clone.evaluate(loss_payload)
        data.require(clone.digest() == edited_state, "hybrid evaluation changed state/RNG")
        result[kind] = {"switch_sha256": installed_sha(edited), "aux_digest": edited_aux,
                        "edited_state_digest": edited_state, "correct": scored["num_correct"],
                        "n": scored["n"], "recovery": scored["top1"],
                        "correctness_bits": packed(scored["correct"]).hex(),
                        "directions": [directions(n,h) for n,h in zip(n_bits,edited)],
                        "final_ones": [int(h.sum()) for h in edited],
                        "bpb": scored["bpb"], "prediction_sha256": scored["prediction_sha256"],
                        "log_probabilities_finite": scored["log_probabilities_finite"]}
        if include_tensors:
            result[kind]["bits"] = edited
            result[kind]["weight"] = clone.bi.layers[0].weight.detach().numpy().copy()
        del clone
    # Constructors temporarily seed globals, but restore() restored the exact N
    # RNG state; evaluator and edits leave it untouched.
    after = engine.digest()
    data.require(after == before, "diagnostic mutated source training state/RNG")
    result["N_full_state_after"] = after
    if include_tensors:
        result["N_bits"], result["A_bits"] = n_bits, true_bits
        result["alpha"] = engine.bi._alpha(0).detach().numpy().copy()[:, None]
        result["beta"] = engine.bi.beta[0].detach().numpy().copy()[:, None]
    return result


def forced_crossing():
    """Drive the real pinned finish() with two planted +80 nominations."""
    from unittest.mock import patch

    class Pair(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = ml.QLinear(2, 1)

        def qlinears(self):
            return [self.q]

    m = Pair()
    tr = ml.BiVote(m, gamma=.98, tau=64, ortho=True, total_steps=c.TOTAL_STEPS, seed=101)
    tr.state[0].zero_()
    tr.evid[0].zero_()
    tr.install()
    tr.begin()
    m.q.weight.grad = torch.ones_like(m.q.weight)
    policy = PackedPolicy([packed([[True, False]])])
    with patch.object(tr, "_vote_evidence", return_value=torch.tensor([[80, 80]], dtype=torch.int16)):
        tr.finish(m, done=1/c.TOTAL_STEPS, commit_policy=policy)
    return {"after_bits": tr.state[0].int().flatten().tolist(),
            "after_evidence": tr.evid[0].flatten().tolist(),
            **policy.stats, "governor": tr.eta_mult[0], "actual_flips": tr.total_flip_count}


def toy_receipt(seed=101):
    """Exercise the live loader, tapes, optimizer, policy, installer and probe.

    Only the Tiny dimension is small in this fixture; the full-run entry point
    has no dimension or step-count override.
    """
    corpus = data.verified_data()
    data.verify_reference()
    engine = Engine(seed, dim=8)
    starts, raw = engine.next_batch(corpus, "A")
    bank = data.Reservoir(seed, capacity=16, trace_ids=True)
    observed = list(range(c.BATCH))
    bank.add(raw, observed)
    bank.freeze(c.BATCH)
    engine.update(raw)
    snapshot, boundary = engine.snapshot(), engine.digest()
    forks, b_hashes, ordinary_digest = [], [], None
    replay_ids = replay_shape = None
    for arm in c.ARMS:
        clone = Engine(seed, dim=8)
        clone.restore(snapshot)
        forks.append(clone.digest())
        b_starts, ordinary = clone.next_batch(corpus, "B")
        b_hashes.append(data.sha(ordinary))
        policy, payload = None, ordinary
        if arm in ("L", "H"):
            policy, _ = build_policy(clone, arm, seed)
        if arm == "R":
            extra, slots, replay_ids = bank.draw()
            payload += extra
            replay_shape = tuple(as_windows(payload).shape)
        step = clone.update(payload, policy=policy)
        data.require(step["step"] == 2 and step["examples"] == (68 if arm == "R" else 64),
                     "toy optimizer clocks")
        if arm == "N":
            ordinary_digest = clone.digest()
        del clone

    clone = Engine(seed, dim=8)
    clone.restore(snapshot)
    _, ordinary = clone.next_batch(corpus, "B")
    empty = PackedPolicy([packed(np.zeros(tuple(s.shape), dtype=bool)) for s in clone.bi.state])
    clone.update(ordinary, policy=empty)
    empty_digest = clone.digest()

    # A distinct fixture for the disposable edits: at least eight eligible
    # indices in both groups of every matrix and one true change each way.
    n_bits = [np.arange(s.numel(), dtype=np.uint8).reshape(tuple(s.shape)) % 2
              for s in clone.bi.state]
    install_switches(clone, n_bits)
    a_bits = [s.copy() for s in n_bits]
    for s in a_bits:
        s.reshape(-1)[:2] ^= 1
    loss_ids = natural_losses([0, 1, 2, 3], [1, 0, 1, 0])
    hybrids = diagnostic_pair(clone, a_bits, corpus, loss_ids, 3, include_tensors=True)
    crossing = forced_crossing()
    return {
        "empty_mask_digest": empty_digest, "ordinary_digest": ordinary_digest,
        "fork_digests": forks, "boundary_digest": boundary, "ordinary_B_hashes": b_hashes,
        "observed_A_ids": observed, "replay_occurrence_ids": replay_ids,
        "replay_batch_shape": replay_shape, **crossing,
        "N_bits": hybrids["N_bits"], "true_bits": hybrids["true"]["bits"],
        "sham_bits": hybrids["sham"]["bits"], "A_bits": hybrids["A_bits"],
        "hybrid_aux_digests": [hybrids[k]["aux_digest"] for k in ("true", "sham")],
        "N_aux_digest": hybrids["N_aux_digest"],
        "hybrid_weight": hybrids["true"]["weight"], "alpha": hybrids["alpha"], "beta": hybrids["beta"],
        "state_before_probes": hybrids["N_full_state"], "state_after_probes": hybrids["N_full_state_after"],
        "loss_ids": loss_ids, "hybrid_correct_on_loss_ids": correct_on_ids([0, 1, 0, 0], loss_ids),
        "scored_hybrid_log_probabilities_finite": all(hybrids[k]["log_probabilities_finite"]
                                                       for k in ("true", "sham")),
    }
