"""Pilot-only O4 intervention diagnostics on genuine committed-state parents.

The census is separate. This module never trains the source trajectory. It
opens recorded native checkpoints, creates isolated native forks, and measures
pilot attribution, chance, collateral and replay costs. Its cutoff is explicit:
unmeasured singles or random assignments are never called negative evidence.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import random
import time
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from training.experiments import micro_lab as lab


@dataclass
class Timings:
    seconds: Counter = field(default_factory=Counter)
    calls: Counter = field(default_factory=Counter)
    io_bytes: int = 0

    @contextmanager
    def time(self, key):
        t = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[key] += time.perf_counter() - t
            self.calls[key] += 1

    def report(self):
        return {"seconds": dict(self.seconds), "calls": dict(self.calls),
                "io_read_bytes": self.io_bytes}


def stable_rng(seed, event_id, arm):
    """No use of trainer RNG or outcomes to set candidate/randomization order."""
    material = json.dumps([seed, str(event_id), arm], separators=(",", ":"))
    return random.Random(int.from_bytes(sha256(material.encode()).digest(), "big"))


def canonical_support(raw):
    """Sorted unique (layer,row,col,absolute post-bit) coordinates."""
    out = []
    for item in raw:
        if isinstance(item, dict):
            value = next(item[k] for k in ("value", "post", "post_value", "committed_to", "v")
                         if k in item)
            item = (item["layer"], item["row"], item["col"], value)
        if len(item) != 4 or not all(type(x) is int for x in item):
            raise ValueError("support must contain integer (layer,row,col,value)")
        layer, row, col, value = item
        if min(layer, row, col) < 0 or value not in (0, 1):
            raise ValueError("invalid correction address/value")
        out.append((layer, row, col, value))
    out.sort()
    if len({x[:3] for x in out}) != len(out):
        raise ValueError("duplicate correction support address")
    return out


def panel_predictions(model, panel, *, target_index=None):
    """Native greedy no-padding grouped inference, retaining each case output.

    When an index is provided, evaluate its *entire native length group* with
    identical shape/order to the full panel, not a singleton approximation.
    """
    groups = defaultdict(list)
    for i, (p, _) in enumerate(panel):
        groups[len(p)].append(i)
    if target_index is not None:
        if not 0 <= target_index < len(panel):
            raise IndexError("target outside registered panel")
        length = len(panel[target_index][0])
        groups = {length: groups[length]}
    predictions = [None] * len(panel)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for ids in groups.values():
                cur = torch.tensor([lab.enc(panel[i][0] + "=") for i in ids])
                out = [[] for _ in ids]
                done = [False] * len(ids)
                for _ in range(14):
                    nxt = model(cur)[:, -1].argmax(-1)
                    for j in range(len(ids)):
                        if not done[j]:
                            token = int(nxt[j])
                            if token == lab.NL:
                                done[j] = True
                            else:
                                out[j].append(token)
                    if all(done):
                        break
                    cur = torch.cat([cur, nxt[:, None]], 1)
                for i, tokens in zip(ids, out):
                    predictions[i] = bytes(tokens).decode("ascii", "replace")
    finally:
        model.train(was_training)
    return predictions


def correctness(predictions, panel):
    return [None if p is None else p == y for p, (_, y) in zip(predictions, panel)]


def complete_digest(state):
    # Checkpoint equality for a replay must include process Python RNG too.
    return lab._state_digest({"complete": state})


def switch_digest(state):
    return lab._state_digest({"switches": state["trainer"]["state"]})


def read_checkpoint(path, timings):
    with timings.time("io_read"):
        raw = Path(path).read_bytes()
    timings.io_bytes += len(raw)
    with timings.time("deserialize"):
        state = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    return state, {"path": str(path), "bytes": len(raw),
                   "sha256": sha256(raw).hexdigest(),
                   "canonical_sha256": lab._state_digest(state),
                   "complete_sha256": complete_digest(state),
                   "switch_sha256": switch_digest(state),
                   "step": state["step"]}


class NativeFork:
    """A certified CPU BiVote fork whose parent checkpoint is not mutated."""
    def __init__(self, state, gamma, timings):
        self.timer = timings
        self.gamma = gamma
        with timings.time("fork"):
            source = deepcopy(state)
            cfg = source["config"]
            if (cfg["trainer"], cfg["dim"], cfg["bs"], cfg["steps"], cfg["tau"],
                cfg.get("flip_schedule", "sync")) != ("bin-muonbivote", 64, 256, 2000, 64, "sync"):
                raise ValueError("unsupported certification config")
            if gamma != .98:
                raise ValueError("expected externally pinned gamma=.98")
            if "gamma" in cfg and cfg["gamma"] != gamma:
                raise ValueError("checkpoint gamma mismatch")
            for key in ("margin_gate", "stagger", "servo", "kawasaki", "alpha_beta_adamw",
                        "lowbit_dw", "row_gate", "ternary_dw", "b_filter"):
                if cfg.get(key):
                    raise ValueError("unexpected active feature: " + key)
            if cfg.get("counter_bits", 8) != 8 or cfg.get("freeze_from") is not None:
                raise ValueError("unexpected frozen/quantized trainer")
            self.config = cfg
            self.step = source["step"]
            self.history = source["history"]
            self.task = cfg["task"]
            self.model = lab.Tiny(d=cfg["dim"])
            kwargs = {"seed": cfg["seed"]} if cfg.get("seed") is not None else {}
            self.tr = lab.BiVote(self.model, gamma=gamma, tau=cfg["tau"], total_steps=cfg["steps"],
                                 ortho=True, flip_schedule="sync",
                                 flip_telemetry_window=cfg.get("flip_telemetry_window"), **kwargs)
            self.data_rng = random.Random()
            lab._restore_cell(source, self.model, self.tr, self.data_rng, cfg)
            self.derived_model_keys = {name + ".weight" for name, m in self.model.named_modules()
                                       if any(m is x for x in self.tr.layers)}
        with timings.time("state_validation"):
            if self.digest() != lab._state_digest(state):
                raise AssertionError("native fork digest mismatch")
            if self.tr.step_n != self.step:
                raise AssertionError("commit index mismatch")
            self.verify_install()

    def snapshot(self):
        return lab._cell_state(self.model, self.tr, self.data_rng, self.config, self.step, self.history)

    def digest(self):
        return lab._state_digest(self.snapshot())

    def protected_digest(self):
        # Installed QLinear weights and _inst_bits are derived state: they
        # MUST follow the written switches. All other fields remain fixed.
        s = self.snapshot()
        s["model"] = {k: v for k, v in s["model"].items() if k not in self.derived_model_keys}
        s["trainer"] = {k: v for k, v in s["trainer"].items() if k not in ("state", "_inst_bits")}
        # The native helper omits its top-level process Python RNG. Nest this
        # object to include it in protected-state equality for the write audit.
        return lab._state_digest({"protected": s})

    def verify_install(self):
        for i, m in enumerate(self.tr.layers):
            bits = self.tr.state[i]
            if not torch.equal(self.tr._inst_bits[i], bits):
                raise AssertionError("installed switch view differs")
            if not torch.equal(m.weight.detach(), self.tr._alpha(i)[:, None] * bits + self.tr.beta[i][:, None]):
                raise AssertionError("native effective weight readback differs")

    def read_bits(self, addresses):
        return [int(self.tr.state[layer][row, col]) for layer, row, col, *_ in addresses]

    def bits_copy(self):
        return [x.clone() for x in self.tr.state]

    def install(self):
        with self.timer.time("install"):
            self.tr.install()

    def write(self, addresses, values, *, verify_full=True):
        if len(addresses) != len(values):
            raise ValueError("write shape mismatch")
        before = self.bits_copy() if verify_full else None
        changed = sum(a != b for a, b in zip(self.read_bits(addresses), values))
        with self.timer.time("write"):
            by_layer = defaultdict(list)
            for (layer, row, col, *_), v in zip(addresses, values):
                by_layer[layer].append((row, col, v))
            with torch.no_grad():
                for layer, entries in by_layer.items():
                    rows, cols, vv = zip(*entries)
                    x = self.tr.state[layer]
                    x[list(rows), list(cols)] = torch.tensor(vv, dtype=x.dtype)
        self.install()
        with self.timer.time("readback"):
            if self.read_bits(addresses) != list(values):
                raise AssertionError("switch write readback failed")
            # This validates derived installed weights for all 12 tensors.
            self.verify_install()
            if before is not None:
                expected = before
                for (layer, row, col, *_), v in zip(addresses, values):
                    expected[layer][row, col] = v
                if not all(torch.equal(x, y) for x, y in zip(expected, self.tr.state)):
                    raise AssertionError("outside-support switches changed")
        return changed

    def evaluate(self, panel, target=None):
        key = "inference_full_panel" if target is None else "inference_native_length_group"
        with self.timer.time(key):
            pred = panel_predictions(self.model, panel, target_index=target)
        return correctness(pred, panel), pred

    def next_update(self):
        # One *ordinary* native commit, using checkpoint-resident data RNG,
        # private vote RNG, schedule horizon and existing optimizer.
        with self.timer.time("next_batch"):
            x, y = lab.make_batch(self.task, self.data_rng, self.config["bs"])
            batch = lab._state_digest({"x": x, "y": y})
        rng_before = lab._state_digest({"vote": self.tr.rng.get_state(), "torch": torch.get_rng_state()})
        with self.timer.time("native_next_update"):
            self.tr.begin()
            loss = F.cross_entropy(self.model(x).reshape(-1, lab.VOCAB), y.reshape(-1))
            loss.backward()
            self.step += 1
            self.tr.finish(self.model, done=self.step / self.config["steps"])
        with self.timer.time("readback"):
            self.verify_install()
        snapshot = self.snapshot()
        return {"step": self.step, "batch_sha256": batch, "rng_before_sha256": rng_before,
                "loss": float(loss.detach()), "state_sha256": lab._state_digest(snapshot),
                "complete_sha256": complete_digest(snapshot),
                "switch_sha256": switch_digest(snapshot)}


def _target(fork, panel, target):
    hits, preds = fork.evaluate(panel, target)
    return bool(hits[target]), preds[target]


def _outside_drift(birth_state, loss_state, support):
    # Exact whole-state switch drift excluding original correction support.
    masks = [a != b for a, b in zip(birth_state["trainer"]["state"],
                                     loss_state["trainer"]["state"])]
    for l, r, c, _ in support:
        masks[l][r, c] = False
    return sum(int(x.sum()) for x in masks)


def birth_attribution(birth, panel, target, support, gamma, timing, deadline, max_singles):
    """A if a witnessed single is necessary; B/C only with exhaustive singles."""
    fork = NativeFork(birth, gamma, timing)
    baseline, baseline_prediction = _target(fork, panel, target)
    if not baseline:
        raise AssertionError("registered post-fix birth target isn't correct")
    V = [x[3] for x in support]
    if fork.read_bits(support) != V:
        raise AssertionError("birth committed support doesn't match recorded values")
    before, protected = fork.digest(), fork.protected_digest()
    if fork.write(support, [1-v for v in V]) != len(V):
        raise AssertionError("joint reversal didn't toggle complete support")
    joint_ok, joint_prediction = _target(fork, panel, target)
    fork.write(support, V)
    if fork.digest() != before:
        raise AssertionError("joint reversal reset didn't restore native birth state")
    witness = None
    singles_tested = 0
    for addr in support:  # precommitted sorted address order; stop on proof of A
        if time.perf_counter() >= deadline or (max_singles is not None and singles_tested >= max_singles):
            break
        v = addr[3]
        if fork.write([addr], [1-v]) != 1:
            raise AssertionError("single reversal did not toggle")
        ok, prediction = _target(fork, panel, target)
        fork.write([addr], [v])
        singles_tested += 1
        if not ok:
            witness = {"address": addr[:3], "prediction": prediction}
            break
    if fork.digest() != before or fork.protected_digest() != protected:
        raise AssertionError("attribution disturbed native birth parent")
    complete = singles_tested == len(support)
    klass = "A" if witness else ("C" if joint_ok else "B") if complete else "UNRESOLVED"
    return {"class": klass, "joint_breaks": not joint_ok, "joint_preserves_target": bool(joint_ok),
            "single_break_witnessed": witness is not None,
            "no_single_break_proven": bool(complete and witness is None),
            "birth_prediction": baseline_prediction,
            "joint_prediction": joint_prediction, "single_witness": witness,
            "singles_tested": singles_tested, "singles_total": len(support),
            "exhaustive_singles": complete, "empty_support": not support,
            "nonmonotone_A_with_joint_preserved": bool(witness and joint_ok),
            "ceiling_target_correct": baseline,
            "native_birth_sha256": before}


def matched_sham(state, support, reverted, event_id, random_seed):
    """Match per-tensor 0→1 and 1→0 counts, outside full support S."""
    all_bits = state["trainer"]["state"]
    S = set(x[:3] for x in support)
    needed = Counter((l, 1-v) for l, r, c, v in reverted)  # starting polarity
    chosen = []
    capacities = []
    for layer, mat in enumerate(all_bits):
        nr, nc = mat.shape
        # A separate case/layer-keyed permutation is fixed before evaluating
        # any behavior. Layers with zero requested writes need no shuffle.
        order = list(range(nr * nc))
        if needed[layer, 0] or needed[layer, 1]:
            stable_rng(random_seed, event_id, f"sham-permute-addresses/{layer}").shuffle(order)
        avail = [[], []]
        flat = mat.reshape(-1).tolist()
        for idx in order:
            row, col = divmod(idx, nc)
            if (layer, row, col) not in S:
                avail[int(flat[idx])].append((layer, row, col))
        for v in (0, 1):
            k = needed[layer, v]
            capacities.append({"layer": layer, "start_bit": v, "required": k,
                               "available": len(avail[v])})
            if len(avail[v]) < k:
                return None, capacities
            chosen.extend((*addr, 1-v) for addr in avail[v][:k])
    return sorted(chosen), capacities


def paired_damage(reference, arm, target):
    if len(reference) != len(arm) or any(x is None for x in reference + arm):
        raise AssertionError("incomplete panel comparison")
    hurt = [i for i, (a, b) in enumerate(zip(reference, arm)) if a and not b]
    help_ = [i for i, (a, b) in enumerate(zip(reference, arm)) if not a and b]
    return {"correct_to_wrong": len(hurt), "wrong_to_correct": len(help_),
            "collateral_correct_to_wrong": len([i for i in hurt if i != target]),
            "collateral_wrong_to_correct": len([i for i in help_ if i != target]),
            "hurt_panel_ids": hurt, "help_panel_ids": help_,
            "net_correct_change": len(help_) - len(hurt)}


def run_loss_arm(state, panel, target, writes, gamma, timing, *, install_only=False):
    fork = NativeFork(state, gamma, timing)
    before = fork.protected_digest()
    r = 0
    if writes is not None:
        r = fork.write(writes, [x[3] for x in writes])
    elif install_only:
        fork.install()
        fork.verify_install()
    if fork.protected_digest() != before:
        raise AssertionError("loss arm changed protected non-switch state")
    before_train_sha = fork.digest()
    hits, preds = fork.evaluate(panel)
    after_eval_sha = fork.digest()
    if before_train_sha != after_eval_sha:
        raise AssertionError("evaluation mutated continuation state")
    continuation = None
    next_hits = next_preds = None
    if fork.step < fork.config["steps"]:
        continuation = fork.next_update()
        next_hits, next_preds = fork.evaluate(panel)
    return {"changed_bits": r, "state_at_immediate_sha256": before_train_sha,
            "immediate_correct": hits[target], "immediate_prediction": preds[target],
            "panel_immediate": hits, "after_one_correct": None if next_hits is None else next_hits[target],
            "after_one_prediction": None if next_preds is None else next_preds[target],
            "panel_after_one": next_hits, "continuation": continuation}


def _wilson(hits, n):
    if n == 0:
        return None
    z = 1.959963984540054
    p = hits / n
    denom = 1 + z*z/n
    center = (p + z*z/(2*n))/denom
    span = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/denom
    return [max(0., center-span), min(1., center+span)]


def chance(state, panel, target, reverted, gamma, timing, deadline, event_id, random_seed,
           exact_r_max=6, draws=32):
    """Enumerate all mismatched-support assignments or draw IID uniform masks.

    On the r positions the two choices are their loss-parent value and V.
    Other S positions already equal V. Endpoint probes are not counted as
    extra samples in the Monte Carlo estimate. No behavioral independence
    between correction events is asserted.
    """
    fork = NativeFork(state, gamma, timing)
    r = len(reverted)
    before, protected = fork.digest(), fork.protected_digest()
    initial = fork.read_bits(reverted)
    final = [x[3] for x in reverted]
    if any(x==y for x,y in zip(initial, final)):
        raise AssertionError("chance domain includes nonreverted positions")
    cap = 1 << r
    exact = r <= exact_r_max
    rng = stable_rng(random_seed, event_id, "chance-iid-mask")
    assignment_iter = range(cap) if exact else [rng.getrandbits(r) for _ in range(draws)]
    outcomes = []
    def probe(mask):
        values = [final[i] if (mask >> i) & 1 else initial[i] for i in range(r)]
        fork.write(reverted, values, verify_full=False)
        ok, pred = _target(fork, panel, target)
        return ok, pred
    with timing.time("chance_enumeration_or_mc"):
        endpoints = {}
        for mask in sorted({0, cap-1}):
            ok,pred = probe(mask)
            endpoints[str(mask)] = {"recovered": ok, "prediction": pred}
        for mask in assignment_iter:
            if time.perf_counter() >= deadline:
                break
            if str(mask) in endpoints:  # deterministic result already measured
                row = endpoints[str(mask)]
                ok,pred = row["recovered"],row["prediction"]
            else:
                ok,pred = probe(mask)
            outcomes.append({"mask": str(mask), "recovered": bool(ok), "prediction": pred})
        fork.write(reverted, initial)
    if fork.digest() != before or fork.protected_digest() != protected:
        raise AssertionError("chance assignment sweep disturbed native parent")
    n = len(outcomes)
    hits = sum(x["recovered"] for x in outcomes)
    complete = n == (cap if exact else draws)
    # A zero in a partially sampled or purely Monte Carlo table proves
    # nothing about all assignments; report uncertainty, not impossibility.
    return {"r": r, "method": "exact" if exact else "iid_uniform_mc",
            "assignment_space": str(cap), "planned": cap if exact else draws,
            "tested": n, "hits": hits, "complete": complete,
            "q_exact": hits / cap if exact and complete else None,
            "q_mc": hits / n if not exact and n else None,
            "mc_wilson_95": _wilson(hits, n) if not exact else None,
            "zero_mc_one_sided_95_upper": (1 - .05**(1/n)) if not exact and n and hits==0 else None,
            "proven_zero": bool(exact and complete and hits==0),
            "endpoints": endpoints, "assignments": outcomes,
            "rng": "sha256(pilot_seed,event_id,chance-iid-mask)"}


def run_event(event, panel, *, gamma=.98, diagnostic_seed=0, heavy=True, supplement=False,
              deadline=math.inf, max_singles=None, exact_r_max=6, mc_draws=32):
    timing = Timings()
    t = time.perf_counter()
    target = event["target_index"]
    support = canonical_support(event["support"])
    birth, birth_meta = read_checkpoint(event["birth_checkpoint"], timing)
    loss, loss_meta = read_checkpoint(event["loss_checkpoint"], timing)
    if birth["step"] != event["fix_step"] or loss["step"] != event["loss_step"]:
        raise AssertionError("checkpoint event-step mismatch")
    if birth["config"] != loss["config"] or loss["step"] <= birth["step"]:
        raise AssertionError("birth/loss lineage mismatch")
    actual = loss["trainer"]["state"]
    reverted = [a for a in support if int(actual[a[0]][a[1], a[2]]) != a[3]]
    if event.get("m", len(support)) != len(support) or event.get("r", len(reverted)) != len(reverted):
        raise AssertionError("event support/reversion counts disagree with native snapshots")
    deep = heavy or supplement
    if supplement and not reverted:
        raise AssertionError("positive-r supplement is an identity event")
    if deep and not event.get("next_checkpoint"):
        raise AssertionError("deep diagnostic lacks recorded next parent")
    result = {"id": event["id"], "seed": event["seed"], "task": event["task"],
              "target_index": target, "fix_step": birth["step"], "loss_step": loss["step"],
              "age": loss["step"]-birth["step"], "m": len(support), "r": len(reverted),
              "r_over_m": len(reverted)/len(support) if support else None,
              "offsupport_switch_drift": _outside_drift(birth, loss, support),
              "birth": birth_meta, "loss": loss_meta, "heavy_selected": heavy,
              "positive_r_supplement_selected": supplement}
    t_attr = time.perf_counter()
    if t_attr < deadline:
        result["attribution"] = birth_attribution(birth, panel, target, support, gamma, timing, deadline, max_singles)
    else:
        result["attribution"] = {"class": "UNRESOLVED", "reason": "diagnostic_time_cap"}
    result["attribution_seconds"] = time.perf_counter()-t_attr
    # Verify the factual behavior at L even outside the expensive subset.
    if time.perf_counter() < deadline:
        factual = NativeFork(loss, gamma, timing)
        ok, pred = _target(factual, panel, target)
        if ok:
            raise AssertionError("registered natural loss parent isn't wrong")
        result["factual_loss_prediction"] = pred
        result["loss_verified"] = True
        if not reverted and not deep:
            # Explicit no-op overwrite/install on each non-heavy identity
            # event; this is exhaustive on its one possible assignment.
            state_before, protected_before = factual.digest(), factual.protected_digest()
            assert factual.write(support, [x[3] for x in support]) == 0
            post_ok, post_pred = _target(factual, panel, target)
            if post_ok or post_pred != pred or factual.digest()!=state_before or factual.protected_digest()!=protected_before:
                raise AssertionError("identity event was not a deterministic no-op")
            result["chance"] = {"r": 0, "method": "exact_identity", "assignment_space": "1",
                                "planned": 1, "tested": 1, "hits": 0, "complete": True,
                                "q_exact": 0., "proven_zero": True}
    else:
        result["loss_verified"] = False
    if deep and time.perf_counter() < deadline:
        # Preflight all controls from the untouched loss snapshot. No dropping
        # or substituting an event that has an infeasible matched sham.
        sham, capacities = matched_sham(loss, support, reverted, event["id"], diagnostic_seed)
        if "sham_feasible_realized" in event and event["sham_feasible_realized"] != (sham is not None):
            raise AssertionError("replayed sham feasibility disagrees")
        result["sham_feasible_all_assignments"] = event.get("sham_feasible_all_assignments")
        arms = {}
        for arm, writes, install_only in (
                ("no_intervention",None,False),("install_only",None,True),
                ("overwrite",support,False),("sham",sham,False)):
            if arm=="sham" and sham is None:
                continue
            if time.perf_counter() >= deadline:
                break
            arms[arm] = run_loss_arm(loss, panel, target, writes, gamma, timing,
                                     install_only=install_only)
        result["arms"] = arms
        result["sham_feasible"] = sham is not None
        result["sham_capacity"] = capacities
        result["sham_addresses"] = sham
        no = arms.get("no_intervention")
        if no:
            if no["immediate_correct"]:
                raise AssertionError("untouched loss parent became correct before training")
            continuations=[a["continuation"] for a in arms.values() if a["continuation"]]
            if len({(a["step"],a["batch_sha256"],a["rng_before_sha256"]) for a in continuations}) > 1:
                raise AssertionError("loss arm continuation tapes differ")
            if event.get("next_checkpoint") and no["continuation"]:
                nxt, next_meta = read_checkpoint(event["next_checkpoint"], timing)
                result["observed_next"] = next_meta
                result["no_intervention_matches_next_bits"] = (next_meta["switch_sha256"]==no["continuation"]["switch_sha256"])
                result["no_intervention_matches_next_state"] = (next_meta["complete_sha256"]==no["continuation"]["complete_sha256"])
                if (next_meta["step"] != no["continuation"]["step"] or not result["no_intervention_matches_next_bits"] or not result["no_intervention_matches_next_state"]):
                    raise AssertionError("unchanged native continuation differs from recorded next checkpoint")
            for arm,row in arms.items():
                if arm=="no_intervention":
                    continue
                row["damage_immediate"] = paired_damage(no["panel_immediate"],row["panel_immediate"],target)
                if no["panel_after_one"] is not None and row["panel_after_one"] is not None:
                    row["damage_after_one"] = paired_damage(no["panel_after_one"],row["panel_after_one"],target)
            if "install_only" in arms:
                inst=arms["install_only"]
                assert inst["state_at_immediate_sha256"]==no["state_at_immediate_sha256"]
                assert inst["panel_immediate"]==no["panel_immediate"]
                assert inst["continuation"]==no["continuation"]
            if "overwrite" in arms:
                assert arms["overwrite"]["changed_bits"]==len(reverted)
                if not reverted:
                    assert arms["overwrite"]["state_at_immediate_sha256"]==no["state_at_immediate_sha256"]
                    assert arms["overwrite"]["panel_immediate"]==no["panel_immediate"]
                    assert arms["overwrite"]["continuation"]==no["continuation"]
            if "sham" in arms:
                assert arms["sham"]["changed_bits"]==len(reverted)
            if "overwrite" in arms:
                over=arms["overwrite"]
                result["target_survival"] = (bool(over["immediate_correct"] and over["after_one_correct"])
                                             if over["after_one_correct"] is not None else None)
                result["overwrite_vs_no_intervention"] = {
                    "immediate": paired_damage(no["panel_immediate"],over["panel_immediate"],target),
                    "after_one": paired_damage(no["panel_after_one"],over["panel_after_one"],target)
                                 if no["panel_after_one"] is not None and over["panel_after_one"] is not None else None}
                if "sham" in arms:
                    sh=arms["sham"]
                    result["overwrite_vs_sham"] = {
                        "immediate": paired_damage(sh["panel_immediate"],over["panel_immediate"],target),
                        "after_one": paired_damage(sh["panel_after_one"],over["panel_after_one"],target)
                                     if sh["panel_after_one"] is not None and over["panel_after_one"] is not None else None}
        if time.perf_counter() < deadline:
            result["chance"] = chance(loss, panel, target, reverted, gamma, timing, deadline,
                                      event["id"], diagnostic_seed, exact_r_max, mc_draws)
            chances=result["chance"]
            if no:
                assert chances["endpoints"]["0"]["recovered"]==no["immediate_correct"]
                assert chances["endpoints"]["0"]["prediction"]==no["immediate_prediction"]
            if "overwrite" in arms:
                endpoint=chances["endpoints"][str((1 << len(reverted))-1)]
                assert endpoint["recovered"]==arms["overwrite"]["immediate_correct"]
                assert endpoint["prediction"]==arms["overwrite"]["immediate_prediction"]
    result["timings"] = timing.report()
    result["wall_seconds"] = time.perf_counter()-t
    return result


def _read_events(path):
    raw = Path(path).read_text()
    if raw.lstrip().startswith("["):
        rows = json.loads(raw)
    else:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    ids = [str(r["id"]) for r in rows]
    if len(ids)!=len(set(ids)):
        raise ValueError("duplicate primary event ID")
    return rows


def _panel_for(panels,event):
    key=event.get("panel_key", f'{event["task"]}:{event["seed"]}')
    if isinstance(panels,list):
        selected=panels
    else:
        if key not in panels:
            raise KeyError(f"no registered panel for {key}")
        selected=panels[key]
        if isinstance(selected,dict):
            selected=selected["examples"]
    if not selected:
        raise ValueError("empty panel")
    return [(str(p),str(a)) for p,a in selected]


def _atomic_json(path, obj):
    final = Path(path)
    final.parent.mkdir(parents=True, exist_ok=True)
    temp = final.with_suffix(final.suffix+".tmp")
    temp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n")
    temp.replace(final)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--events", required=True, type=Path)
    p.add_argument("--panels", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--gamma",type=float,required=True)
    p.add_argument("--diagnostic-seed",type=int,required=True)
    p.add_argument("--heavy-count",type=int,default=32)
    p.add_argument("--max-singles",type=int,default=None)
    p.add_argument("--max-wall-s",type=float,required=True)
    p.add_argument("--exact-r-max",type=int,default=6)
    p.add_argument("--mc-draws",type=int,default=32)
    p.add_argument("--manifest",type=Path,default=None)
    p.add_argument("--shard-id",type=int,default=0)
    a=p.parse_args(argv)
    if min(a.heavy_count,a.exact_r_max,a.mc_draws)<0 or a.mc_draws==0 or a.max_wall_s<=0 or (a.max_singles is not None and a.max_singles<0):
        p.error("invalid pilot resource limits")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    events=_read_events(a.events)  # registered replay/catalogue order
    panels=json.loads(a.panels.read_text())
    heavy_ids={str(x["id"]) for x in [e for e in events if e.get("horizon_available",True)][:a.heavy_count]}
    if any("heavy_diagnostic" in e for e in events):
        assert heavy_ids == {str(e["id"]) for e in events if e.get("heavy_diagnostic")}
    supplement_ids={str(e["id"]) for e in events if e.get("positive_r_supplement")}
    if any("positive_r_supplement" in e for e in events):
        assert supplement_ids == {str(e["id"]) for e in events if e["r"]>0}
    manifest_path = a.manifest or a.out.with_suffix(".manifest.json")
    if manifest_path.exists() or a.out.exists():
        raise FileExistsError("diagnostic manifest or result already exists; never overwrite decisions")
    manifest={"pilot_only":True,"shard_id":a.shard_id,"gamma_hex":a.gamma.hex(),
              "diagnostic_seed":a.diagnostic_seed,"cpu_threads":1,
              "event_source_sha256":sha256(a.events.read_bytes()).hexdigest(),
              "panel_source_sha256":sha256(a.panels.read_bytes()).hexdigest(),
              "event_ids_in_order":[str(e["id"]) for e in events],
              "heavy_ids":[str(e["id"]) for e in events if str(e["id"]) in heavy_ids],
              "positive_r_supplement_ids":[str(e["id"]) for e in events if str(e["id"]) in supplement_ids],
              "supplement_rule":"All known r>0 among the same fixed 256, independently labeled nondeciding pilot stratum; no intervention outcomes used.",
              "limits":{"max_wall_s":a.max_wall_s,"max_singles":a.max_singles,"exact_r_max":a.exact_r_max,"mc_draws":a.mc_draws},
              "diagnostic_code_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
              "native_source_sha256":sha256(Path(lab.__file__).read_bytes()).hexdigest(),
              "torch_version":torch.__version__,
              "inference_rule":"exact native prompt-length group, same shape and order; primary arms full panel",
              "attribution_order":"sorted support; stop only on a witnessed A or registered cap",
              "chance_rule":"exhaust every mask at r<=exact_r_max; else independent uniform bits with replacement; endpoints separate; zero proven only by exhaustive enumeration",
              "sham_rule":"case/layer-keyed pre-drawn address permutation, match realized directions and counts off entire S",
              "clock":"factual first loss parent; immediate and exactly one native matched commit"}
    _atomic_json(manifest_path,manifest)
    manifest_sha=sha256(manifest_path.read_bytes()).hexdigest()
    report={"pilot_only": True,"shard_id":a.shard_id,"manifest_sha256":manifest_sha,"gamma":a.gamma,"diagnostic_seed":a.diagnostic_seed,
            "event_source_sha256":sha256(a.events.read_bytes()).hexdigest(),
            "panel_source_sha256":sha256(a.panels.read_bytes()).hexdigest(),
            "registered_events":len(events),"heavy_ids":sorted(heavy_ids),
            "positive_r_supplement_ids":sorted(supplement_ids),
            "limits":{"max_wall_s":a.max_wall_s,"max_singles":a.max_singles,
                      "exact_r_max":a.exact_r_max,"mc_draws":a.mc_draws},
            "events":[],"unfinished_event_ids":[str(e["id"]) for e in events]}
    start=time.perf_counter()
    deadline=start+a.max_wall_s
    for i,event in enumerate(events):
        if time.perf_counter()>=deadline:
            break
        try:
            row=run_event(event,_panel_for(panels,event),gamma=a.gamma,
                          diagnostic_seed=a.diagnostic_seed,heavy=str(event["id"]) in heavy_ids,
                          supplement=str(event["id"]) in supplement_ids,deadline=deadline,max_singles=a.max_singles,
                          exact_r_max=a.exact_r_max,mc_draws=a.mc_draws)
        except Exception as exc:
            # A replay/instrument invariant failure invalidates the affected
            # shard, not the learner. Record it and fail closed immediately.
            row={"id":event["id"],"status":"BLOCKED","error":repr(exc)}
            report["events"].append(row)
            report["unfinished_event_ids"]=[str(e["id"]) for e in events[i+1:]]
            report["wall_seconds"]=time.perf_counter()-start
            _atomic_json(a.out,report)
            raise
        report["events"].append(row)
        report["unfinished_event_ids"]=[str(e["id"]) for e in events[i+1:]]
        report["wall_seconds"]=time.perf_counter()-start
        _atomic_json(a.out,report)
        print("diagnostic",i+1,len(events),event["id"],row.get("attribution",{}).get("class",row.get("status")),
              round(report["wall_seconds"],2),flush=True)
    report["wall_seconds"]=time.perf_counter()-start
    report["attribution_counts"]=dict(Counter(r.get("attribution",{}).get("class",r.get("status","UNRESOLVED"))
                                               for r in report["events"]))
    def summarize_deep(rows, selected):
        out={"selected":len(selected),"attempted":len(rows),
             "complete":sum("chance" in r and r["chance"]["complete"] and
                            len(r.get("arms",{}))==4 for r in rows),
             "sham_infeasible":sum(r.get("sham_feasible") is False for r in rows),
             "exact_positive_r_zero":sum(r["r"]>0 and r.get("chance",{}).get("proven_zero") is True for r in rows),
             "exact_positive_r_chance_complete":sum(r["r"]>0 and r.get("chance",{}).get("method")=="exact" and r["chance"]["complete"] for r in rows),
             "mc_positive_r_complete":sum(r["r"]>0 and r.get("chance",{}).get("method")=="iid_uniform_mc" and r["chance"]["complete"] for r in rows)}
        for decision in ("overwrite_vs_no_intervention","overwrite_vs_sham"):
            out[decision]={}
            for clock in ("immediate","after_one"):
                valid=[r for r in rows if r.get(decision,{}).get(clock) is not None]
                row={"valid":len(valid)}
                for k in ("correct_to_wrong","wrong_to_correct","collateral_correct_to_wrong","collateral_wrong_to_correct","net_correct_change"):
                    row[k]=sum(r[decision][clock][k] for r in valid)
                out[decision][clock]=row
        out["target"]={}
        for arm in ("overwrite","sham","no_intervention","install_only"):
            valid=[r["arms"][arm] for r in rows if arm in r.get("arms",{})]
            horizons=[r for r in valid if r["after_one_correct"] is not None]
            out["target"][arm]={"n_immediate":len(valid),"correct_immediate":sum(r["immediate_correct"] for r in valid),
                                "n_after_one":len(horizons),"correct_after_one":sum(r["after_one_correct"] for r in horizons),
                                "immediate_and_after_one":sum(r["immediate_correct"] and r["after_one_correct"] for r in horizons)}
        return out
    report["heavy_summary"]=summarize_deep([r for r in report["events"] if r.get("heavy_selected")],heavy_ids)
    report["positive_r_supplement_summary"]=summarize_deep([r for r in report["events"] if r.get("positive_r_supplement_selected")],supplement_ids)
    report["heavy_complete"]=report["heavy_summary"]["complete"]
    seconds,calls=Counter(),Counter()
    total_bytes=0
    for r in report["events"]:
        t=r.get("timings",{})
        seconds.update(t.get("seconds",{})); calls.update(t.get("calls",{})); total_bytes+=t.get("io_read_bytes",0)
    report["timing_totals"]={"seconds":dict(seconds),"calls":dict(calls),"io_read_bytes":total_bytes,
                             "note":"chance_enumeration_or_mc is inclusive of sub-operations; do not sum as disjoint."}
    _atomic_json(a.out,report)


if __name__ == "__main__":
    main()
