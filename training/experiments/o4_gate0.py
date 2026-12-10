"""Gate 0 calibration fixture for the certified native synchronous trainer.

This is plumbing/identity/continuation evidence, not a restoration trial and
not a scored correction census.  The trainer source is not modified.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import struct
import subprocess
import sys
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F

from training.experiments import micro_lab as lab

CERTIFIED_COMMIT = "3b1df6c7f1ecba47771de0b1d8e84e6b272ccf9d"
GAMMA = 0.98
SHAPES = ((192, 64), (64, 64), (256, 64), (64, 256)) * 3
PANEL_SEED = 884211


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _torch_threads():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def _same_gamma(tr, observed):
    assert type(tr.gamma) is float and tr.gamma.hex() == GAMMA.hex(), "live gamma differs from certified value"
    observed.append({"type": type(tr.gamma).__name__, "value": tr.gamma, "hex": tr.gamma.hex()})


@torch.no_grad()
def evaluate_panel(model, panel, *, trace_logits=False, verify_native=False):
    """Per-case native exact-match outputs; same group/order/tie rule as lab.exact_match.

    Returns decoded text and exact byte hex, booleans, aggregate exact_match,
    and optionally a digest of every actual forward logit tensor. The incoming
    model mode is restored; the caller supplies a clone during live capture.
    """
    if not panel:
        raise ValueError("empty panel")
    was_training = model.training
    model.eval()
    h = hashlib.sha256()
    groups = {}
    outputs = [None] * len(panel)
    for idx, (prompt, _) in enumerate(panel):
        groups.setdefault(len(prompt), []).append(idx)
    try:
        for _, indices in groups.items():
            cur = torch.tensor([lab.enc(panel[i][0] + "=") for i in indices])
            out = [[] for _ in indices]
            done = [False] * len(indices)
            for _ in range(14):
                logits = model(cur)
                if trace_logits:
                    z = logits.detach().cpu().contiguous()
                    h.update(repr((str(z.dtype), tuple(z.shape))).encode())
                    h.update(z.reshape(-1).view(torch.uint8).numpy().tobytes())
                nxt = logits[:, -1].argmax(-1)
                for r in range(len(indices)):
                    if not done[r]:
                        t = int(nxt[r])
                        if t == lab.NL:
                            done[r] = True
                        else:
                            out[r].append(t)
                if all(done):
                    break
                cur = torch.cat([cur, nxt[:, None]], 1)
            for r, idx in enumerate(indices):
                outputs[idx] = bytes(out[r])
        predictions = [p.decode("ascii", "replace") for p in outputs]
        correct = [p == answer for p, (_, answer) in zip(predictions, panel)]
        exact = sum(correct) / len(panel)
        if verify_native:
            assert lab.exact_match(model, panel) == exact, "per-case and native aggregate disagree"
        result = {"predictions": predictions, "prediction_hex": [p.hex() for p in outputs],
                  "correct": correct, "exact_match": exact, "native_verified": verify_native}
        if trace_logits:
            result["logits_sha256"] = h.hexdigest()
        return result
    finally:
        model.train(was_training)


def field_hashes(state):
    # The native digest omits global Python RNG by design. Hash each top-level
    # field under a neutral wrapper to include it explicitly.
    return {k: lab._state_digest({"value": v}) for k, v in state.items()}


def complete_digest(state):
    return _sha(json.dumps(field_hashes(state), sort_keys=True).encode())


def materialize(checkpoint, gamma_log=None):
    """Restore a fresh model/trainer/data RNG using the native checkpoint path."""
    saved = (torch.load(checkpoint, map_location="cpu", weights_only=True)
             if isinstance(checkpoint, (Path, str)) else copy.deepcopy(checkpoint))
    c = saved["config"]
    assert c["trainer"] == "bin-muonbivote" and c["flip_schedule"] == "sync" and not c["kawasaki"]
    model = lab.Tiny(d=c["dim"])
    tr = lab.BiVote(model, gamma=GAMMA, tau=c["tau"], total_steps=c["steps"], ortho=True,
                    seed=c["seed"], trace=c["trace"], freeze_from=c["freeze_from"],
                    stagger=c["stagger"], servo=c["servo"], kawasaki=c["kawasaki"],
                    lowbit_dw=c["lowbit_dw"], row_gate=c["row_gate"], counter_bits=c["counter_bits"],
                    ternary_dw=c["ternary_dw"], b_filter=c["b_filter"],
                    alpha_beta_adamw=c["alpha_beta_adamw"], flip_schedule=c["flip_schedule"],
                    sync_steps=c["sync_steps"], flip_telemetry_window=c.get("flip_telemetry_window"))
    gamma_log = [] if gamma_log is None else gamma_log
    _same_gamma(tr, gamma_log)
    rng = random.Random(c["seed"])
    lab._restore_cell(saved, model, tr, rng, c)
    _same_gamma(tr, gamma_log)
    actual = lab._cell_state(model, tr, rng, c, saved["step"], saved["history"])
    # Native _restore_cell assigns some tensors by reference; the copy above
    # isolates the clone from the caller and any other materialization.
    assert field_hashes(saved) == field_hashes(actual), "materialization differed from saved state"
    return model, tr, rng, c, saved["step"], saved["history"]


def snapshot(parts):
    m, tr, rng, c, step, history = parts
    return lab._cell_state(m, tr, rng, c, step, history)


def advance(parts):
    m, tr, rng, c, step, history = parts
    step += 1
    assert step not in (100, 150, 450) and step % c["eval_every"] != 0, "fixture must not skip native history writes"
    x, y = lab.make_batch(c["task"], rng, c["bs"])
    batch_hash = lab._state_digest({"batch": (x, y)})
    tr.begin()
    loss = F.cross_entropy(m(x).reshape(-1, lab.VOCAB), y.reshape(-1))
    loss.backward()
    tr.finish(m, done=step/c["steps"])
    return (m, tr, rng, c, step, history), {"batch_sha256": batch_hash, "loss": float(loss.detach())}


def switch_rows(tr):
    return [(li, r, c, int(v)) for li, state in enumerate(tr.state)
            for r, row in enumerate(state.tolist()) for c, v in enumerate(row)]


def actual_delta(before, after):
    result = []
    for li, (a, b) in enumerate(zip(before, after, strict=True)):
        assert a.shape == b.shape
        for r, c in (a != b).nonzero().tolist():
            result.append((li, r, c, int(b[r, c])))
    return result


def apply_values(tr, records):
    """The same explicit absolute-value write hook for identity and nonidentity.

    No optimizer/evidence writes; native install rebuilds the effective weights.
    """
    before = [s.clone() for s in tr.state]
    by_layer = [[] for _ in tr.state]
    seen = set()
    for li, r, c, v in records:
        if (li, r, c) in seen or not 0 <= li < len(tr.state) or not (
                0 <= r < tr.state[li].shape[0] and 0 <= c < tr.state[li].shape[1]) or v not in (0, 1):
            raise ValueError("invalid or duplicate correction address")
        seen.add((li, r, c))
        by_layer[li].append((r, c, v))
    with torch.no_grad():
        for li, items in enumerate(by_layer):
            if items:
                rows, cols, values = zip(*items)
                tr.state[li][torch.tensor(rows), torch.tensor(cols)] = torch.tensor(values, dtype=tr.state[li].dtype)
        for li, items in enumerate(by_layer):
            if items:
                rows, cols, values = zip(*items)
                assert tr.state[li][torch.tensor(rows), torch.tensor(cols)].tolist() == list(values)
        tr.install()
    actual = actual_delta(before, tr.state)
    expected = [(li, r, c, v) for li, r, c, v in records if int(before[li][r, c]) != v]
    assert actual == sorted(expected), "write hook performed unexpected realized edits"
    installed = [m.weight.detach() for m in tr.layers]
    assert all(torch.equal(w, tr._alpha(i)[:, None] * tr.state[i] + tr.beta[i][:, None])
               for i, w in enumerate(installed)), "native installed readback differs"
    return {"attempted_writes": len(records), "realized_writes": len(actual), "requested_and_realized_equal": True,
            "native_install_readback_equal": True, "changed_coordinate_sha256": _sha(repr(actual).encode())}


def encode_correction(step, records):
    """Calibration-only literal support/value wire; no compression claim."""
    return b"O4D1" + struct.pack(">II", step, len(records)) + b"".join(
        struct.pack(">BHHB", li, r, c, v) for li, r, c, v in records)


def decode_correction(data):
    """Cold parser sees only data and fixed native shape manifest."""
    if len(data) < 12 or data[:4] != b"O4D1":
        raise ValueError("bad fixture correction header")
    step, n = struct.unpack_from(">II", data, 4)
    if len(data) != 12 + 6*n:
        raise ValueError("bad fixture correction length")
    records = [struct.unpack_from(">BHHB", data, 12+6*i) for i in range(n)]
    last = None
    for li, r, c, v in records:
        coordinate = (li, r, c)
        if (last is not None and coordinate <= last or li >= len(SHAPES) or
                r >= SHAPES[li][0] or c >= SHAPES[li][1] or v not in (0, 1)):
            raise ValueError("bad or noncanonical fixture correction coordinate")
        last = coordinate
    return step, records


def _source_run(checkpoint, out, step):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved["config"]
    return lab.run_cell(**config, gamma=GAMMA, resume_from=checkpoint, checkpoint_path=out,
                        checkpoint_step=step, stop_at_checkpoint=True, state_digest=True)


def _stock_subprocess(checkpoint, out, step, out_dir):
    proc = subprocess.run([sys.executable, "-m", __name__ if __name__ != "__main__" else
                           "training.experiments.o4_gate0", "--worker-stock", str(checkpoint),
                           str(out), str(step)], check=True, text=True, capture_output=True)
    (out_dir / f"stock_{step}_stdout.json").write_text(proc.stdout)
    return torch.load(out, map_location="cpu", weights_only=True)


def _state_record(state):
    hashes = field_hashes(state)
    return {"complete_digest": complete_digest(state), "native_digest": lab._state_digest(state), "field_hashes": hashes}


def _compare_state(actual, expected, description):
    a, b = field_hashes(actual), field_hashes(expected)
    bad = [k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    if bad:
        raise AssertionError(f"{description} differs fields {bad}: {[(k,a.get(k),b.get(k)) for k in bad]}")


def run(checkpoint, out_dir, panel_n=64, panel_seed=PANEL_SEED):
    out_dir.mkdir(parents=True, exist_ok=True)
    start_wall = time.monotonic()
    checkpoint = Path(checkpoint).resolve()
    root = Path(__file__).resolve().parents[2]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    assert commit == CERTIFIED_COMMIT
    assert subprocess.check_output(["git", "diff", "--", "training/experiments/micro_lab.py"], cwd=root) == b""
    initial = torch.load(checkpoint, map_location="cpu", weights_only=True)
    c = initial["config"]
    step = initial["step"]
    assert tuple(tuple(x.shape) for x in initial["trainer"]["state"]) == SHAPES
    assert (c["dim"],c["bs"],c["steps"],c["tau"],c["seed"]) == (64,256,2000,64,101)
    assert step == 32, "calibration fixture pinned to audited step32 parent"
    panel = lab.held_set(c["task"], n=panel_n, seed=panel_seed)
    gamma_checks = []
    timing = {}
    t = time.monotonic()
    stock1_path, stock2_path = out_dir/"gate0_stock33.pt",out_dir/"gate0_stock34.pt"
    stock1 = _stock_subprocess(checkpoint, stock1_path, step+1, out_dir)
    stock2 = _stock_subprocess(checkpoint, stock2_path, step+2, out_dir)
    timing["fresh_stock_resumes_s"] = time.monotonic()-t
    # Observer-only native run path: intercept finish after backward and read
    # the actual switches and batch; no write/counter/optimizer intervention.
    base = lab.BiVote
    old_make_batch = lab.make_batch
    observed = {}
    def make_batch(*args, **kwargs):
        batch = old_make_batch(*args, **kwargs)
        observed["batch_sha256"] = lab._state_digest({"batch": batch})
        return batch
    class Observer(base):
        def __init__(self, model, *args, **kwargs):
            super().__init__(model, *args, **kwargs)
            _same_gamma(self, gamma_checks)
        def finish(self, model, done=0., **kwargs):
            _same_gamma(self, gamma_checks)  # after native restore
            pre = [x.clone() for x in self.state]
            super().finish(model, done, **kwargs)
            observed["actual_delta"] = actual_delta(pre, self.state)
            observed["installed_readback"] = all(torch.equal(m.weight.detach(),self._alpha(i)[:,None]*s+self.beta[i][:,None])
                                                    for i,(m,s) in enumerate(zip(self.layers,self.state)))
    t=time.monotonic()
    observed_path=out_dir/"gate0_observer33.pt"
    with patch.object(lab,"BiVote",Observer),patch.object(lab,"make_batch",make_batch):
        _source_run(checkpoint,observed_path,step+1)
    observed_state=torch.load(observed_path,map_location="cpu",weights_only=True)
    _compare_state(observed_state,stock1,"observer vs stock fresh-process step33")
    timing["observer_resume_s"]=time.monotonic()-t
    # The last native make_batch is the training batch; native terminal held
    # evaluation uses prompts rather than make_batch.
    baseline_results={};branch_successors={};native_delta=None
    t=time.monotonic()
    for arm in ("untouched","install_only","all_switch_identity"):
        parts=materialize(checkpoint,gamma_checks)
        m,tr,*_=parts
        before=field_hashes(snapshot(parts))
        if arm=="all_switch_identity":
            write=apply_values(tr,switch_rows(tr));assert write["realized_writes"]==0
        elif arm=="install_only":
            tr.install();write={"attempted_writes":0,"realized_writes":0,"native_install_readback_equal":True}
        else:write={"attempted_writes":0,"realized_writes":0,"native_install_readback_equal":True}
        immediate=evaluate_panel(m,panel,trace_logits=True,verify_native=True)
        assert field_hashes(snapshot(parts))==before,"identity/read altered protected checkpoint fields"
        baseline_results[arm]={"write":write,"immediate":immediate,"pre_commit":_state_record(snapshot(parts))}
        pre=[x.clone() for x in tr.state]
        after,metrics=advance(parts)
        state=snapshot(after)
        _compare_state(state,stock1,f"{arm} successor vs stock")
        candidate=actual_delta(pre,tr.state)
        if native_delta is None:native_delta=candidate
        assert native_delta==candidate==observed["actual_delta"]
        assert metrics["batch_sha256"]==observed["batch_sha256"]
        branch_successors[arm]={"state":_state_record(state),"metrics":metrics,
                                "after_one_commit":evaluate_panel(m,panel,trace_logits=True,verify_native=True)}
        _compare_state(snapshot(after),stock1,f"{arm} post-evaluation protected state")
    assert all(baseline_results[x]["immediate"]==baseline_results["untouched"]["immediate"] for x in baseline_results)
    assert all(branch_successors[x]==branch_successors["untouched"] for x in branch_successors)
    timing["identity_panel_and_continuation_s"]=time.monotonic()-t
    # A real commit support/value object, cold-parsed in a fresh process.
    assert native_delta, "fixture natural update unexpectedly had zero flips"
    sealed=out_dir/"gate0_natural_correction.bin";sealed.write_bytes(encode_correction(step+1,native_delta))
    proc=subprocess.run([sys.executable,"-m","training.experiments.o4_gate0","--worker-decode",str(sealed)],
                        check=True,text=True,capture_output=True)
    cold=json.loads(proc.stdout)
    decoded=[tuple(x) for x in cold["records"]]
    assert cold["step"]==step+1 and decoded==native_delta
    # Nonidentity mechanical install on fresh pre-commit clone; hidden state is
    # intentionally left at step32. No behavior recovery inference is made.
    parts=materialize(checkpoint,gamma_checks);m,tr,*_=parts
    changed=apply_values(tr,decoded)
    assert changed["realized_writes"]==len(decoded)
    assert all(torch.equal(s,b) for s,b in zip(tr.state,stock1["trainer"]["state"]))
    installed_weights_changed_panel=evaluate_panel(m,panel,trace_logits=True,verify_native=True)
    changed_digest=_state_record(snapshot(parts))
    # The factual postcommit receives decoded support/value as an identity;
    # native install, immediate inference and the next native commit must agree.
    parts=materialize(stock1,gamma_checks);m,tr,*_=parts
    identity=apply_values(tr,decoded);assert identity["realized_writes"]==0
    _compare_state(snapshot(parts),stock1,"decoded factual reinstallation")
    immediate=evaluate_panel(m,panel,trace_logits=True,verify_native=True)
    assert immediate==branch_successors["untouched"]["after_one_commit"]
    after,metrics=advance(parts);_compare_state(snapshot(after),stock2,"decoded-object matched continuation")
    post=evaluate_panel(m,panel,trace_logits=True,verify_native=True)
    _compare_state(snapshot(after),stock2,"decoded-object continuation evaluation inertness")
    timing["total_s"]=time.monotonic()-start_wall
    result={"status":"PASS","scope":"step32/33/34 calibration fixture; not a natural loss census or B decision",
            "source_commit":commit,"source_file_sha256":_sha((root/"training/experiments/micro_lab.py").read_bytes()),
            "checkpoint_file_sha256":_sha(checkpoint.read_bytes()),"config":c,
            "gamma":{"value":GAMMA,"type":"float","hex":GAMMA.hex(),"checks":gamma_checks},
            "threads":[torch.get_num_threads(),torch.get_num_interop_threads()],"torch":torch.__version__,
            "panel_n":panel_n,"panel_seed":panel_seed,"panel_sha256":_sha(json.dumps(panel).encode()),"panel":panel,
            "initial":_state_record(initial),"stock33":_state_record(stock1),"stock34":_state_record(stock2),
            "observer33":_state_record(observed_state),"observer_readback":observed["installed_readback"],
            "identity_arms":baseline_results,"identity_successors":branch_successors,
            "natural_fixture":{"bytes":sealed.stat().st_size,"sha256":_sha(sealed.read_bytes()),"step":step+1,
                               "changed_switches":len(decoded),"cold_decoder_match":True,"pre_state_install":changed,
                               "pre_state_equals_post_switches":True,"nonidentity_panel_diagnostic_only":installed_weights_changed_panel,
                               "nonidentity_state":changed_digest,"factual_reinstall":identity,"immediate":immediate,
                               "matched_next_state":_state_record(snapshot(after)),"matched_next_metrics":metrics,
                               "after_next_commit":post},"timing":timing}
    (out_dir/"gate0.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--checkpoint",type=Path)
    ap.add_argument("--out-dir",type=Path)
    ap.add_argument("--panel-n",type=int,default=64)
    ap.add_argument("--panel-seed",type=int,default=PANEL_SEED)
    ap.add_argument("--worker-stock",nargs=3)
    ap.add_argument("--worker-decode",type=Path)
    args=ap.parse_args()
    if args.worker_decode:
        step,records=decode_correction(args.worker_decode.read_bytes());print(json.dumps({"step":step,"records":records}));return
    _torch_threads()
    if args.worker_stock:
        source,out,step=args.worker_stock
        r=_source_run(Path(source),Path(out),int(step));print(json.dumps(r));return
    assert args.checkpoint and args.out_dir
    result=run(args.checkpoint,args.out_dir,args.panel_n,args.panel_seed)
    print(json.dumps({"status":result["status"],"scope":result["scope"],"panel_n":result["panel_n"],
                      "natural_flips":result["natural_fixture"]["changed_switches"],"timing":result["timing"]}))


if __name__=="__main__":main()
