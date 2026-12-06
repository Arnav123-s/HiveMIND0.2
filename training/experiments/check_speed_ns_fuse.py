"""Correctness certification of the shipping trainer on the frozen micro-add task.

Run from any directory: python check_speed_ns_fuse.py --device cpu --unit
For full paired runs: --device cuda --pair --seed 101 --stage-a compile --stage-b compile
"""
import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
import micro_lab as ML
import train as CH


class Tiny(ML.Tiny):
    # The frozen model, with the sole difference of placing position indices
    # on the input device (the original micro-lab is CPU-only).
    def forward(self, x, pad_mask=None, pos_off=None):
        T = x.shape[1]
        pos = torch.arange(T, device=x.device)[None, :]
        if pos_off is not None:
            pos = (pos - pos_off[:, None]).clamp(min=0)
        h = self.tok(x) + self.pos(pos)
        for b in self.blocks:
            h = b(h, pad_mask, pos_off)
        return F.linear(self.lnf(h), self.tok.weight)


def digest(tr):
    h = hashlib.sha256()
    for bits, ev, a, b in zip(tr.bits, tr.evid, tr.alpha, tr.beta):
        h.update(bits.cpu().numpy().tobytes())
        h.update(ev.cpu().to(torch.int16).numpy().astype('<i2').tobytes())
        h.update(a.detach().cpu().numpy().astype('<f4').tobytes())
        h.update(b.detach().cpu().numpy().astype('<f4').tobytes())
    return h.hexdigest()


def unit(device, stage_a, stage_b):
    results = []
    for batched in (False, True):
        for margin in (None, .35):
            torch.manual_seed(101)
            model = Tiny(d=64).to(device)
            # The first locked-tau step has few or no flips, so populate evidence
            # across the entire legal range to exercise flips in every matrix.
            ref = CH.BiVote(copy.deepcopy(model), total_steps=500, fast_ns3=batched)
            s2 = CH.BiVote(copy.deepcopy(model), total_steps=500, fast_ns3=batched,
                           opt_stage_a=stage_a, opt_stage_b=stage_b)
            s1 = CH.BiVote(copy.deepcopy(model), total_steps=500, fast_ns3=batched, ns_dtype='fp16')
            gen = torch.Generator().manual_seed(991)
            for i, ev in enumerate(ref.evid):
                v = torch.randint(-127, 128, ev.shape, generator=gen, dtype=torch.int16).to(torch.int8).to(device)
                for t in (ref, s2, s1):
                    t.evid[i].copy_(v)
            x, y = ML.make_batch('add', random.Random(101), 32)
            x, y = x.to(device), y.to(device)
            before = [b.clone() for b in ref.bits]
            directions = []
            for t in (ref, s2, s1):
                t.margin_scale = margin
                t.begin()
                F.cross_entropy(t.model(x).reshape(-1, ML.VOCAB), y.reshape(-1)).backward()
                if t is ref:
                    for m in t.layers:
                        g = m.weight.grad
                        plain = CH.ns3(g)
                        half = CH.ns3(g, ns_dtype='fp16')
                        directions.append(float(F.cosine_similarity(plain.flatten(), half.flatten(), dim=0)))
                t.finish(done=.5)
            assert torch.equal(ref.rng.get_state(), s2.rng.get_state())
            assert torch.equal(ref.rng.get_state(), s1.rng.get_state())
            assert ref.flips == s2.flips and ref.eta_mult == s2.eta_mult
            agreement, jaccard = [], []
            for k, (b, r, z, h) in enumerate(zip(before, ref.bits, s2.bits, s1.bits)):
                assert torch.equal(r != b, z != b), f'S2 flip set mismatch matrix {k}'
                assert torch.equal(ref.evid[k], s2.evid[k]), f'S2 evidence mismatch matrix {k}'
                torch.testing.assert_close(ref.layers[k].weight, s2.layers[k].weight)
                rm, hm = r != b, h != b
                agreement.append(float((rm == hm).float().mean()))
                union = int((rm | hm).sum())
                jaccard.append(int((rm & hm).sum()) / union if union else 1.)
            rec = dict(batched=batched, margin=margin, s2_flips=ref.flips, s2_exact=True,
                       s1_agreement=agreement, s1_flip_jaccard=jaccard, s1_cosine=directions)
            print(json.dumps(rec), flush=True)
            assert min(agreement) >= .999, rec
            assert min(directions) >= .999, rec
            results.append(rec)
    return results


@torch.no_grad()
def exact_match(model, held, device):
    # Reuse the original implementation on CPU; on CUDA, send only the eval
    # prompts to the device, keeping greedy decoding/termination identical.
    if device == 'cpu':
        return ML.exact_match(model, held)
    model.eval()
    groups = {}
    for i, (p, _) in enumerate(held):
        groups.setdefault(len(p), []).append(i)
    gen = [None] * len(held)
    for ids in groups.values():
        cur = torch.tensor([ML.enc(held[i][0] + '=') for i in ids], device=device)
        out = [[] for _ in ids]
        done = [False] * len(ids)
        for _ in range(14):
            nxt = model(cur)[:, -1].argmax(-1)
            for r, token in enumerate(nxt.tolist()):
                if not done[r]:
                    if token == ML.NL: done[r] = True
                    else: out[r].append(token)
            if all(done): break
            cur = torch.cat([cur, nxt[:, None]], 1)
        for r, i in enumerate(ids): gen[i] = out[r]
    model.train()
    return sum(bytes(gen[i]).decode('ascii', 'replace') == a for i, (_, a) in enumerate(held)) / len(held)


def run_cell(seed, device, speed, stage_a, stage_b, ns_dtype="fp16"):
    torch.manual_seed(seed)
    model = Tiny(d=64).to(device)
    tr = CH.BiVote(model, total_steps=500, ns_dtype=ns_dtype if speed else 'fp32',
                   opt_stage_a=stage_a if speed else 'eager', opt_stage_b=stage_b if speed else 'eager')
    rng = random.Random(seed)
    held = ML.held_set('add')
    xp, yp = ML.make_batch('add', random.Random(31337), 256)
    xp, yp = xp.to(device), yp.to(device)
    curve, losses = [], []
    for step in range(1, 501):
        x, y = ML.make_batch('add', rng, 256)
        x, y = x.to(device), y.to(device)
        loss = F.cross_entropy(model(x).reshape(-1, ML.VOCAB), y.reshape(-1))
        tr.step(loss, done=step / 500)
        losses.append(float(loss.detach()))
        if step % 100 == 0:
            em = exact_match(model, held, device)
            with torch.no_grad():
                probe = float(F.cross_entropy(model(xp).reshape(-1, ML.VOCAB), yp.reshape(-1)))
            row = dict(step=step, loss=losses[-1], probe_loss=probe, em=em)
            curve.append(row)
            print(json.dumps(dict(seed=seed, speed=speed, **row)), flush=True)
    return dict(seed=seed, speed=speed, curve=curve, losses=losses, flips=tr.flips, digest=digest(tr))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--stage-a', choices=['eager', 'compile', 'triton'], default='compile')
    p.add_argument('--stage-b', choices=['eager', 'compile', 'triton'], default='compile')
    p.add_argument('--ns-dtype', choices=['fp32', 'fp16'], default='fp16')
    p.add_argument('--unit', action='store_true')
    p.add_argument('--pair', action='store_true')
    p.add_argument('--seed', type=int, choices=[101,202], default=101)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    result = {}
    if a.unit:
        result['unit'] = unit(a.device, a.stage_a, a.stage_b)
    if a.pair:
        plain = run_cell(a.seed, a.device, False, a.stage_a, a.stage_b)
        speed = run_cell(a.seed, a.device, True, a.stage_a, a.stage_b, a.ns_dtype)
        delta = speed['curve'][-1]['em'] - plain['curve'][-1]['em']
        result['pair'] = dict(plain=plain, speed=speed, delta_em=delta)
        if a.out: a.out.write_text(json.dumps(result, indent=2))
        assert abs(delta) <= .01, f'EM gate failed: {delta}'
    if a.out: a.out.write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
