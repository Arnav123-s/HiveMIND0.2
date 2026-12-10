"""Verify local O4 sparse checkpoint contents against the committed event tape.

Separate from capture and the purely structural released-artifact verifier.
Requires the certified trainer and local native torch checkpoint files. This
checks every sparse checkpoint and independently evaluates its panel; it does
not claim to replay every intervening update (that needs the seed/batch tape).
"""
import argparse
import base64
import collections
import hashlib
import json
from pathlib import Path
import struct
import time

import numpy as np
import torch

from training.experiments import micro_lab as lab
from training.experiments.o4_catalogue_verify import (
    N_BITS, NAMES, SHAPES, rows, require, read_json, sha256,
)


@torch.no_grad()
def native_answers(state, panel):
    model = lab.Tiny(d=state['config']['dim'])
    model.load_state_dict(state['model'])
    model.eval()
    groups = collections.defaultdict(list)
    for i, (prompt, ans) in enumerate(panel):
        groups[len(prompt)].append(i)
    results = [None for p in panel]
    for indices in groups.values():
        cur = torch.tensor([list((panel[i][0]+'=').encode('ascii')) for i in indices])
        emitted = [bytearray() for i in indices]
        done = [False] * len(indices)
        for _ in range(14):
            next_chars = model(cur)[:, -1].argmax(-1)
            for i, tok in enumerate(next_chars.tolist()):
                if done[i]:
                    continue
                if tok == lab.NL:
                    done[i] = True
                else:
                    emitted[i].append(tok)
            if all(done):
                break
            cur = torch.cat((cur, next_chars[:, None]), dim=1)
        for idx, ans in zip(indices, emitted):
            results[idx] = bytes(ans).hex()
    # First independently generated predictions, then native aggregate confirms
    # the per-case decoding procedure conforms to the certified exact_match.
    correct = [bytes.fromhex(h).decode('ascii', 'replace') == answer
               for h, (_, answer) in zip(results, panel)]
    em = lab.exact_match(model, panel)
    require(em == sum(correct)/len(correct), 'native aggregate != independently decoded predictions')
    return results, correct


def inspect_checkpoint(path, expected_sha, record, packed, meta):
    start = time.monotonic()
    require(sha256(path) == expected_sha, f'{path}: payload SHA differs from capture metadata')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    require(payload['config'] == meta['config'], f'{path}: checkpoint configuration mismatch')
    require(payload['step'] == record['step'] == payload['trainer']['step_n'],
            f'{path}: checkpoint step mismatch')
    load_s = time.monotonic()-start
    start = time.monotonic()
    fingerprint = lab._state_digest({k:v for k,v in payload.items() if k not in ('config','history')})
    python_rng_digest = hashlib.sha256(repr(payload['python_rng']).encode()).hexdigest()
    require(fingerprint == record['state_digest'], f'{path}: continuation digest mismatch')
    require(python_rng_digest == record['python_rng_digest'], f'{path}: Python RNG digest mismatch')
    bits = payload['trainer']['state']
    require([list(x.shape) for x in bits] == SHAPES, f'{path}: native switch shape mismatch')
    require(all(bool(torch.logical_or(t == 0, t == 1).all()) for t in bits),
            f'{path}: nonbinary checkpoint state')
    flat = torch.cat([x.reshape(-1).to(torch.uint8) for x in bits]).numpy()
    require(np.packbits(flat, bitorder='little').tobytes() == bytes(packed),
            f'{path}: packed tape state differs from actual checkpoint switches')
    trainer = payload['trainer']
    for i, name in enumerate(NAMES):
        installed = trainer['log_a'][i].exp()[:, None]*trainer['state'][i]+trainer['beta'][i][:, None]
        require(torch.equal(payload['model'][name+'.weight'], installed),
                f'{path}: {name}: installed cache mismatch')
        require(torch.equal(trainer['_inst_bits'][i], trainer['state'][i]),
                f'{path}: {name}: derived installed switch cache mismatch')
    digest_s = time.monotonic()-start
    start = time.monotonic()
    pred, correct = native_answers(payload, meta['panel'])
    require(pred == record['prediction_hex'] and correct == record['correct'],
            f'{path}: native checkpoint predictions differ from committed tape')
    eval_s = time.monotonic()-start
    return dict(file=str(path), step=record['step'], sha256=expected_sha,
                state_digest=fingerprint, python_rng_digest=python_rng_digest,
                matches_switches=True, matches_cache=True, matches_predictions=True,
                load_and_hash_s=load_s, state_verify_s=digest_s, inference_s=eval_s)


def verify(root):
    root = Path(root)
    manifest = read_json(root/'manifest.json')
    receipts = []
    for batch in manifest['batches']:
        for trajectory in batch:
            folder = root/f"{trajectory['task']}-{trajectory['seed']}"
            if not (folder/'trajectory.json').is_file():
                continue
            meta = read_json(folder/'trajectory.json')
            checked = set()
            packed = None
            for step, rec in enumerate(rows(folder/'steps.jsonl.gz')):
                require(rec['step']==step, 'nonconsecutive tape')
                if not step:
                    packed = bytearray(base64.b64decode(rec['initial_bits_b64'], validate=True))
                    require(len(packed)==N_BITS//8, 'bad initial bit length')
                else:
                    for ix, in struct.iter_unpack('<I', base64.b64decode(rec['changes_b64'], validate=True)):
                        packed[ix>>3] ^= 1 << (ix&7)
                filename = f'{step:04d}.pt'
                if filename in meta['checkpoints']:
                    receipt = inspect_checkpoint(folder/'checkpoints'/filename, meta['checkpoints'][filename],
                                                 rec, packed, meta)
                    receipt['file'] = str((folder/'checkpoints'/filename).relative_to(root))
                    receipts.append(receipt)
                    checked.add(filename)
            require(checked==set(meta['checkpoints']), f'{folder}: not all checkpoint rows visited')
            native = inspect_checkpoint(folder/'native_endpoint.pt', meta['native_endpoint_sha256'],
                                        rec, packed, meta)
            native['file'] = str((folder/'native_endpoint.pt').relative_to(root))
            receipts.append(native)
    require(bool(receipts), 'No checkpoints checked')
    return dict(status='PASS', scope='All local sparse checkpoints and native endpoint payloads; independent panel and switch-plane reconstruction. No claim to rerun all intervening updates.',
                checkpoint_payloads=len(receipts),
                checkpoint_panel_cases=sum(len(read_json(root/Path(row['file']).parts[0]/'trajectory.json')['panel']) for row in receipts),
                receipts=receipts,
                seconds={k:sum(x[k] for x in receipts) for k in ('load_and_hash_s','state_verify_s','inference_s')})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = json.dumps(verify(a.root), indent=2, sort_keys=True)+'\n'
    if a.output:
        a.output.write_text(result)
    else:
        print(result, end='')


if __name__ == '__main__':
    main()
