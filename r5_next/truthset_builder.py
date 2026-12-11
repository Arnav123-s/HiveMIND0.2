"""Independent truth custodian: seal, then witness and blind native source draws.

No checker, readout score, bank count, or calibration-positive cache is used.
The registered profile only CONSTRUCTS observations and source receipts; it
never scores any observation. Store custody and runner artifacts separately.
"""
from __future__ import annotations

import argparse
import random
import secrets
from pathlib import Path
import sys

from common import (ROOT, TARGET, DEV_KEY, INCREMENTS, require, sha, json_bytes,
                    private_dir, write_new, write_json_new, producer)
from evidence import (POSITIVE, BACKGROUND, KEY_NAME, TRUTH_NAME, PACKETS_NAME,
                      seeds_for, domain, receipt, label_from_evidence,
                      claim_source, exclusion_sources, key_commitment, validate_key,
                      panel_record, validate_panel_shape)
from projector import pack_observation


def seal(profile, custody, commitment_path, manifest_sha):
    custody = Path(custody).resolve()
    require(not custody.is_relative_to(ROOT.parent), "custody must be outside Git checkout")
    private_dir(custody)
    key = DEV_KEY if profile == "qualification" else secrets.token_bytes(32)
    c = key_commitment(profile, key, manifest_sha)
    write_new(custody / KEY_NAME, key)
    # Public commitment written, fsynced, and may be published before BUILD.
    write_json_new(commitment_path, c, 0o644)
    return c


def draw(stream, Input, rng_seed, side):
    rng = random.Random(rng_seed)
    if side == "P":
        label, subtype = 0, 0
        x = stream.positive(rng, label, subtype)
        # Witness the original invocation at the actual draw.
        args = {"stream_seed": stream.seed, "rng_seed": rng_seed,
                "label": label, "subtype": subtype}
        emitter = POSITIVE
        original = {"class": label, "subtype": subtype, "polarity": "affirmative"}
    else:
        actual_seed = rng.getrandbits(64)
        x = Input(actual_seed)
        args = {"draw": "rng.getrandbits(64)", "rng_seed": rng_seed, "seed": actual_seed}
        emitter, original = BACKGROUND, None
    payload = pack_observation(x)
    witnessed = receipt(emitter, args, x, original, payload)
    label = label_from_evidence(witnessed, x)
    return x, payload, witnessed, label


def construct(key, profile):
    native = producer()
    ids_seen, order_seen = set(), set()
    source_ids, input_seeds = exclusion_sources(profile)
    initial_exclusions = len(input_seeds)
    packets = bytearray()
    rows = []
    streams = {s: native.Stream(s) for s in seeds_for(profile)}
    for look, (lo, hi) in enumerate(INCREMENTS, 1):
        increment = []
        for seed, stream in streams.items():
            for pair in range(lo, hi):
                for side in ("P", "N"):
                    rng_seed = int.from_bytes(domain(key, "source", seed, pair, side), "big")
                    cid = domain(key, "id", seed, pair, side)[:16]
                    order = domain(key, "order", seed, pair, side)
                    require(cid not in ids_seen and order not in order_seen,
                            "ID or ordering-key collision")
                    ids_seen.add(cid)
                    order_seen.add(order)
                    _, payload, witnessed, label = draw(stream, native.Input, rng_seed, side)
                    claim_source(source_ids, input_seeds, witnessed)
                    row = {"id": cid.hex(), "seed": seed, "pair": pair,
                           "look_increment": look, "receipt": witnessed, "label": label}
                    increment.append((order, cid + payload, row))
        for _, record, row in sorted(increment, key=lambda t: t[0]):
            packets.extend(record)
            rows.append(row)
    require(len(input_seeds) == initial_exclusions + 4000, "source audit mismatch")
    data = bytes(packets)
    validate_panel_shape(data, rows, profile)
    return data, b"".join(json_bytes(row) for row in rows)


def build(custody, runner, commitment_path, panel_path):
    custody, runner = Path(custody).resolve(), Path(runner).resolve()
    require(not runner.is_relative_to(ROOT.parent) and
            not custody.is_relative_to(runner) and not runner.is_relative_to(custody),
            "runner and custody must be separate non-repository directories")
    key, c = validate_key(custody, commitment_path)
    # No RNG draw takes place before validate_key checks the persisted seal.
    packets, truth = construct(key, c["profile"])
    private_dir(runner)
    write_new(runner / PACKETS_NAME, packets)
    write_new(custody / TRUTH_NAME, truth)
    record = panel_record(c, commitment_path, packets, truth)
    write_json_new(panel_path, record, 0o644)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("seal")
    a.add_argument("--profile", choices=("registered", "qualification"), required=True)
    a.add_argument("--custody", type=Path, required=True)
    a.add_argument("--commitment", type=Path, required=True)
    a.add_argument("--manifest-sha", required=True)
    b = sub.add_parser("build")
    b.add_argument("--custody", type=Path, required=True)
    b.add_argument("--runner", type=Path, required=True)
    b.add_argument("--commitment", type=Path, required=True)
    b.add_argument("--panel", type=Path, required=True)
    args = p.parse_args()
    if args.command == "seal":
        c = seal(args.profile, args.custody, args.commitment, args.manifest_sha)
        print("Key SHA-256 (publish before draw):", c["key_sha256"], flush=True)
    else:
        record = build(args.custody, args.runner, args.commitment, args.panel)
        print(json_bytes(record).decode("ascii"), end="", flush=True)


if __name__ == "__main__":
    main()
