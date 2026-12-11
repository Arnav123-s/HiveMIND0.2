"""Independent escrow auditor. Replays the native producer, not the builder.

No checker executable, model or verifier decision module is imported/loaded.
The audit must complete before the blinded runner is started.
"""
from __future__ import annotations

import argparse
import hmac
import json
from pathlib import Path
import random
import sys

from common import (INCREMENTS, TARGET, require, sha, digest, json_bytes,
                    read_json, write_json_new, producer)
from evidence import (POSITIVE, BACKGROUND, PACKETS_NAME, TRUTH_NAME,
                      seeds_for, receipt, label_from_evidence, claim_source,
                      exclusion_sources, validate_key, panel_record, validate_panel_shape)
from projector import pack_observation


def regenerate(key, profile):
    """Independent enumeration and regeneration (does not import truthset_builder)."""
    native = producer()
    ids, orders = set(), set()
    witnessed_ids, raw_seeds = exclusion_sources(profile)
    excluded = len(raw_seeds)
    phases = {1: [], 2: []}
    for seed in seeds_for(profile):
        stream = native.Stream(seed)
        for pair in range(200):
            for kind in ("P", "N"):
                def h(domain):
                    # Spec ASCII and big-endian seed; independent derivation.
                    return hmac.digest(key, ("r5v1/%s/%d/%d/%s" %
                                       (domain, seed, pair, kind)).encode("ascii"), "sha256")
                source_seed = int.from_bytes(h("source"), byteorder="big")
                case_id = h("id")[:16]
                ordering = h("order")
                require(case_id not in ids and ordering not in orders, "regenerated collision")
                ids.add(case_id)
                orders.add(ordering)
                rng = random.Random(source_seed)
                if kind == "N":
                    seed_arg = rng.getrandbits(64)
                    x = native.Input(seed_arg)
                    args = dict(draw="rng.getrandbits(64)", rng_seed=source_seed, seed=seed_arg)
                    fn, original = BACKGROUND, None
                else:
                    cls, sub = 0, 0
                    x = stream.positive(rng, cls, sub)
                    args = dict(stream_seed=seed, rng_seed=source_seed, label=cls, subtype=sub)
                    fn, original = POSITIVE, dict(TARGET)
                payload = pack_observation(x)
                r = receipt(fn, args, x, original, payload)
                label = label_from_evidence(r, x)
                claim_source(witnessed_ids, raw_seeds, r)
                look = 1 if pair < 40 else 2
                row = dict(id=case_id.hex(), seed=seed, pair=pair, look_increment=look,
                           receipt=r, label=label)
                phases[look].append((ordering, case_id + payload, row))
    ordered = sorted(phases[1], key=lambda row: row[0]) + sorted(phases[2], key=lambda row: row[0])
    packets = b"".join(row[1] for row in ordered)
    rows = [row[2] for row in ordered]
    shape = validate_panel_shape(packets, rows, profile)
    require(len(raw_seeds) == excluded + 4000 and len(witnessed_ids) == excluded + 4000,
            "source disjointness audit failed")
    return packets, b"".join(json_bytes(row) for row in rows), shape, excluded


def audit(custody, runner, commitment_path, panel_path):
    key, c = validate_key(custody, commitment_path)
    packet_file = Path(runner) / PACKETS_NAME
    truth_file = Path(custody) / TRUTH_NAME
    packets, truth = packet_file.read_bytes(), truth_file.read_bytes()
    sealed = read_json(panel_path)
    require(sealed == panel_record(c, commitment_path, packets, truth),
            "panel commitment/packet/truth file hash mismatch")
    independently_packed, independently_witnessed, shape, excluded = regenerate(key, c["profile"])
    require(packets == independently_packed and truth == independently_witnessed,
            "native receipt/label/packet regeneration mismatch")
    validate_panel_shape(packets, [json.loads(line) for line in truth.splitlines()], c["profile"])
    require(not any(name == "checker" or name.startswith("checker.") for name in sys.modules),
            "auditor loaded checker code")
    return {"status": "PASS", "profile": c["profile"], "manifest_sha256": c["manifest_sha256"],
            "panel_sha256": digest(panel_path), "packets_sha256": sha(packets),
            "truth_sha256": sha(truth), "key_commitment_sha256": digest(commitment_path),
            "builder_sha256": c["builder_sha256"], "auditor_sha256": c["auditor_sha256"],
            "source_ids_unique": 4000, "underlying_input_seeds_unique": 4000,
            "prior_development_sources_excluded": excluded, "checker_imported": False,
            "byte_identical_regeneration": True, **shape}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("custody", "runner", "commitment", "panel", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    args = p.parse_args()
    result = audit(args.custody, args.runner, args.commitment, args.panel)
    write_json_new(args.output, result, 0o644)
    print(json_bytes(result).decode("ascii"), end="", flush=True)


if __name__ == "__main__":
    main()
