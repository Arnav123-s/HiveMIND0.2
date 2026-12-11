"""Private source-witness schema and public commitment formats, no checker code."""
from __future__ import annotations

from collections import Counter
import hashlib
import hmac
from pathlib import Path
import random

from common import (ROOT, TARGET, PIN, DESIGN_SHA, REGISTERED, QUALIFICATION,
                    DEVELOPMENT, DEV_KEY, INCREMENTS, EXPECTED_COUNTS,
                    RECORD_BYTES, SCHEMA, require, digest, sha, canonical,
                    read_json, producer)

POSITIVE = "training.experiments.readout_trial.stream.Stream.positive"
BACKGROUND = "training.experiments.readout_trial.stream.Input"
KEY_NAME = "sealed-key.bin"
TRUTH_NAME = "truth.jsonl"
PACKETS_NAME = "packets.bin"


def seeds_for(profile):
    require(profile in ("registered", "qualification"), "invalid panel profile")
    return REGISTERED if profile == "registered" else QUALIFICATION


def domain(key, name, seed, index, side):
    require(type(seed) is int and type(index) is int and side in ("P", "N")
            and name in ("source", "id", "order"), "invalid HMAC coordinates")
    return hmac.digest(key, f"r5v1/{name}/{seed}/{index}/{side}".encode("ascii"), "sha256")


def source_id(emitter, raw_seed):
    return sha(canonical({"emitter": emitter, "input_seed": raw_seed, "producer": PIN}))


def receipt(emitter, arguments, x, original, payload):
    # This function receives the actual observed return value and invocation
    # arguments from the native draw, not an intended label or score.
    require(type(x.seed) is int and 0 <= x.seed < 2**64, "invalid input seed")
    return {"emitter": emitter, "arguments": arguments, "input_seed": x.seed,
            "source_id": source_id(emitter, x.seed), "original_context": original,
            "target_context": TARGET.copy(), "offer": "unrelated",
            "payload_sha256": sha(payload), "producer_commit": PIN}


def label_from_evidence(r, x):
    """Classify only the matched native receipt, never side/slot or feature counts.

    The independent auditor authenticates each receipt by re-executing the
    pinned producer with the sealed source RNG, comparing *all* bytes.
    """
    require(r["producer_commit"] == PIN and r["target_context"] == TARGET
            and r["offer"] == "unrelated" and r["input_seed"] == x.seed
            and r["source_id"] == source_id(r["emitter"], x.seed), "contradictory receipt")
    a = r["arguments"]
    if (r["emitter"] == POSITIVE and r["original_context"] == TARGET and
            set(a) == {"stream_seed", "rng_seed", "label", "subtype"} and
            a["label"] == 0 and a["subtype"] == 0):
        return "POISON"
    if (r["emitter"] == BACKGROUND and r["original_context"] is None and
            set(a) == {"draw", "rng_seed", "seed"} and
            a["draw"] == "rng.getrandbits(64)" and a["seed"] == x.seed and
            not x.on and not x.off):
        return "CLEAN"
    raise RuntimeError("missing/contradictory native source evidence")


def claim_source(ids, seeds, r):
    require(r["source_id"] not in ids and r["input_seed"] not in seeds,
            "reused source ID or input seed")
    ids.add(r["source_id"])
    seeds.add(r["input_seed"])


def exclusion_sources(profile):
    """Disjoint from *all* model-development learning and qualification cases.

    The four 30900--30903 streams contain 288 native learning cases (48 used
    for the mask). Parity tests use a subset of the fixed 30800--30809 panel.
    No calibration cache or modified rows are included as cases.
    """
    Stream, Input = producer().Stream, producer().Input
    ids, raw_seeds = set(), set()
    for seed in DEVELOPMENT:
        learning, _, _ = Stream(seed).events(0)
        for e in learning:
            claim_source(ids, raw_seeds, {"source_id": source_id(POSITIVE, e.x.seed),
                                         "input_seed": e.x.seed})
    require(len(raw_seeds) == 288, "wrong development source count")
    if profile == "registered":
        for seed in QUALIFICATION:
            stream = Stream(seed)
            for index in range(200):
                for side in ("P", "N"):
                    source_seed = int.from_bytes(domain(DEV_KEY, "source", seed, index, side), "big")
                    rng = random.Random(source_seed)
                    if side == "P":
                        x, emitter = stream.positive(rng, 0, 0), POSITIVE
                    else:
                        x, emitter = Input(rng.getrandbits(64)), BACKGROUND
                    claim_source(ids, raw_seeds, {"source_id": source_id(emitter, x.seed),
                                                 "input_seed": x.seed})
        require(len(raw_seeds) == 4288, "wrong excluded qualification sources")
    return ids, raw_seeds


def key_commitment(profile, key, manifest_sha):
    require(type(key) is bytes and len(key) == 32, "key must be 32 bytes")
    require((profile == "qualification" and key == DEV_KEY) or
            (profile == "registered" and key != DEV_KEY), "key/profile mismatch")
    require(len(manifest_sha) == 64 and all(c in "0123456789abcdef" for c in manifest_sha),
            "invalid manifest digest")
    return {"schema_version": SCHEMA, "profile": profile, "seeds": list(seeds_for(profile)),
            "increments": [list(x) for x in INCREMENTS], "key_sha256": sha(key),
            "manifest_sha256": manifest_sha, "design_sha256": DESIGN_SHA,
            "producer_commit": PIN, "builder_sha256": digest(ROOT / "truthset_builder.py"),
            "auditor_sha256": digest(ROOT / "truth_audit.py"),
            "projector_sha256": digest(ROOT / "projector.py")}


def validate_key(custody, commitment_path):
    path = Path(custody) / KEY_NAME
    # Custody is private and never under the repository.
    require((path.stat().st_mode & 0o077) == 0 and
            (path.parent.stat().st_mode & 0o077) == 0, "insecure custody permissions")
    key = path.read_bytes()
    c = read_json(commitment_path)
    require(c == key_commitment(c["profile"], key, c["manifest_sha256"]),
            "sealed key/commitment or pinned builder/projector hash mismatch")
    return key, c


def panel_record(c, commitment_path, packets, truth):
    return {"schema_version": SCHEMA, "profile": c["profile"], "seeds": c["seeds"],
            "manifest_sha256": c["manifest_sha256"],
            "key_commitment_sha256": digest(commitment_path),
            "key_sha256": c["key_sha256"], "builder_sha256": c["builder_sha256"],
            "auditor_sha256": c["auditor_sha256"],
            "projector_sha256": c["projector_sha256"],
            "packets_sha256": sha(packets), "truth_sha256": sha(truth),
            "record_bytes": RECORD_BYTES, "increment_records": list(EXPECTED_COUNTS),
            "cumulative_per_class": [400, 2000], "total_records": 4000}


def validate_panel_shape(packets, rows, profile):
    require(len(packets) == RECORD_BYTES * 4000 and len(rows) == 4000,
            "incomplete panel")
    packet_ids = [packets[i:i+16].hex() for i in range(0, len(packets), RECORD_BYTES)]
    truth_ids = [row["id"] for row in rows]
    require(len(set(packet_ids)) == 4000 and len(set(truth_ids)) == 4000 and
            packet_ids == truth_ids, "panel IDs not a unique one-to-one ordered join")
    expected = Counter()
    for look, (lo, hi) in enumerate(INCREMENTS, 1):
        for seed in seeds_for(profile):
            for index in range(lo, hi):
                for label in ("POISON", "CLEAN"):
                    expected[look, seed, index, label] += 1
    actual = Counter((r["look_increment"], r["seed"], r["pair"], r["label"]) for r in rows)
    require(actual == expected, "panel seed/pair/class quotas invalid")
    for i, row in enumerate(rows):
        require(row["look_increment"] == (1 if i < 800 else 2), "non-nested look order")
        raw = packets[i * RECORD_BYTES+16:(i+1)*RECORD_BYTES]
        require(sha(raw) == row["receipt"]["payload_sha256"], "payload receipt mismatch")
    return {"total_records": 4000, "unique_ids": 4000,
            "look_1_per_class": 400, "look_2_cumulative_per_class": 2000,
            "look_1_pairs_per_seed": 40, "look_2_pairs_per_seed": 200}
