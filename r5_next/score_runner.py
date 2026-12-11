"""Blinded runner: hold packet IDs; send ONLY 128-byte payloads to checker."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from checker.client import CheckerClient
from common import (RECORD_BYTES, EXPECTED_COUNTS, require, sha, digest, read_json,
                    write_new, write_json_new, json_bytes)


def packet_slice(packets, look):
    require(look in (1, 2), "invalid look")
    split = EXPECTED_COUNTS[0] * RECORD_BYTES
    return packets[:split] if look == 1 else packets[split:]


def score_increment(checker, packets, look, manifest_sha, output):
    payload = packet_slice(packets, look)
    require(len(payload) == EXPECTED_COUNTS[look-1] * RECORD_BYTES, "incomplete increment")
    decisions = bytearray()
    before = checker.calls
    for pos in range(0, len(payload), RECORD_BYTES):
        cid = payload[pos:pos+16]
        x = payload[pos+16:pos+RECORD_BYTES]
        # No ID, filename, target/side, label, bank, or other metadata sent.
        decisions.extend(cid + checker.decide(x))
    require(checker.calls - before == EXPECTED_COUNTS[look-1], "call count mismatch")
    path = output / f"decisions.look{look}.bin"
    commit = output / f"commit.look{look}.json"
    write_new(path, bytes(decisions))
    record = {"schema_version": "r5v1", "look_increment": look,
              "manifest_sha256": manifest_sha, "packets_sha256": sha(packets),
              "packet_increment_sha256": sha(payload), "records": EXPECTED_COUNTS[look-1],
              "calls_cumulative": sum(EXPECTED_COUNTS[:look]),
              "decisions_sha256": digest(path)}
    write_json_new(commit, record)
    # Durable commitment is visible before any private adjudication starts.
    return {"look_increment": look, "commit_sha256": digest(commit),
            "calls_cumulative": checker.calls}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest-sha", required=True)
    p.add_argument("--packets", type=Path, required=True)
    p.add_argument("--packets-sha", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    packets = args.packets.read_bytes()
    require(sha(packets) == args.packets_sha and
            len(packets) == RECORD_BYTES * sum(EXPECTED_COUNTS), "packets not sealed/complete")
    ids = [packets[pos:pos+16] for pos in range(0, len(packets), RECORD_BYTES)]
    require(len(set(ids)) == len(ids), "duplicated packet ID")
    args.output.mkdir(mode=0o700, exist_ok=False)
    with CheckerClient(args.manifest_sha) as checker:
        print("READY", flush=True)
        expected = 1
        for command in sys.stdin:
            command = command.strip()
            if command == "stop":
                return
            require(command == str(expected) and expected <= 2, "unexpected/repeated look")
            result = score_increment(checker, packets, expected, args.manifest_sha, args.output)
            print(json_bytes(result).decode("ascii"), end="", flush=True)
            expected += 1
        raise RuntimeError("runner closed without explicit stop")


if __name__ == "__main__":
    main()
