"""Exact raw occurrences and independent, registered Python Random tapes."""
import hashlib
import io
import json
import os
import random
import struct
import sys
import zipfile
from pathlib import Path

from . import config as c


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def hash_starts(starts):
    return sha(b"".join(struct.pack("<I", int(i)) for i in starts))


def verify_reference():
    for name, digest in c.PINNED_FILES.items():
        require(sha((c.HERE / name).read_bytes()) == digest, "K1 pin mismatch: " + name)


class Corpus:
    def __init__(self, streams, receipt):
        self.streams = streams
        self.receipt = receipt
        self.a_heldout_only = False

    def panel_starts(self, role):
        self._role(role)
        return [c.TRAIN_END + j * (c.STREAM_END - c.TRAIN_END - c.CONTEXT) // c.PANEL_SIZE
                for j in range(c.PANEL_SIZE)]

    def _role(self, role):
        require(role in ("A", "B"), "only A and B are exposed; D and the Emma suffix are reserved")

    def window(self, role, start, *, split="train"):
        self._role(role)
        require(split in ("train", "heldout"), "invalid split")
        lo, hi = (0, c.TRAIN_END) if split == "train" else (c.TRAIN_END, c.STREAM_END)
        # integer indices, including NumPy integer types, but not floats
        import operator
        start = operator.index(start)
        require(lo <= start and start + c.WIDTH <= hi, "window crosses split or document boundary")
        if role == "A" and self.a_heldout_only:
            require(split == "heldout", "A training stream released at B boundary")
            start -= c.TRAIN_END
        return self.streams[role][start:start + c.WIDTH]

    def restrict_B_stage(self):
        """Only the held-out part of A remains accessible for research probes.

        R has the frozen nine-byte reservoir; no B arm can draw A train
        windows from this corpus object. B is unchanged.
        """
        if not self.a_heldout_only:
            self.streams["A"] = self.streams["A"][c.TRAIN_END:]
            self.a_heldout_only = True

    def batch(self, role, starts, *, split="train"):
        return b"".join(self.window(role, s, split=split) for s in starts)

    def panel(self, role, ids=None):
        starts = self.panel_starts(role)
        if ids is not None:
            require(all(0 <= i < len(starts) for i in ids), "panel ID out of range")
            starts = [starts[i] for i in ids]
        return self.batch(role, starts, split="heldout")


def verified_data(manifest=None, archive=None, *, flip_archive_byte=None):
    """No normalization or source replacement; verify *before* exposing bytes."""
    manifest = Path(manifest or os.environ.get("K13_MANIFEST", c.MANIFEST))
    raw_manifest = manifest.read_bytes()
    require(sha(raw_manifest) == c.MANIFEST_SHA, "manifest SHA-256 mismatch")
    m = json.loads(raw_manifest)
    archive = archive or os.environ.get("K13_ARCHIVE")
    require(archive is not None, "provide pinned Gutenberg ZIP via K13_ARCHIVE or --archive")
    raw = Path(archive).read_bytes()
    if flip_archive_byte is not None:
        changed = bytearray(raw)
        changed[flip_archive_byte] ^= 1
        raw = bytes(changed)
    a = m["corpus"]["archive"]
    require(len(raw) == a["bytes"] and sha(raw) == a["sha256"] == c.ARCHIVE_SHA,
            "archive SHA-256/size mismatch")
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    require(blob == a["git_blob_sha1"], "archive Git blob mismatch")
    streams, members, role_receipts = {}, [], {}
    roles = {r["shard_id"]: (role, r) for role, r in m["roles"].items()}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = z.namelist()
        require(len(names) == len(set(names)), "duplicate ZIP member")
        txt = [n for n in names if n.startswith("gutenberg/") and n.endswith(".txt")]
        require(txt == [s["shard_id"] for s in m["shards_in_upstream_manifest_order"]],
                "source-member order mismatch")
        for s in m["shards_in_upstream_manifest_order"]:
            name = s["shard_id"]
            doc = z.read(name)  # ZIP CRC is checked on decompression
            digest = sha(doc)
            require(len(doc) == s["bytes"] and digest == s["sha256"] and
                    f"{z.getinfo(name).CRC:08x}" == s["zip_crc32_hex"], "member pin mismatch: " + name)
            members.append({"member": name, "bytes": len(doc), "sha256": digest})
            if name in roles:
                role, r = roles[name]
                lo, hi = r["member_range"]
                stream = doc[lo:hi]
                require(digest == r["upstream_document_sha256"] and len(doc) == r["document_bytes"]
                        and len(stream) == r["stream_bytes"] and sha(stream) == r["stream_sha256"],
                        "source/stream mismatch: " + role)
                role_receipts[role] = {"source_sha256": digest, "stream_sha256": sha(stream),
                                       "stream_bytes": len(stream), "member": name}
                if role in ("A", "B"):
                    require(lo == 0 and hi == c.STREAM_END and
                            r["train_range_stream_local"] == [0, c.TRAIN_END] and
                            r["heldout_reserve_range_stream_local"] == [c.TRAIN_END, c.STREAM_END],
                            "unregistered range: " + role)
                    streams[role] = stream
        readme = m["corpus"]["upstream_readme"]
        require(sha(z.read(readme["member"])) == readme["sha256"], "README pin mismatch")
    ab = streams["A"] + streams["B"]
    ab_pin = m["AB_source"]
    require(len(ab) == ab_pin["bytes"] and sha(ab) == ab_pin["sha256"] and
            ab_pin["document_reset_offsets"] == [0, c.STREAM_END] and ab_pin["no_inserted_separator"],
            "concatenated A+B/reset pin mismatch")
    receipt = {"manifest_sha256": sha(raw_manifest), "archive_sha256": sha(raw),
               "archive_git_blob": blob, "AB_sha256": sha(ab), "members": members,
               "roles": role_receipts, "D_used": False, "emma_suffix_used": False}
    data = Corpus(streams, receipt)
    receipt["panel_hashes"] = {r: sha(data.panel(r)) for r in ("A", "B")}
    receipt["panel_start_hashes"] = {r: hash_starts(data.panel_starts(r)) for r in ("A", "B")}
    return data


def tape(seed, role):
    return random.Random(seed + c.RNG_OFFSETS[role])


def draw_starts(rng, n=c.BATCH):
    return [rng.randrange(c.TRAIN_STARTS) for _ in range(n)]


def train_starts(seed, role="A", updates=c.A_STEPS):
    rng = tape(seed, role)
    return [i for _ in range(updates) for i in draw_starts(rng)]


class Reservoir:
    """Algorithm R over *occurrences*, then independent with-replacement draws.

    Product storage is exactly nine bytes/slot, plus RNG/bookkeeping. Fixture
    IDs are optional instrumentation only (not present in the full-run bank).
    """
    def __init__(self, seed, capacity=c.CAPACITY, *, trace_ids=False):
        self.capacity = capacity
        self.raw = bytearray(capacity * c.WIDTH)
        self.ids = [None] * capacity if trace_ids else None
        self.insert_rng, self.draw_rng = tape(seed, "insert"), tape(seed, "draw")
        self.seen = self.draw_count = 0
        self.frozen = False

    def add(self, payload, occurrence_ids=None):
        require(not self.frozen and len(payload) % c.WIDTH == 0, "invalid reservoir insert")
        n = len(payload) // c.WIDTH
        if self.ids is not None:
            require(occurrence_ids is not None and len(occurrence_ids) == n, "missing occurrence IDs")
        for i in range(n):
            k = self.seen
            slot = k if k < self.capacity else self.insert_rng.randrange(k + 1)
            if slot < self.capacity:
                self.raw[slot*c.WIDTH:(slot+1)*c.WIDTH] = payload[i*c.WIDTH:(i+1)*c.WIDTH]
                if self.ids is not None:
                    self.ids[slot] = occurrence_ids[i]
            self.seen += 1

    def freeze(self, expected):
        require(self.seen == expected and self.seen >= self.capacity, "incomplete reservoir")
        self.frozen = True

    @classmethod
    def from_frozen(cls, seed, raw, seen=c.A_STEPS * c.BATCH):
        bank = cls(seed)
        require(len(raw) == len(bank.raw), "incorrect reservoir byte size")
        bank.raw[:] = raw
        bank.seen = seen
        bank.freeze(c.A_STEPS * c.BATCH)
        return bank

    def draw(self):
        require(self.frozen, "reservoir not frozen")
        slots = [self.draw_rng.randrange(self.capacity) for _ in range(c.REPLAY_DRAW)]
        self.draw_count += len(slots)
        payload = b"".join(self.raw[i*c.WIDTH:(i+1)*c.WIDTH] for i in slots)
        ids = None if self.ids is None else [self.ids[i] for i in slots]
        return payload, slots, ids

    def receipt(self):
        return {"seen": self.seen, "capacity": self.capacity, "raw_bytes": len(self.raw),
                "raw_sha256": sha(self.raw), "draws": self.draw_count,
                "raw_python_allocation_bytes": sys.getsizeof(self.raw),
                "rng_python_allocation_bytes": sys.getsizeof(self.insert_rng)+sys.getsizeof(self.draw_rng),
                "with_replacement": True,
                "insert_rng_sha256": sha(repr(self.insert_rng.getstate()).encode()),
                "draw_rng_sha256": sha(repr(self.draw_rng.getstate()).encode())}
