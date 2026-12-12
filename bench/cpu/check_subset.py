"""Build a tiny deterministic two-layer checkpoint for check_subset.cpp."""
import hashlib
import json
from pathlib import Path
import random
import struct
import subprocess
import tempfile


def check(d):
    rng = random.Random(507)
    layers, ctx = 2, 49
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        weights = bytearray()
        scales = {}
        for i, (n, k) in enumerate([(3*d, d), (d, d), (4*d, d), (d, 4*d)] * layers):
            weights.extend(rng.randbytes(n*k//8))
            scales[f"layer_{i}_shape"] = [n, k]
            scales[f"layer_{i}_alpha"] = [rng.uniform(0.01, 0.08) for _ in range(n)]
            scales[f"layer_{i}_beta"] = [-0.49 * a for a in scales[f"layer_{i}_alpha"]]
        scales["packed_sha256"] = hashlib.sha256(weights).hexdigest()
        (root / "packed.bin").write_bytes(weights)
        (root / "scales.json").write_text(json.dumps(scales))
        # Swap the input widths of two equal-height projections. The file size,
        # all scale counts and the packed weight checksum remain valid.
        scales["layer_1_shape"], scales["layer_3_shape"] = scales["layer_3_shape"], scales["layer_1_shape"]
        (root / "bad_shapes.json").write_text(json.dumps(scales))
        with (root / "shared.bin").open("wb") as stream:
            stream.write(b"HMP3SH01" + struct.pack("<5I", 256, d, layers, 2, ctx))
            for _ in range(256 * d):
                stream.write(struct.pack("<f", rng.uniform(-0.3, 0.3)))
            for _ in range(2 * layers + 1):
                stream.write(struct.pack("<f", 1.0) * d + bytes(4 * d))
        binary = Path(__file__).resolve().with_name("check_subset")
        subprocess.run([binary, str(d)], cwd=root, check=True)


if __name__ == "__main__":
    check(128)
    check(192)  # Valid GEMM shape, but not divisible by the 128-row LUT tile.
