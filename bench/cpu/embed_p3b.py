"""Build a private, read-only P3b image for the native executable."""
import argparse
import filecmp
import hashlib
import os
from pathlib import Path
import struct
import tempfile

from checkpoint_inputs import p3b_inputs
from p3b_gate import HASHES, prepare


def generate(export, output):
    # Never import the archived runner. Pin the manifest as well as each payload.
    files, _ = p3b_inputs(export)
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        shared = Path(folder) / "shared.bin"
        prepare(export, shared)
        blocks = dict(packed=files["packed"].read_bytes(), scales=files["scales"].read_bytes(),
                      shared=shared.read_bytes())
        # Check the bytes we emit, even if a file changed during preparation.
        for key in ("packed", "scales"):
            if hashlib.sha256(blocks[key]).hexdigest() != HASHES[files[key].name]:
                raise ValueError(f"{key} changed during embedding")
        if hashlib.sha256(blocks["shared"]).hexdigest() != SHARED_SHA256:
            raise ValueError("P3b shared import mismatch")
        generated = Path(folder) / "embedded.cpp"
        with generated.open("w", encoding="ascii", newline="\n") as f:
            f.write('#include "engine.h"\n#include <stdexcept>\nnamespace {\n')
            # Fixed-size words avoid compiler-dependent string literal limits.
            for name, data in blocks.items():
                f.write(f"alignas(64) const std::uint64_t {name}[] = {{\n")
                padded = data + bytes(-len(data) % 8)
                for pos in range(0, len(padded), 128):
                    f.write("".join(f"0x{word:016x}ULL," for word, in
                                    struct.iter_unpack("<Q", padded[pos:pos+128])) + "\n")
                f.write("};\n")
            f.write("}\nvoid load_embedded(BinaryTransformerEngine& engine, const EngineConfig& cfg) {\n")
            f.write("    RamBudget image;\n    image.start(cfg.ram_cap_bytes);\n")
            f.write(f"    image.reserve({{{sum(map(len, blocks.values()))}}});\n")
            for name, data in blocks.items():
                digest = hashlib.sha256(data).hexdigest()
                f.write(f"    static_assert(sizeof({name}) >= {len(data)});\n")
                f.write(f"    if (sha256_bytes(reinterpret_cast<const std::uint8_t*>({name}), "
                        f'{len(data)}) != "{digest}")\n'
                        f'        throw std::runtime_error("Embedded {name} SHA-256 mismatch");\n')
            f.write("    engine.load_spans(\n")
            for name, data in blocks.items():
                typ = "std::uint8_t" if name == "packed" else "char"
                f.write(f"        reinterpret_cast<const {typ}*>({name}), {len(data)},\n")
            f.write("        cfg);\n}\n")
        if not output.is_file() or not filecmp.cmp(generated, output, shallow=False):
            os.replace(generated, output)


SHARED_SHA256 = "35213403b61fa59285d5e6030c61559ef6c0e62b53b9d462b75c4f00a7c7f1a3"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    generate(**vars(parser.parse_args()))
