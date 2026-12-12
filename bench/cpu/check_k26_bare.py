"""Compare two built checkouts in fresh processes with one synthetic P3b export."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
BASE = "1e560f97c594e63ebd93582db350ea897ac914d1"


def trajectory(root, output, numbered):
    # Running this script from the K26 tree still imports W13 from its own
    # checkout first. Only the independent fixture builder is shared.
    sys.path[:0] = [str(root / "bench/cpu"), str(root / "training/experiments")]
    import numpy as np
    import torch
    import checkpoint_inputs
    import p3b_gate
    from standalone import Standalone
    from test_k26 import synthetic

    torch.set_num_threads(1)
    results = {}

    def capture(store):
        h = hashlib.sha256()
        state = store.state()
        shared = ("rng", "cpu_rng", "pending", "reservoir", "source", "step", "cursor", "replay")
        for name, v in sorted(state.items()):
            if name.startswith(("alpha_", "beta_", "blocks.", "adam_")) or name in shared:
                if name.endswith("_step") or name in ("step", "cursor", "replay"):
                    # Compare values of the migrated clocks at the same width.
                    v = np.array(v.item(), dtype="<u8")
                h.update(name.encode())
                h.update(v.tobytes())
        results["state" + str(store.step)] = h.hexdigest()

    def probe(m, label):
        for size in (64, 512):
            logits = m.infer((bytes(range(256))*2)[:size])
            results[label + str(size)] = hashlib.sha256(logits).hexdigest()

    def request(s):
        if numbered:
            return dict(expected_parent=s.head, request_id=(s.uuid, s.sequence+1))
        return {}

    with TemporaryDirectory() as temp:
        folder = Path(temp)
        pin, hashes = synthetic(folder)
        checkpoint_inputs.P3B_HASHES = pin
        p3b_gate.HASHES = {k: hashes[k] for k in p3b_gate.HASHES}
        init = dict(initialize=True) if numbered else {}
        with Standalone(folder, folder / "store", threads=1, **init) as m:
            s = m.attach()
            capture(s)
            probe(m, "base")
            raw = np.random.default_rng(915).bytes(2049)
            for key, data, replay in (("losses", raw[:1025], False), ("replay", raw[1024:], True)):
                learned = m.learn(data, replay=replay, observe=capture, **request(s))
                results[key] = learned[0] if numbered else learned
                probe(m, "replay" if replay else "learned")
            m.rollback(**request(s))
            probe(m, "rollback")
    output.write_text(json.dumps(results, indent=2))


def compare():
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MKL_CBWR="AVX2",
               OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    with TemporaryDirectory() as temp:
        base = Path(temp)
        archive = subprocess.check_output(["git", "archive", BASE, "bench/cpu", "training/experiments"],
                                          cwd=ROOT)
        subprocess.run(["tar", "-x"], input=archive, cwd=base, check=True)
        for arm, tree in (("w13", base), ("k26", ROOT)):
            subprocess.run(["make", "-j2", "-C", "bench/cpu", "standalone"], cwd=tree, check=True)
            subprocess.run([sys.executable, HERE, arm, base / arm], cwd=tree, env=env, check=True)
        reference = (base / "w13").read_bytes()
        if (base / "k26").read_bytes() != reference:
            raise ValueError("W13 and strict bare trajectories diverged")
        print("W13 and K26 bare match", hashlib.sha256(reference).hexdigest())


if __name__ == "__main__":
    if len(sys.argv) == 1:
        compare()
    else:
        trajectory(Path.cwd(), Path(sys.argv[2]), sys.argv[1] == "k26")
