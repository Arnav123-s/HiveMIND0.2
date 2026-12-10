"""Full-window independent stock-run observer check (no patched trainer)."""
from __future__ import annotations
import argparse, json, pathlib, random, time
import torch
from training.experiments import micro_lab as lab
from training.experiments.o4_census import CONFIG, END, fingerprint, python_hash, sha, thread_config, put

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=pathlib.Path,required=True)
    p.add_argument("--out",type=pathlib.Path,required=True)
    a=p.parse_args()
    thread_config()
    # Predeclared first trajectory, not selected for its outcome.
    task,seed="add",810000
    random.seed(seed)
    start=time.monotonic()
    dest=a.out.with_suffix(".pt")
    stock=lab.run_cell(task,seed=seed,**CONFIG,
                         checkpoint_path=dest,checkpoint_step=END,
                         stop_at_checkpoint=True,state_digest=True)
    native=torch.load(dest,map_location="cpu",weights_only=True)
    observed=a.root/f"{task}-{seed}"/"native_endpoint.pt"
    if not observed.exists():
        raise RuntimeError("observed endpoint not completed")
    reference=torch.load(observed,map_location="cpu",weights_only=True)
    fields=dict(stock_fingerprint=fingerprint(native),observed_fingerprint=fingerprint(reference),
                stock_full_native_digest=lab._state_digest(native),observed_full_native_digest=lab._state_digest(reference),
                stock_python_rng=python_hash(native),observed_python_rng=python_hash(reference))
    passed=all(fields[a]==fields[b] for a,b in (
        ("stock_fingerprint","observed_fingerprint"),("stock_full_native_digest","observed_full_native_digest"),
        ("stock_python_rng","observed_python_rng")))
    put(a.out,dict(status="PASS" if passed else "FAIL",task=task,seed=seed,steps=END,
                   gamma=.98,stock=stock,**fields,stock_file_sha256=sha(dest),observed_file_sha256=sha(observed),
                   wall_seconds=time.monotonic()-start))
    assert passed
if __name__=="__main__": main()
