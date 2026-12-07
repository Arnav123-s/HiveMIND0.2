"""Tiny offline five-domain fixture, never accepted by pilot/full."""
import json
from pathlib import Path
import sys

from .prepare import prepare
from .stream import DOMAINS, CRYPTO

def main(root):
    root=Path(root); root.mkdir(parents=True,exist_ok=False)
    spec={"fixture":True,"sources":{"kind":"synthetic fixture, not a corpus sample"},"train":{},"held":{}}
    prompts={
        "language":"A river winds through a valley where birds gather in the morning.",
        "code":"def add(a, b):\n    return a + b",
        "math":"A prime number has exactly two positive divisors. Consider an example.",
        "science":"Plants use light energy to convert carbon dioxide and water into sugars.",
        "crypto":"A digital signature supports authenticity and integrity of a message.",
        "arxiv":"A proof describes the security definition of a signature scheme.",
        "rfc":"The protocol specifies a public key format and verification procedure.",
        "applied":"A library provides safe public-key signature verification."}
    for split,keys in (("train",(*DOMAINS[:-1],*CRYPTO)),("held",DOMAINS)):
        for key in keys:
            paths=[]
            for i in range(4 if split=="train" else 1):
                path=root/f"{split}-{key}-{i}.jsonl"
                with path.open("w") as f:
                    for j in range(8 if split=="train" else 2):
                        row={"text":f"{split} {key} {i} {j}. "+prompts[key],"language":"Python"}
                        if key=="rfc" and j==0:
                            row["text"]+=" "+("ab"*40)+" test vector example."
                        f.write(json.dumps(row)+"\n")
                paths.append(path.name)
            spec[split][key]=paths
    p=root/"spec.json"; p.write_text(json.dumps(spec))
    print(prepare(p,root/"prepared"))

if __name__=="__main__": main(sys.argv[1])
