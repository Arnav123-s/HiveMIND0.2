"""Stage pinned source files as raw JSONL, then freeze/deduplicate via prepare.

The plan is deliberately explicit about upstream revisions and exact shard paths;
no dataset substitution or moving-main URLs. Source files can be HF repo paths
or local full-text archives (arXiv and RFC), which must bear a content SHA256.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
from collections import defaultdict
from .prepare import prepare, LANGS
from .stream import sha256

HF_IDS = {
    "edu":"HuggingFaceFW/fineweb-edu",
    "code":"codeparrot/github-code",
    "math":"HuggingFaceTB/finemath",
    "science":"allenai/peS2o",
}
CRYPTO = re.compile(r"\b(cryptograph\w*|digital signatures?|public.key|private.key|"
                    r"authenticated encryption|key exchange|message authentication|"
                    r"elliptic curve|cryptographic hash)\b",re.I)
EXT = {".py":"python",".c":"c",".h":"c",".cc":"c++",".cpp":"c++",
       ".cxx":"c++",".hpp":"c++",".rs":"rust",".sh":"shell",".bash":"shell"}

def text_of(row):
    for k in ("text","content","code"):
        if isinstance(row.get(k),str): return row[k]
    raise ValueError("source must provide document text/content/code")

def validate(plan):
    src=plan["sources"]
    required=set(HF_IDS)|{"arxiv","rfc"}
    if set(src)!=required:
        missing=", ".join(sorted(required-set(src))) or "none"
        unexpected=", ".join(sorted(set(src)-required)) or "none"
        raise ValueError(f"expected six sources; missing: {missing}; unexpected: {unexpected}")
    for k, repo in HF_IDS.items():
        if src[k]["repo"]!=repo or not re.fullmatch(r"[0-9a-f]{40}",src[k]["revision"]):
            raise ValueError(f"{k}: expected upstream repo and exact commit SHA")
        if not src[k]["files"]: raise ValueError("empty source "+k)
    for k in ("arxiv","rfc"):
        if not src[k]["files"]: raise ValueError("empty source "+k)
        for f in src[k]["files"]:
            if not f.get("sha256"): raise ValueError("local archive requires content digest")
    edu=src["edu"]["files"]
    ids=[]
    for f in edu:
        # FineWeb-Edu's actual sample/10BT paths encode the shard in NNN,
        # not the trailing part number. Also accept the explicit four-digit
        # sample-10BT/train layout, without allowing unrelated configs.
        m=re.fullmatch(r"(?:sample/10BT/([0-9]{3})_00000|sample-10BT/train/([0-9]{4}))\.parquet",f["path"])
        if not m: raise ValueError("edu shard naming/config")
        n=int(m.group(1) or m.group(2)); ids.append(n)
        if f["split"]!=("held" if n==13 else "train"):
            raise ValueError("edu held shard must be 013")
    if sorted(ids)!=list(range(14)): raise ValueError("edu must include shards 000..013")
    math=src["math"]["files"]
    names=sorted(f["path"] for f in math)
    if any("finemath-4plus" not in n for n in names) or len(set(names))!=len(names):
        raise ValueError("finemath-4plus files required")
    if [f["path"] for f in math if f["split"]=="held"]!=[names[-1]]:
        raise ValueError("math final shard must be held")
    if any(f["split"] not in ("train","held") for f in math): raise ValueError("math split")
    for f in src["science"]["files"]:
        if "v2" not in f["path"] or f["split"] not in ("train","held"):
            raise ValueError("science v2 split")
        if f["split"]=="held" and "val" not in f["path"].lower():
            raise ValueError("science official temporal validation path required")
    for k in ("code","arxiv","rfc"):
        if any(f.get("split","hash")!="hash" for f in src[k]["files"]):
            raise ValueError(f"{k}: use document-hash held split")


def rows(k,source,f,base):
    if k in HF_IDS:
        from datasets import load_dataset
        # hf:// is revision-pinned; actual file names chosen from upstream listing.
        path=f["path"]
        fmt="parquet" if path.endswith(".parquet") else "json"
        if fmt=="json" and not path.endswith((".json",".jsonl",".json.gz",".jsonl.gz",".json.zst")):
            raise ValueError("unsupported data file "+path)
        url=f"hf://datasets/{source['repo']}@{source['revision']}/{path}"
        yield from load_dataset(fmt,data_files=[url],split="train",streaming=True)
    else:
        p=base/f["path"]
        if sha256(p)!=f["sha256"]: raise RuntimeError("source digest mismatch "+str(p))
        with p.open() as handle:
            for line in handle: yield json.loads(line)


def stage(plan_path,output):
    plan_path=Path(plan_path); plan=json.loads(plan_path.read_text()); validate(plan)
    root=Path(output); root.mkdir(parents=True,exist_ok=False)
    result={"fixture":False,"sources":plan["sources"],"train":defaultdict(list),"held":defaultdict(list)}
    used=defaultdict(int)
    for key,source in plan["sources"].items():
        for f in source["files"]:
            handles={}
            try:
                for row in rows(key,source,f,plan_path.parent):
                    text=text_of(row); lang=""
                    if key=="code":
                        lang=str(row.get("language") or EXT.get(Path(row.get("path","")).suffix.lower(),"")).lower()
                        if lang not in LANGS: continue
                        # The sole applied-crypto source is this same pinned
                        # code corpus; route matching rows rather than duplicate them.
                        domain="applied" if CRYPTO.search(str(row.get("path",""))+" "+text[:4000]) else "code"
                    elif key=="arxiv":
                        if "cs.CR" not in str(row.get("categories",row.get("category",""))) or not CRYPTO.search(text):
                            continue
                        domain="arxiv"
                    elif key=="rfc": domain="rfc"
                    else: domain={"edu":"language","math":"math","science":"science"}[key]
                    split=f.get("split","hash")
                    if split=="hash":
                        split="held" if int(hashlib.sha256(text.encode()).hexdigest()[:8],16)%1000==0 else "train"
                    if split=="held" and domain in ("arxiv","rfc","applied"): domain="crypto"
                    dest=(split,domain)
                    if dest not in handles:
                        n=used[dest]; used[dest]+=1
                        name=f"{split}-{domain}-{n:06d}.jsonl"
                        handles[dest]=(root/name).open("w")
                        result[split][domain].append(name)
                    handles[dest].write(json.dumps(dict(text=text,language=lang,is_code=key=="code"),ensure_ascii=False)+"\n")
            finally:
                for h in handles.values(): h.close()
    spec=root/"spec.json"; spec.write_text(json.dumps(result,indent=2))
    return prepare(spec,root/"prepared")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("plan"); ap.add_argument("output")
    a=ap.parse_args(); print(stage(a.plan,a.output))
