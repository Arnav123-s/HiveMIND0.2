"""Stage pinned source files as raw JSONL, then freeze/deduplicate via prepare.

The plan is deliberately explicit about upstream revisions and exact shard paths;
no dataset substitution or moving-main URLs. Source files can be HF repo paths
or local full-text archives (arXiv and RFC), which must bear a content SHA256.
"""
import argparse
import hashlib
import gzip
import io
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from urllib.parse import quote
import json
from pathlib import Path
import re
from collections import Counter, defaultdict
sys.dont_write_bytecode = True
from . import fetch as transfer
from .prepare import clean, prepare, LANGS
from .stream import CRYPTO as CRYPTO_POOLS, sha256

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

# Keep the existing 0.1% draw; top up only undersized hash-split pools.
# 200 is ~21% of the observed 955-document crypto pool. The quarter cap
# protects training in smaller pools, including each crypto training source.
MIN_HELD_DOCS = 200
HELD_MAX_DIVISOR = 4


def document_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def top_up_held(root, result, counts):
    """Promote low-hash documents only in deficient hash-split domains.

    Crypto has one held domain but three independent training pools. Preserve
    four usable training shards per pool (where available) and cap promotions
    in each pool at a quarter of its rows. Hash-identical rows move together.
    Explicit temporal/shard-based holdouts are not modified.
    """
    for domain, pools in (("code", ("code",)), ("crypto", CRYPTO_POOLS)):
        held_files = result["held"].get(domain, [])
        train_files = {path: pool for pool in pools
                       for path in result["train"].get(pool, [])}
        total = sum(counts[path] for path in held_files) + sum(counts[path] for path in train_files)
        target = min(MIN_HELD_DOCS, max(1, total // HELD_MAX_DIVISOR))
        if not total:
            continue

        # Count distinct, usable hash-drawn documents only up to the target.
        # This also avoids scanning the large train corpus when no top-up
        # is needed. Cleaning here is a probe; prepare owns the real audit.
        held_hashes = set()
        scratch_stats, scratch_audit = Counter(), []
        for path in held_files:
            with (root / path).open(encoding="utf-8") as inp:
                for line in inp:
                    row = json.loads(line)
                    if clean(row, domain, scratch_stats, scratch_audit):
                        held_hashes.add(document_hash(row["text"]))
                    if len(held_hashes) >= target:
                        break
            if len(held_hashes) >= target:
                break
        held_count = len(held_hashes)
        if held_count >= target:
            continue

        # Only scan a deficient domain, not the entire staged corpus. Index
        # hashes (not document bodies) and all their shard occurrences.
        occurrences = defaultdict(Counter)
        usable = defaultdict(Counter)
        usable_remaining = Counter()
        remaining = {path: counts[path] for path in train_files}
        budgets = {pool: sum(counts[path] for path in train_files
                             if train_files[path] == pool) // HELD_MAX_DIVISOR
                   for pool in pools}
        for path in train_files:
            with (root / path).open(encoding="utf-8") as inp:
                for line in inp:
                    row = json.loads(line)
                    digest = document_hash(row["text"])
                    occurrences[digest][path] += 1
                    # Do not reserve a shard's last usable document merely
                    # because another raw row will be discarded by prepare.
                    if clean(row, train_files[path], scratch_stats, scratch_audit):
                        usable[digest][path] += 1
                        usable_remaining[path] += 1

        # The trainer requires four nonempty shards per pool, not one row
        # in *every* raw file. Surplus singleton shards can contribute.
        shards = Counter(train_files[path] for path in train_files if usable_remaining[path])
        min_shards = {pool: min(4, shards[pool]) for pool in pools}
        promoted = set()
        for digest in sorted(usable):
            locations = occurrences[digest]
            valid = usable[digest]
            by_pool = Counter()
            for path, n in locations.items():
                by_pool[train_files[path]] += n
            emptied = Counter(train_files[path] for path, n in valid.items()
                              if usable_remaining[path] == n)
            if any(shards[pool] - n < min_shards[pool] for pool, n in emptied.items()):
                continue
            if any(budgets[pool] < n for pool, n in by_pool.items()):
                continue
            promoted.add(digest)
            for path, n in locations.items():
                remaining[path] -= n
            for path, n in valid.items():
                usable_remaining[path] -= n
            shards.subtract(emptied)
            for pool, n in by_pool.items():
                budgets[pool] -= n
            if held_count + len(promoted) >= target:
                break

        if not promoted:
            continue
        # Match the existing raw shard naming and schema. Rewrite only shards
        # with promoted rows, keeping all other rows in their original order.
        name = f"held-{domain}-{len(held_files):06d}.jsonl"
        with (root / name).open("w", encoding="utf-8") as held:
            for path in train_files:
                if remaining[path] == counts[path]:
                    continue
                src = root / path
                tmp = src.with_suffix(".tmp")
                with src.open(encoding="utf-8") as inp, tmp.open("w", encoding="utf-8") as train:
                    for line in inp:
                        dest = held if document_hash(json.loads(line)["text"]) in promoted else train
                        dest.write(line)
                tmp.replace(src)
        result["held"][domain].append(name)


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


def source_url(source, f):
    return (f"https://huggingface.co/datasets/{source['repo']}/resolve/"
            f"{source['revision']}/{quote(f['path'], safe='/')}")


def locations(plan, root):
    """Keep even identical basenames in distinct, plan-indexed directories."""
    for key, source in plan["sources"].items():
        for i, f in enumerate(source["files"]):
            name = Path(f["path"]).name
            if not name or name in (".", ".."):
                raise ValueError("invalid source filename")
            path = root / "sources" / key / f"{i:06d}" / name
            identity = source_url(source, f) if key in HF_IDS else "local:" + f["sha256"]
            yield key, source, f, i, path, identity


@contextmanager
def workspace(output, plan, offline=False):
    """Bind a root to one ordered plan; prohibit concurrent writers."""
    import fcntl

    root = Path(output).resolve()
    kaggle = Path("/kaggle/working")
    if kaggle.is_dir() and (root == kaggle.resolve() or not root.is_relative_to(kaggle.resolve())):
        raise ValueError("staging root must be inside /kaggle/working")
    root.mkdir(parents=True, exist_ok=True)
    # Never follow an existing symlink into the read-only Kaggle filesystem.
    for directory, dirs, files in os.walk(root):
        for name in dirs + files:
            if (Path(directory) / name).is_symlink():
                raise ValueError("symlink inside staging root: " + name)
    with (root / ".stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = root / ".stage-plan.json"
        ordered = json.dumps(plan, separators=(",", ":"))
        if marker.exists():
            if json.dumps(json.loads(marker.read_text()), separators=(",", ":")) != ordered:
                raise ValueError("staging root belongs to a different ordered plan")
        else:
            if (any((root / p).exists() for p in ("prepared", "spec.json", ".stage"))
                or any(re.fullmatch(r"(train|held)-[a-z]+-[0-9]{6}\.jsonl", p.name)
                       for p in root.iterdir())):
                raise ValueError("existing staging output has no recovery metadata; choose a fresh root")
            transfer.atomic_json(marker, plan)
        hf = root / "hf"
        tmp = root / "tmp"
        cache = root / "cache"
        for path in (hf, tmp, cache):
            path.mkdir(exist_ok=True)
        settings = {
            "HF_HOME": hf, "HF_HUB_CACHE": hf/"hub", "HUGGINGFACE_HUB_CACHE": hf/"hub",
            "HF_DATASETS_CACHE": hf/"datasets", "HF_XET_CACHE": hf/"xet",
            "HF_ASSETS_CACHE": hf/"assets", "HF_MODULES_CACHE": hf/"modules",
            "HF_TOKEN_PATH": hf/"token", "XDG_CACHE_HOME": cache,
            "TMPDIR": tmp, "TEMP": tmp, "TMP": tmp, "SQLITE_TMPDIR": tmp,
        }
        if offline:
            settings.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
        old = {k: os.environ.get(k) for k in settings}
        old_tmp = tempfile.tempdir
        try:
            os.environ.update({k: str(v) for k, v in settings.items()})
            tempfile.tempdir = str(tmp)
            yield root
        finally:
            tempfile.tempdir = old_tmp
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def read_plan(plan_path):
    plan_path = Path(plan_path).resolve()
    plan = json.loads(plan_path.read_text())
    validate(plan)
    return plan_path, plan


def fetch(plan_path, output):
    plan_path, plan = read_plan(plan_path)
    with workspace(output, plan) as root:
        for key, source, f, i, path, identity in locations(plan, root):
            if key in HF_IDS:
                transfer.download(identity, path, f)
            else:
                transfer.copy_local(plan_path.parent/f["path"], path, f)
            print(f"Verified source {key}/{i}: {f['path']}", flush=True)
    return root / "sources"


def verified_sources(plan, root):
    # Preflight every input before staging; this function has no remote path.
    return [(key, source, f, i, path, transfer.verify(path, f, identity))
            for key, source, f, i, path, identity in locations(plan, root)]


def rows(k, source, f, path):
    """Read the already verified local file directly; no datasets or Hub API."""
    path = Path(path)
    if k not in HF_IDS:
        # Keep local archives' original strict JSONL parsing.
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                yield json.loads(line)
        return
    if f["path"].endswith(".parquet"):
        from pyarrow.parquet import ParquetFile
        with ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(batch_size=1024):
                yield from batch.to_pylist()
        return
    if not f["path"].endswith((".json", ".jsonl", ".json.gz", ".jsonl.gz", ".json.zst")):
        raise ValueError("unsupported data file " + f["path"])
    if path.name.endswith(".gz"):
        handle = gzip.open(path, "rt", encoding="utf-8")
    elif path.name.endswith(".zst"):
        import zstandard
        handle = io.TextIOWrapper(zstandard.open(path, "rb"), encoding="utf-8")
    else:
        handle = path.open(encoding="utf-8")
    with handle:
        first = next((line for line in handle if line.strip()), "")
        if first.lstrip().startswith("["):
            yield from json.loads(first + handle.read())
        elif first:
            yield json.loads(first)
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def checkpoint(directory, source_digest):
    """Accept only complete outputs whose content matches the receipt."""
    try:
        meta = json.loads((directory/"done.json").read_text())
        if meta["source_sha256"] != source_digest or not isinstance(meta["parts"], list):
            return None
        seen = set()
        for part in meta["parts"]:
            split, domain = part["split"], part["domain"]
            if (split not in ("train", "held") or domain not in
                ("language", "code", "math", "science", "crypto", *CRYPTO_POOLS)
                or (split, domain) in seen or type(part["count"]) is not int
                or part["count"] <= 0 or type(part["size"]) is not int
                or part["size"] <= 0 or not re.fullmatch(r"[0-9a-f]{64}", part["sha256"])):
                return None
            seen.add((split, domain))
            transfer.check(directory/f"{split}-{domain}.jsonl", part["size"], part["sha256"])
        return meta["parts"]
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return None


def stage_file(key, source, f, path, directory, source_digest):
    existing = checkpoint(directory, source_digest)
    if existing is not None:
        print(f"Skipped verified staged source {key}: {f['path']}", flush=True)
        return existing
    pending = directory.with_name(directory.name + ".partial")
    for stale in (pending, directory):
        if stale.exists():
            shutil.rmtree(stale)
    pending.mkdir(parents=True)
    counts = Counter()
    handles = {}
    try:
        for row in rows(key, source, f, path):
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
                digest=document_hash(text)
                split="held" if int(digest[:8],16)%1000==0 else "train"
            if split=="held" and domain in CRYPTO_POOLS: domain="crypto"
            dest=(split,domain)
            if dest not in handles:
                name=f"{split}-{domain}.jsonl"
                handles[dest]=(pending/name).open("w", encoding="utf-8")
            counts[dest] += 1
            handles[dest].write(json.dumps(dict(text=text,language=lang,is_code=key=="code"),ensure_ascii=False)+"\n")
    finally:
        for h in handles.values():
            h.close()
    parts = []
    for (split, domain), count in counts.items():
        part = pending/f"{split}-{domain}.jsonl"
        parts.append(dict(split=split, domain=domain, count=count,
                          size=part.stat().st_size, sha256=sha256(part)))
    transfer.atomic_json(pending/"done.json", dict(source_sha256=source_digest, parts=parts))
    pending.replace(directory)
    print(f"Staged source {key}: {f['path']}", flush=True)
    return parts


def completed_manifest(root, signature):
    """Check the published result, not just the existence of a manifest."""
    manifest = root/"prepared"/"manifest.json"
    try:
        meta = json.loads((root/".stage"/"final.json").read_text())
        if meta["checkpoints"] != signature:
            return None
        if sha256(root/"spec.json") != meta["spec_sha256"] or sha256(manifest) != meta["manifest_sha256"]:
            return None
        for name, part in meta["raw"].items():
            if not re.fullmatch(r"(train|held)-[a-z]+-[0-9]{6}\.jsonl", name):
                return None
            transfer.check(root/name, part["size"], part["sha256"])
        result = json.loads(manifest.read_text())
        for split in ("train", "held"):
            for shards in result[split].values():
                for shard in shards:
                    if sha256(manifest.parent/shard["path"]) != shard["sha256"]:
                        return None
        return manifest
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        return None


def finalize(root, plan, files):
    """Reassemble in original order, then run the unchanged global transforms.

    Top-up replaces files, so hard links avoid copying immutable checkpoints.
    A killed finalization is rebuilt from those untouched checkpoints.
    """
    work = root/".stage"/"finalizing"
    if work.exists():
        shutil.rmtree(work)
    signature = hashlib.sha256(json.dumps([parts for _, parts in files]).encode()).hexdigest()
    if manifest := completed_manifest(root, signature):
        print("Skipped verified finalized corpus", flush=True)
        return manifest
    work.mkdir(parents=True)
    result = {"fixture":False,"sources":plan["sources"],"train":defaultdict(list),"held":defaultdict(list)}
    used = defaultdict(int)
    counts = Counter()
    raw_sources = {}
    for directory, parts in files:
        for part in parts:
            split, domain = part["split"], part["domain"]
            dest = (split, domain)
            n = used[dest]
            used[dest] += 1
            name = f"{split}-{domain}-{n:06d}.jsonl"
            source = directory/f"{split}-{domain}.jsonl"
            os.link(source, work/name)
            raw_sources[name] = (source, part)
            result[split][domain].append(name)
            counts[name] = part["count"]
    top_up_held(work, result, counts)
    spec = work/"spec.json"
    spec.write_text(json.dumps(result, indent=2))
    manifest = prepare(spec, work/"prepared")
    # Reuse the verified checkpoint hash for unmodified hard links.
    raw = {}
    for p in work.glob("*.jsonl"):
        source, part = raw_sources.get(p.name, (None, None))
        raw[p.name] = dict(size=p.stat().st_size,
                           sha256=part["sha256"] if source and p.samefile(source) else sha256(p))
    receipt = dict(checkpoints=signature, spec_sha256=sha256(spec),
                   manifest_sha256=sha256(manifest), raw=raw)
    # Publish the manifest directory last. Only remove our reserved outputs.
    if (root/"prepared").exists():
        shutil.rmtree(root/"prepared")
    for p in root.glob("*.jsonl"):
        if re.fullmatch(r"(train|held)-[a-z]+-[0-9]{6}\.jsonl", p.name):
            p.unlink()
    for p in work.iterdir():
        if p.name != "prepared":
            p.replace(root/p.name)
    (work/"prepared").replace(root/"prepared")
    work.rmdir()
    transfer.atomic_json(root/".stage"/"final.json", receipt)
    return root/"prepared"/"manifest.json"


def stage(plan_path, output):
    _, plan = read_plan(plan_path)
    with workspace(output, plan, offline=True) as root:
        files = []
        for key, source, f, i, path, meta in verified_sources(plan, root):
            directory = root/".stage"/"files"/key/f"{i:06d}"
            parts = stage_file(key, source, f, path, directory, meta["sha256"])
            files.append((directory, parts))
        return finalize(root, plan, files)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("phase", choices=("fetch", "stage"))
    ap.add_argument("plan")
    ap.add_argument("root")
    a=ap.parse_args()
    print((fetch if a.phase == "fetch" else stage)(a.plan,a.root))
