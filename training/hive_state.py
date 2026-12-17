"""Save private local hive state, or restore a local archive with a trusted SHA-256.

  python training/hive_state.py pack [file]
  python training/hive_state.py save
  python training/hive_state.py pull FILE --sha256 DIGEST [--force]
  python training/hive_state.py log

No release fetch, upload, pruning or Actions runs are performed.
"""
import hashlib
import hmac
import io
import json
import re
import shutil
import sys
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
NAME = "hive-state.tar.gz"
GROWTH = ROOT / "training" / "reports" / "hive_growth.jsonl"
# what is kept of cells/scratch (everything of a body's own folder is kept, except what is named in LEFT)
TOP = ("base.pt", "stem.json", "tokenizer.json", "record.json", "corpus.json", "bodies.json", "bodies_rule.json", "recipes.json",
       "bodies_turns.json", "base_full.pt", "base_pairs.pt")
LEFT = (".part", ".hard.json", "corpus.u16")


def _homes():
    from team import harvest
    from training import scratch as T
    return {"scratch": T.SHARED, "harvest": harvest.HOME, "reports": ROOT / "training" / "reports"}


def _files():
    """(name in the state, path here) of everything that lives."""
    h = _homes()
    s = h["scratch"]
    out = [(f"scratch/{n}", s / n) for n in TOP + (".recipe.json",) if (s / n).exists()]
    for folder in [s / "body"] + sorted(p for p in (s / "bodies").glob("*") if p.is_dir()):
        out += [(f"scratch/{p.relative_to(s).as_posix()}", p) for p in sorted(folder.rglob("*"))
                if p.is_file() and not p.name.endswith(LEFT)]
    out += [(f"harvest/{p.name}", p) for p in sorted(h["harvest"].glob("*")) if p.is_file() and p.suffix in (".txt", ".json")]
    out += [(f"reports/{p.name}", p) for p in sorted(h["reports"].glob("*.json")) if re.fullmatch(r"body(_\w+)?\.json|hive_of_bodies\.json", p.name)]
    return [(name, path) for name, path in out
            if _allowed_name(name.split("/")[0], name.split("/")[1:]) and not path.is_symlink()]


def manifest(files=None):
    """The hive in a few numbers: how many bodies and living cells, how much text, how it last measured."""
    files = _files() if files is None else files
    names = [n for n, _ in files]
    h = _homes()
    try:
        last = json.loads((h["reports"] / "hive_of_bodies.json").read_text())
    except (OSError, ValueError):
        last = {}
    if isinstance(last, list):  # the report keeps every measurement; the last one counts
        last = last[-1] if last else {}
    return {"when": time.strftime("%Y-%m-%d %H:%M"),
            "bodies": len({n.split("/")[2] for n in names if n.startswith("scratch/bodies/")}) + any(n.startswith("scratch/body/") or n == "scratch/base.pt" for n in names),
            "cells": sum(bool(re.search(r"/cell_\d+\.pt$", n)) for n in names),
            "harvest_mb": round(sum(p.stat().st_size for n, p in files if n.startswith("harvest/") and n.endswith(".txt")) / 1e6, 1),
            "each": last.get("bodies"), "as_one": last.get("as_one"), "measured": last.get("when"),
            "yardstick": (last.get("yardstick") or {}).get("as_one", last.get("as_one")),
            "wrote": (last.get("wrote") or {}).get("texts")}


def pack(out):
    files = _files()
    m = manifest(files)
    with tarfile.open(out, "w:gz", compresslevel=6) as tar:
        blob = json.dumps(m, indent=1).encode()
        info = tarfile.TarInfo("manifest.json")
        info.size, info.mtime = len(blob), int(time.time())
        tar.addfile(info, io.BytesIO(blob))
        for name, path in files:
            tar.add(path, arcname=name, recursive=False)
    return m


def _manifest_of(path):
    with tarfile.open(path) as tar:
        for member in tar:
            if member.name == "manifest.json" and member.isfile() and member.size <= 1 << 20:
                return json.loads(tar.extractfile(member).read())
    raise ValueError("not a hive state: no readable manifest")


def _allowed_name(top, parts):
    if top == "harvest":
        return len(parts) == 1 and Path(parts[0]).suffix in (".txt", ".json")
    if top == "reports":
        return len(parts) == 1 and re.fullmatch(r"body(_\w+)?\.json|hive_of_bodies\.json", parts[0])
    if top != "scratch":
        return False
    if len(parts) == 1:
        return parts[0] in TOP + (".recipe.json",)
    if len(parts) >= 3 and parts[0] == "bodies" and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", parts[1]):
        parts = parts[2:]
        if len(parts) == 1:
            return parts[0] in TOP + (".recipe.json", "combine.json")
    return (
        len(parts) == 2 and parts[0] == "body"
        and (parts[1] in ("placer.pt", "territories.pt", "territories.bak", "control.pt", "combine.json")
             or re.fullmatch(r"cell_\d+\.pt", parts[1]))
    )


def _restore_verified(path):
    homes = _homes()
    with tarfile.open(path) as tar:
        planned = {}
        seen = set()
        total = 0
        for index, member in enumerate(tar):
            if index >= 25_000:
                raise ValueError("too many files in hive state")
            if member.isdir():
                continue
            if not member.isfile() or member.issparse():
                raise ValueError("hive state must contain regular files only")
            names = member.name.split("/")
            if any(n in ("", ".", "..") or "\\" in n or ":" in n for n in names):
                raise ValueError("invalid hive state path")
            if member.name in seen:
                raise ValueError("duplicate hive state path")
            seen.add(member.name)
            if member.name == "manifest.json":
                continue
            top, *parts = names
            if not _allowed_name(top, parts):
                raise ValueError("file not in supported hive state layout")
            total += member.size
            if total > 32 * 2**30:
                raise ValueError("hive state is larger than 32 GiB")
            dest = homes[top]
            for part in ["", *parts]:
                dest = dest / part
                if dest.is_symlink():
                    raise ValueError("refusing to restore through a symbolic link")
            parent = homes[top]
            for part in parts[:-1]:
                parent = parent / part
                if parent.exists() and not parent.is_dir():
                    raise ValueError("restore parent is not a directory")
            if dest.exists() and not dest.is_file():
                raise ValueError("restore target is not a regular file")
            planned[dest] = member
        # Preflight every member above before any destination is changed.
        for dest, member in planned.items():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
                tmp = Path(out.name)
                try:
                    with tar.extractfile(member) as src:
                        shutil.copyfileobj(src, out)
                    out.flush()
                    out.close()
                    tmp.replace(dest)
                finally:
                    tmp.unlink(missing_ok=True)
    row = homes["scratch"] / "corpus.u16"
    if planned:
        row.unlink(missing_ok=True)
    return len(planned)


def pull(path=None, force=False, *, sha256=None):
    """Import a local backup only when its bytes match a separately trusted digest."""
    if path is None or not sha256 or not re.fullmatch(r"[0-9a-fA-F]{64}", sha256):
        raise ValueError("restore requires a local archive and its trusted SHA-256 (--sha256)")
    with tempfile.TemporaryDirectory() as tmp:
        verified = Path(tmp) / NAME
        digest = hashlib.sha256()
        length = 0
        with open(path, "rb") as src, verified.open("wb") as dst:
            while chunk := src.read(1 << 20):
                length += len(chunk)
                if length > 32 * 2**30:
                    raise ValueError("archive is larger than 32 GiB")
                digest.update(chunk)
                dst.write(chunk)
        if not hmac.compare_digest(digest.hexdigest(), sha256.lower()):
            raise ValueError("archive SHA-256 does not match; nothing restored")
        theirs, mine = _manifest_of(verified), manifest()
        if not force and mine["cells"] >= theirs["cells"]:
            return (f"left as it is: local hive has {mine['cells']} living cells, the archive has "
                    f"{theirs['cells']} (use --force to take it anyway)")
        n = _restore_verified(verified)
        return f"restored {n} files from the verified local archive"


def save(log=print):
    """Save one private local snapshot, replacing it atomically. Never contact a service."""
    target = _homes()["scratch"] / NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as d:
        pending = Path(d) / NAME
        m = pack(pending)
        if target.exists():
            prior = _manifest_of(target)
            if m["bodies"] < prior["bodies"] or m["cells"] < prior["cells"] / 2:
                log("[hive] kept the previous local snapshot: the current hive has less state", flush=True)
                return m
        pending.replace(target)
    log("[hive] saved a private local snapshot", flush=True)
    return m


def _quoted(text):
    return "\n".join("> " + ln.strip() for ln in text.strip()[:600].splitlines() if ln.strip())


def notes(m):
    each = ", ".join(f"{k} {v}" for k, v in (m.get("each") or {}).items())
    return (f"The hive as it is now ({m['when']} UTC): **{m['bodies']} bodies, {m['cells']} living cells**, "
            f"{m['harvest_mb']} MB of harvested text.\n\n"
            f"Loss on passages nobody trained on (lower is better), measured {m.get('measured')}: "
            f"each body alone: {each or 'not measured yet'}; all as one: {m.get('as_one')} (on text spread over all it has "
            f"harvested, which grows and changes). **On the yardstick, the same passages every time: {m.get('yardstick')}**.\n\n"
            + ("What its best body wrote today, from the same two beginnings every time:\n\n"
               + "".join(_quoted(t) + "\n\n" for t in m["wrote"]) if m.get("wrote") else "") +
            "To restore it, keep the archive and its SHA-256 in your private backup.\n")


def log_growth():
    m = manifest()
    GROWTH.parent.mkdir(parents=True, exist_ok=True)
    with open(GROWTH, "a") as f:
        f.write(json.dumps(m) + "\n")
    return m


def seed(folder):
    """The state as plain files in a folder: what the seed branch holds."""
    folder = Path(folder)
    files = _files()
    for name, path in files:
        dest = folder / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(path.read_bytes())
    m = manifest(files)
    (folder / "manifest.json").write_text(json.dumps(m, indent=1))
    return m


def main(argv):
    cmd = argv[0] if argv else ""
    if cmd == "pack":
        print(notes(pack(argv[1] if len(argv) > 1 else NAME)))
    elif cmd == "save":
        print(notes(save(log=lambda *a, **k: print(*a, file=sys.stderr, **k))))
    elif cmd == "pull":
        import argparse
        parser = argparse.ArgumentParser(prog="hive_state.py pull")
        parser.add_argument("file")
        parser.add_argument("--sha256", required=True)
        parser.add_argument("--force", action="store_true")
        args = parser.parse_args(argv[1:])
        try:
            print(pull(args.file, force=args.force, sha256=args.sha256))
        except (ValueError, OSError, tarfile.TarError) as exc:
            parser.exit(1, f"restore: {exc}\n")
    elif cmd == "seed":
        print(notes(seed(argv[1])))
    elif cmd == "log":
        print(json.dumps(log_growth()))
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
