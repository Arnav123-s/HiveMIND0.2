"""Verified, restartable transfers. Completion receipts are not corpus metadata."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time

BLOCK = 1024 * 1024


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as inp:
        for chunk in iter(lambda: inp.read(BLOCK), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as out:
        json.dump(value, out)
        out.flush()
        os.fsync(out.fileno())
    tmp.replace(path)


def partial_path(path):
    return path.with_name(path.name + ".part")


def receipt_path(path):
    return path.with_name(path.name + ".verified.json")


def pinned_size(pin):
    values = [pin[k] for k in ("size", "size_bytes") if k in pin]
    if any(type(v) is not int or v < 0 for v in values) or len(set(values)) > 1:
        raise ValueError("invalid pinned size")
    return values[0] if values else None


def check(path, size, expected_digest=None):
    if not path.is_file() or path.stat().st_size != size:
        raise RuntimeError(f"source size mismatch: {path} (expected {size})")
    actual = digest(path)
    if expected_digest is not None and actual != expected_digest:
        raise RuntimeError(f"source digest mismatch: {path}")
    return actual


def verify(path, pin, identity=None):
    """Read only local receipt and bytes; never contact the source."""
    try:
        meta = json.loads(receipt_path(path).read_text())
        size, expected = meta["size"], meta["sha256"]
        if type(size) is not int or size < 0 or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("bad receipt")
        if identity is not None and meta["identity"] != identity:
            raise ValueError("wrong source identity")
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise RuntimeError(f"missing or invalid fetch receipt: {path}; run fetch") from exc
    if pinned_size(pin) not in (None, size):
        raise RuntimeError(f"source size mismatch: {path}")
    if pin.get("sha256", expected) != expected:
        raise RuntimeError(f"source digest mismatch: {path}")
    check(path, size, expected)
    return meta


def already_verified(path, pin, identity):
    try:
        return verify(path, pin, identity)
    except RuntimeError:
        return None


def finish(path, size, pin, identity):
    part = partial_path(path)
    try:
        sha = check(part, size, pin.get("sha256"))
    except RuntimeError:
        # A full-sized invalid part cannot be resumed safely.
        if part.exists() and part.stat().st_size >= size:
            part.unlink()
        raise
    meta = {"identity": identity, "size": size, "sha256": sha}
    # A crash between these operations leaves the verified full .part.
    # It is never accepted as a completed file until the rename succeeds.
    atomic_json(receipt_path(path), meta)
    part.replace(path)
    return meta


def remote_size(session, url):
    # The Hub resolve endpoint may redirect to signed storage. Its
    # X-Linked-Size names the real LFS/Xet object, not the redirect body.
    with session.head(url, allow_redirects=False, timeout=(20, 60)) as response:
        response.raise_for_status()
        if "X-Linked-Size" in response.headers:
            return int(response.headers["X-Linked-Size"])
        if response.status_code == 200 and "Content-Length" in response.headers:
            return int(response.headers["Content-Length"])
    with session.head(url, allow_redirects=True, timeout=(20, 60)) as response:
        response.raise_for_status()
        return int(response.headers["Content-Length"])


def download(url, path, pin, attempts=5):
    """Resume HTTP downloads with a validated byte range, retrying transient failures."""
    import requests

    if meta := already_verified(path, pin, url):
        return meta
    path.parent.mkdir(parents=True, exist_ok=True)
    part = partial_path(path)
    # An invalid final file must not be mistaken for an incomplete transfer.
    # A surviving .part is always from this same plan and immutable URL.
    size = pinned_size(pin)
    with requests.Session() as session:
        session.headers["Accept-Encoding"] = "identity"
        for attempt in range(attempts):
            try:
                if size is None:
                    size = remote_size(session, url)
                if part.exists() and part.stat().st_size > size:
                    part.unlink()
                offset = part.stat().st_size if part.exists() else 0
                if part.exists() and offset == size:
                    return finish(path, size, pin, url)
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                with session.get(url, headers=headers, stream=True, timeout=(20, 90)) as response:
                    response.raise_for_status()
                    if response.headers.get("Content-Encoding", "identity") != "identity":
                        raise RuntimeError("unexpected transfer Content-Encoding")
                    if response.status_code == 206:
                        expected = f"bytes {offset}-{size-1}/{size}"
                        if response.headers.get("Content-Range") != expected:
                            raise RuntimeError(f"unexpected Content-Range (expected {expected})")
                    elif response.status_code == 200:
                        # A server ignoring Range sends the whole body: truncate,
                        # never append a duplicate prefix.
                        offset = 0
                    else:
                        raise RuntimeError(f"unexpected HTTP status {response.status_code}")
                    length = response.headers.get("Content-Length")
                    if length is not None and int(length) != size - offset:
                        raise RuntimeError(f"source size mismatch: {url}")
                    with part.open("ab" if offset else "wb") as out:
                        for chunk in response.iter_content(chunk_size=BLOCK):
                            out.write(chunk)
                            if out.tell() > size:
                                raise RuntimeError(f"source size mismatch: {url}")
                        out.flush()
                        os.fsync(out.fileno())
                return finish(path, size, pin, url)
            except (requests.RequestException, OSError, RuntimeError, KeyError, ValueError):
                if attempt + 1 == attempts:
                    raise
                time.sleep(min(2**attempt, 30))


def copy_local(src, path, pin):
    identity = "local:" + pin["sha256"]
    if meta := already_verified(path, pin, identity):
        return meta
    size = src.stat().st_size
    if pinned_size(pin) not in (None, size):
        raise RuntimeError(f"source size mismatch: {src}")
    check(src, size, pin["sha256"])
    path.parent.mkdir(parents=True, exist_ok=True)
    part = partial_path(path)
    if part.exists() and part.stat().st_size > size:
        part.unlink()
    offset = part.stat().st_size if part.exists() else 0
    with src.open("rb") as inp, part.open("ab") as out:
        inp.seek(offset)
        shutil.copyfileobj(inp, out, BLOCK)
        out.flush()
        os.fsync(out.fileno())
    return finish(path, size, pin, identity)
