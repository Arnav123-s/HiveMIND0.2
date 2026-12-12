"""Local development-panel integrity. Exact and lexical checks do not certify provenance."""
import hashlib
import unicodedata
import zipfile
from bisect import bisect_left, bisect_right


def sha(b):
    return hashlib.sha256(b).hexdigest()


def normalize(data):
    text = unicodedata.normalize("NFKC", data.decode("utf8", errors="replace"))
    return " ".join(text.casefold().split()).encode()


def windows(data):
    """Choose Unicode boundaries inside 512 bytes, including both ends."""
    text = data.decode()
    offsets = [0]
    for char in text:
        offsets.append(offsets[-1] + len(char.encode()))
    starts = set(range(0, max(1, len(data)-511), 64))
    starts.add(max(0, len(data)-512))
    for start in sorted(starts):
        i = bisect_left(offsets, start)
        j = bisect_right(offsets, min(len(data), offsets[i]+512))-1
        yield text[i:j]


def grams(text):
    return {text[i:i+5] for i in range(max(1, len(text)-4))}


def scan(inputs, held):
    """Check every byte offset, including unaligned, cross-row and final runs."""
    report = {}
    for key, transform in (("raw", bytes), ("normalized", normalize)):
        panels = [transform(doc) for doc in held]
        for n in (32, 128):
            seen = set()
            for doc in panels:
                runs = {doc[i:i+n] for i in range(len(doc)-n+1)}
                if seen.intersection(runs):
                    raise ValueError(f"duplicate {key} {n}-byte passage between test documents")
                seen.update(runs)
            count = 0
            for data in inputs:
                buf = transform(data)
                count += max(0, len(buf)-n+1)
                if any(buf[i:i+n] in seen for i in range(len(buf)-n+1)):
                    raise ValueError(f"{key} {n}-byte overlap")
            report[f"{key}_{n}"] = dict(comparison_offsets=count, distinct_panel_runs=len(seen), hits=0)
    candidates = [grams(w) for doc in panels for w in windows(doc)]
    union = set().union(*candidates)
    total = 0
    for data in inputs:
        for w in windows(normalize(data)):
            a = grams(w)
            total += len(candidates)
            # If fewer than half of a's grams occur in the entire panel, no
            # panel window can reach 0.5. No sampling or approximate filtering.
            if 2*len(a & union) >= len(a):
                for b in candidates:
                    if 3*len(a & b) >= len(a)+len(b):
                        raise ValueError("near-duplicate passage")
    report["jaccard"] = dict(threshold=.5, gram_chars=5, stride_bytes=64, window_bytes=512,
                             pairs=total, hits=0)
    return report


def verify_panel(panel, archive, export):
    paths = sorted(panel.glob("*.txt"))
    if len(paths) != 8:
        raise ValueError("expected eight independent pilot documents")
    held = [p.read_bytes() for p in paths]
    if any(len(b) < 513 or len(b) > 1200 for b in held):
        raise ValueError("panel length")
    for b in held:
        b.decode("utf8", errors="strict")
    # Scan entire books, including all training bytes, previous K20c panels
    # and unselected text. The export's held-out slice is an additional pool.
    names = ["austen-emma", "austen-persuasion", "carroll-alice"]
    with zipfile.ZipFile(archive) as z:
        pools = [z.read(f"gutenberg/{name}.txt") for name in names]
    names.append("p3b_eval_slice")
    pools.append((export / "p3b_eval_slice.bin").read_bytes())

    def manifest(keys, texts):
        return {k: dict(bytes=len(t), sha256=sha(t), normalized_sha256=sha(normalize(t)))
                for k, t in zip(keys, texts, strict=True)}

    return dict(documents=manifest([p.name for p in paths], held), pools=manifest(names, pools),
                checks=scan(pools, held), historical_training_stream_available=False,
                independent_certification=False)
