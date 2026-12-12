"""Stratified K20c panels. The K20b training streams and pilot are unchanged.

Each seed takes three consecutive 513-byte rows per stratum. Different
seeds can overlap in source bytes, but never use the same row. All three
arms for one seed see the same rows in the same order.
"""
from functools import lru_cache
import hashlib
import io
from pathlib import Path
import zipfile

from ..k20b import data
from ..k20b.measure import digest

PILOT_SEED = 977
SEEDS = tuple(range(23001, 23321, 10))
ROW = data.CTX + 1
STRATA = 32
BLOCK = 3 * ROW
STRATUM = BLOCK + 448

# SHA-256 of the int64 tensors in A, B, C order, for verification without the ZIP.
PANEL_HASHES = {
    977: "a237dc16bbd0f23d4adffa781b695de54a3638ed34c75cc4b702381d52759b8c",
    23001: "1c1f4cacceb9ae1e8cd8dd8ad9688157d86c56f7e2709237ca257acdcdff1508",
    23011: "1c80264d7bdf4b25ec40b5228616fe1f12797c164f15ae66f87e6f8bfdada363",
    23021: "59e193b26ef7e940cf3ba097c779afd0cae60fa8128a6fc0658ef68a484f6407",
    23031: "56e9606c952a46c7b5f4c1a8312dea57a4877dfbf6c7f47bb9e18dc1844b964a",
    23041: "cf2686b0db832d8a45b0e0bb0f2e9a59c136809abd6b23b7d0ac989850a8b5de",
    23051: "d62a092bb2bbf9bef816467871afcd83456961bc90164a035dd2370cf0860d42",
    23061: "7159f21270e9ae2b9abb5eb9f0b1ad0e700386171392244661052551257b9034",
    23071: "2fe108c09d7b19c32695b958ac48f8b5c0c422e8e31c1c6d916eb443f4287e92",
    23081: "f5cc86d0f435ac556621ac1924f1b12af287374327b9ef5d6867128ef8dfa9e6",
    23091: "bd206e5075c138f270ba94e62d10e8fcba4925b1c059c39e7fe012a8aee1a447",
    23101: "210ef2e276a3384af4e9c1e35f9b6607ceda5a36140bbd2ed4e2970ba2cd4dc8",
    23111: "f0d57389d597c1e218f5d3044c09725582a13519adefd3675f73c7bbd8e7020e",
    23121: "afb8ae76f93c7b74e0b0840fbe4ebc443710295affe563ef672c9e4d13615d75",
    23131: "d6cc00c80225aad41b87f8a8867d76cf1696a65fafbe63f729cd7f99d014d8a4",
    23141: "840a10104d44d0bf4e1dcd97d4f68fc2664c218b277a5e496bc82fd041086570",
    23151: "5b2248f0b6a70ca9837998288e4d5d5e8c5dfc665300e558916edc9d4311dfef",
    23161: "17c6f44a2dd88338887aa6e123ccd60ea5679f1c89845e1ddd86ba5a99ccb209",
    23171: "e8d1e9c32b93b7c54891ccba0fa3c267620678c6d067466eb6928e1d1506ae94",
    23181: "220f02272c6de5d99071056e0d7708c3dfc71e969dfc6f6d41b20bacf4bedf5a",
    23191: "fbc2f7016edb5d6f1ec8d3efbf56f1682eb5e75b1cd7cadc6cd4e09df64f734d",
    23201: "6c7e23910859fed133f3997da46c809aada7dbc9c64e9980bfaee1f7fa851a94",
    23211: "46ea25f62dab8e194e8f974e198ffcbf1e6db099278cef2ab1814b7c7aedc6d2",
    23221: "edc329f997c94254ff83b22e5a6b24d1b888dd6cd2f3c17ade76dea4a53daf7b",
    23231: "7a9331a8da3a96208ec36359f987031d94b34e02a75a50caa86e15103ff99f01",
    23241: "361059cd68a2fbf89cabd1aa8f70017016bd99a24d1e92e32c301c2cd4fbb210",
    23251: "0572509c48e1dbe34f697e878658b2a3542b087ce4ff605a77615b3426d04f84",
    23261: "31de3618e722b9ffc7d4007a0f7f7b29cce7f197eff7a4002b7a5fdb2477147c",
    23271: "fd09bcf5fc65a2167c291d8533f03790a3bf6971da20915accb899863b87b0b7",
    23281: "d81d6b16974dc188b70b37b37441b04312b620ec0ed7384d80a2fb8609fb33c0",
    23291: "92084e96b518c5af48aa6c42ea2e0138dbb166cd027cc3901e6dc6b161cf43a0",
    23301: "9706df457f28a681e6f619b3f6a1a9c1d31f35e7f66d452dd1b8061684638eda",
    23311: "be72950c10578786305be03b10b737626c975152fcbc5a4a0cdc95b726ba4075",
}


@lru_cache(maxsize=1)
def _corpus(raw):
    """Cache checked bytes by content. Each caller gets fresh tensors."""
    if len(raw) != data.ARCHIVE_BYTES or hashlib.sha256(raw).hexdigest() != data.SHA256:
        raise ValueError("Gutenberg ZIP size or SHA-256 mismatch")
    train, held = {}, {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for role, (name, offset) in data.BOOKS.items():
            book = archive.read(name)
            pilot = offset + data.ROWS * ROW
            start = pilot - STRATA * STRATUM
            end = pilot + data.PILOT_ROWS * ROW
            if start < 0 or end > len(book):
                raise ValueError("short evaluation panel")
            if role in ("A", "B"):
                if start < data.TRAIN_BYTES:
                    raise ValueError("training crossed into evaluation")
                train[role] = book[:data.TRAIN_BYTES]
            held[role] = book[start:end]
    # Check every literal 128-byte run in the entire candidate pool, including
    # gaps, row boundaries and the contiguous pilot, against itself and training.
    data._check_disjoint(train.values(), held.values())
    return train, held


def _panel(pool, book, seed):
    if seed == PILOT_SEED:
        return pool[STRATA * STRATUM:]
    index = SEEDS.index(seed)
    blocks = []
    for j in range(STRATA):
        # Odd multipliers permute the 32 bin centers in both directions:
        # over seeds for each stratum, and over strata for each seed.
        odd = 2 * (j + book) + 1
        rank = (odd * index + j + 7 * book) % STRATA
        start = j * STRATUM + 7 + 14 * rank
        blocks.append(pool[start:start + BLOCK])
    return b"".join(blocks)


def load_data(archive, seed):
    """Return train[A,B] [384,2,513] and panels[A,B,C] [16 or 96,513]."""
    if type(seed) is not int or (seed != PILOT_SEED and seed not in SEEDS):
        raise ValueError("unregistered panel seed")
    with Path(archive).open("rb") as source:
        train, held = _corpus(source.read(data.ARCHIVE_BYTES + 1))
    batches = {k: data._rows(buf, data.CTX).view(data.STEPS, data.BATCH, ROW)
               for k, buf in train.items()}
    panels = {k: data._rows(_panel(buf, b, seed), ROW)
              for b, (k, buf) in enumerate(held.items())}
    if digest(*panels.values()) != PANEL_HASHES[seed]:
        raise ValueError("unexpected evaluation panel digest")
    return batches, panels
