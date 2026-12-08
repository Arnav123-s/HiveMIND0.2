"""Offline staging regressions using the owner's pinned upstream paths."""
import hashlib
import itertools
import json
import sys
from types import SimpleNamespace
from collections import Counter, defaultdict

import pytest

from training.experiments.bivote340 import stage as staging
from training.experiments.bivote340.prepare import prepare
from training.experiments.bivote340.stream import CRYPTO, DOMAINS, sha256

EDU_REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
CODE_REV = "b5661e6b17396364b2bcf8e68977b0d28e1ebd19"
SCIENCE_REV = "636a503e44a3ca1b58e01fb61eab0825cd574de0"


@pytest.fixture
def plan():
    def hf(repo, files, revision="a" * 40):
        return dict(repo=repo, revision=revision, files=files)

    return {"sources": {
        "edu": hf("HuggingFaceFW/fineweb-edu", [
            dict(path=f"sample/10BT/{i:03d}_00000.parquet",
                 split="held" if i == 13 else "train")
            for i in range(14)
        ], EDU_REV),
        "code": hf("codeparrot/github-code", [
            dict(path=f"data/train-{i:05d}-of-01126.parquet", split="hash")
            for i in range(4)
        ], CODE_REV),
        "math": hf("HuggingFaceTB/finemath", [
            dict(path=f"finemath-4plus/{i:04d}.parquet",
                 split="held" if i == 4 else "train")
            for i in range(5)
        ]),
        "science": hf("allenai/peS2o", [
            dict(path=f"v2/train-{i:03d}.json.gz", split="train")
            for i in range(4)
        ] + [dict(path="data/v2/validation-00001-of-00002.json.gz", split="held")], SCIENCE_REV),
        **{key: {"files": [
            dict(path=f"{key}-{i}.jsonl", sha256="0" * 64, split="hash")
            for i in range(4)
        ]} for key in ("arxiv", "rfc")},
    }}


def test_accepts_actual_fineweb_edu_shards_and_six_sources(plan):
    assert set(plan["sources"]) == {"edu", "code", "math", "science", "arxiv", "rfc"}
    assert set(staging.HF_IDS) == {"edu", "code", "math", "science"}
    staging.validate(plan)


def test_accepts_explicit_alternate_fineweb_layout(plan):
    for i, file in enumerate(plan["sources"]["edu"]["files"]):
        file["path"] = f"sample-10BT/train/{i:04d}.parquet"
    staging.validate(plan)


@pytest.mark.parametrize("wrong_path", [
    "sample/100BT/000_00000.parquet",
    "sample/10BT/000_00001.parquet",
    "sample/10BT/0000_00000.parquet",
    "other/sample/10BT/000_00000.parquet",
    "sample-10BT/validation/0000.parquet",
    "sample-10BT/train/000.parquet",
    "sample-10BT/train-00000-of-00014.parquet",
])
def test_rejects_nonmatching_edu_paths(plan, wrong_path):
    plan["sources"]["edu"]["files"][0]["path"] = wrong_path
    with pytest.raises(ValueError, match="edu shard naming/config"):
        staging.validate(plan)


@pytest.mark.parametrize("change", ["missing", "duplicate", "out_of_range"])
def test_edu_requires_each_shard_exactly_once(plan, change):
    files = plan["sources"]["edu"]["files"]
    if change == "missing":
        files.pop(0)
    elif change == "duplicate":
        files[1]["path"] = "sample-10BT/train/0000.parquet"
    else:
        files[0]["path"] = "sample/10BT/014_00000.parquet"
    with pytest.raises(ValueError, match=r"edu must include shards 000\.\.013"):
        staging.validate(plan)


@pytest.mark.parametrize("index,split", [(13, "train"), (12, "held")])
def test_edu_held_split_unchanged(plan, index, split):
    plan["sources"]["edu"]["files"][index]["split"] = split
    with pytest.raises(ValueError, match="edu held shard must be 013"):
        staging.validate(plan)


@pytest.mark.parametrize("key", ["edu", "code"])
@pytest.mark.parametrize("revision", ["main", "v1.4.0", "a" * 39])
def test_hf_revision_still_requires_commit_sha(plan, key, revision):
    plan["sources"][key]["revision"] = revision
    with pytest.raises(ValueError, match=key + ": expected upstream repo and exact commit SHA"):
        staging.validate(plan)


def test_explicit_file_list_and_hash_split_still_required(plan):
    code = plan["sources"]["code"]
    files = code["files"]
    code["files"] = []
    with pytest.raises(ValueError, match="empty source code"):
        staging.validate(plan)
    code["files"] = files
    files[0]["split"] = "train"
    with pytest.raises(ValueError, match="code: use document-hash held split"):
        staging.validate(plan)


def test_legacy_primus_plan_is_rejected_not_downloaded(plan):
    plan["sources"]["primus"] = {
        "repo": "trendmicro-ailab/Primus-Seed",
        "revision": "a" * 40,
        "files": [{"path": "data.parquet", "split": "hash"}],
    }
    with pytest.raises(ValueError, match="unexpected: primus"):
        staging.validate(plan)


def test_hf_reader_uses_explicit_pinned_url(plan, monkeypatch, tmp_path):
    calls = []

    def load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return [{"text": "Example"}]

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    for key, revision in (("edu", EDU_REV), ("code", CODE_REV)):
        source = plan["sources"][key]
        file = source["files"][0]
        assert list(staging.rows(key, source, file, tmp_path)) == [{"text": "Example"}]
        assert calls[-1] == (("parquet",), {
            "data_files": [f"hf://datasets/{source['repo']}@{revision}/{file['path']}"],
            "split": "train",
            "streaming": True,
        })


def split_text(prefix, held=False):
    """Make deterministic fixture text in the existing document-hash split."""
    for i in itertools.count():
        text = f"{prefix}\nExample {i}."
        split_hash = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) % 1000
        if (split_hash == 0) == held:
            return text


def test_stage_code_only_applied_crypto_through_prepare(plan, monkeypatch, tmp_path):
    # Keep real validation, local archive checks, and prepare/dedup. Replace
    # only the remote HF reader so the fixture never downloads a dataset.
    sources = plan["sources"]
    for key in ("arxiv", "rfc"):
        for i, file in enumerate(sources[key]["files"]):
            p = tmp_path / file["path"]
            docs = [dict(text=split_text(f"{key} cryptography training {i}"), categories="cs.CR")]
            if i == 0:
                docs.append(dict(text=split_text(f"{key} cryptography held", held=True),
                                 categories="cs.CR"))
            p.write_text("".join(json.dumps(doc) + "\n" for doc in docs))
            file["sha256"] = sha256(p)

    original_rows = staging.rows
    remote = []
    expected_applied, expected_code, expected_held = set(), set(), set()

    def mock_rows(key, source, file, base):
        if key not in staging.HF_IDS:
            yield from original_rows(key, source, file, base)
            return
        remote.append((key, source["revision"], file["path"]))
        if key != "code":
            yield {"text": f"Neutral {key} document from {file['path']}"}
            return

        i = source["files"].index(file)
        ordinary = split_text(f"Ordinary Python list example {i}")
        expected_code.add(ordinary)
        yield {"code": ordinary, "path": "example.py", "language": "Python"}

        # Exercise both the path marker and text marker, plus extension-based
        # language inference for code rows without a language field.
        applied = split_text(f"Public key documentation {i}" if i % 2 else f"Library documentation {i}")
        expected_applied.add(applied)
        yield {"code": applied, "path": "cryptography/example.py" if i % 2 == 0 else "example.py"}

        if i == 0:
            held = split_text("Digital signature documentation held example", held=True)
            expected_held.add(held)
            yield {"code": held, "path": "example.py", "language": "Python"}
            held_code = split_text("Ordinary held Python list example", held=True)
            yield {"code": held_code, "path": "example.py", "language": "Python"}
            yield {"code": split_text("Cryptography unsupported language"), "path": "x.js",
                   "language": "JavaScript"}
            yield {"code": split_text("Cryptography autogenerated example"), "path": "x.py",
                   "language": "Python"}

    monkeypatch.setattr(staging, "rows", mock_rows)
    source_plan = tmp_path / "plan.json"
    source_plan.write_text(json.dumps(plan))
    output = tmp_path / "stage"
    manifest_path = staging.stage(source_plan, output)
    manifest = json.loads(manifest_path.read_text())
    assert manifest["sources"] == plan["sources"]
    assert len(remote) == sum(len(sources[k]["files"]) for k in staging.HF_IDS)
    assert all(revision == CODE_REV for key, revision, _ in remote if key == "code")

    def docs(split, domain):
        return {json.loads(line) for entry in manifest[split][domain]
                for line in (manifest_path.parent / entry["path"]).read_text().splitlines()}

    assert docs("train", "applied") == expected_applied
    assert docs("train", "code") == expected_code
    assert expected_held <= docs("held", "crypto")
    assert not (expected_held & (docs("train", "applied") | docs("train", "code")))
    assert not (docs("train", "applied") & docs("train", "code"))
    assert len(manifest["train"]["applied"]) == 4
    assert not manifest["fixture"]



@pytest.mark.parametrize("with_hash_draw", [False, True])
def test_undersized_hash_draw_is_topped_up_deterministically(plan, monkeypatch, tmp_path, with_hash_draw):
    # Reproduce the observed crypto source sizes and a tiny ordinary code
    # domain, with zero or one hit per domain from the original hash draw.
    sizes = {"arxiv": 240, "rfc": 28, "applied": 687, "code": 40}
    texts = {key: [split_text(f"{key} {'cryptography' if key in CRYPTO else 'list'} document {i}")
                   for i in range(n)] for key, n in sizes.items()}
    drawn = set()
    if with_hash_draw:
        for pool in ("code", "arxiv"):
            texts[pool][0] = split_text(f"{pool} cryptography document" if pool == "arxiv"
                                        else "code list document", held=True)
            drawn.add(texts[pool][0])
    reverse = False

    def mock_rows(key, source, file, base):
        i = source["files"].index(file)
        if key in ("arxiv", "rfc", "code"):
            pools = ("code", "applied") if key == "code" else (key,)
            rows = [dict(text=text, categories="cs.CR", language="python")
                    for pool in pools for text in texts[pool][i::4]]
            yield from (reversed(rows) if reverse else rows)
        else:
            yield {"text": f"Neutral {key} document {file['path']}"}

    monkeypatch.setattr(staging, "rows", mock_rows)
    source_plan = tmp_path / "plan.json"
    source_plan.write_text(json.dumps(plan))

    def run(name):
        path = staging.stage(source_plan, tmp_path / name)
        manifest = json.loads(path.read_text())

        def docs(split, domain):
            return {json.loads(line) for entry in manifest[split][domain]
                    for line in (path.parent / entry["path"]).read_text().splitlines()}

        held = {domain: docs("held", domain) for domain in ("code", "crypto")}
        for pool, original in texts.items():
            train = docs("train", pool)
            sample = held["code" if pool == "code" else "crypto"] & set(original)
            assert train.isdisjoint(sample)
            assert train | sample == set(original)
            assert len(sample) <= len(original) // staging.HELD_MAX_DIVISOR
            assert len(manifest["train"][pool]) == 4
        assert len(held["crypto"]) == staging.MIN_HELD_DOCS
        assert len(held["code"]) == sizes["code"] // staging.HELD_MAX_DIVISOR
        assert drawn <= held["code"] | held["crypto"]
        drawn_code = drawn & set(texts["code"])
        assert held["code"] == drawn_code | set(sorted(set(texts["code"]) - drawn_code,
                                                       key=staging.document_hash)[:10 - len(drawn_code)])
        # Fixed validation shards are still exactly those named in the plan.
        for domain, key in (("language", "edu"), ("math", "math"), ("science", "science")):
            assert docs("held", domain) == {f"Neutral {key} document {file['path']}"
                                            for file in plan["sources"][key]["files"]
                                            if file["split"] == "held"}
        return held

    first = run("first")
    reverse = True
    assert run("second") == first


@pytest.mark.parametrize("split,domain,missing", [
    ("held", "crypto", True), ("held", "crypto", False),
    ("train", "rfc", True), ("train", "code", False),
])
def test_prepare_empty_or_missing_pool(tmp_path, split, domain, missing):
    spec = {"sources": {}, "held": {k: ["unused"] for k in DOMAINS},
            "train": {k: ["unused"] for k in (*CRYPTO, *DOMAINS[:-1])}}
    if missing:
        del spec[split][domain]
    else:
        spec[split][domain] = []
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match=f"empty split: {split}/{domain}"):
        prepare(path, tmp_path / "prepared")
    assert not (tmp_path / "prepared").exists()


def test_prepare_file_with_no_documents(tmp_path):
    spec = {"sources": {}, "held": {}, "train": {}}
    for split, keys in (("held", DOMAINS), ("train", (*CRYPTO, *DOMAINS[:-1]))):
        for domain in keys:
            path = tmp_path / f"{split}-{domain}.jsonl"
            path.write_text("" if (split, domain) == ("held", "crypto")
                            else json.dumps({"text": f"{split} {domain} document", "language": "python"}) + "\n")
            spec[split][domain] = [path.name]
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="empty split after filtering/deduplication: held/crypto"):
        prepare(path, tmp_path / "prepared")



def test_stage_genuinely_empty_crypto_domain(plan, monkeypatch, tmp_path):
    def mock_rows(key, source, file, base):
        if key not in ("arxiv", "rfc"):
            yield {"text": f"Neutral {key} document {file['path']}", "language": "python"}
            if key == "code":
                yield {"text": split_text("Ordinary held code", held=True), "language": "python"}

    monkeypatch.setattr(staging, "rows", mock_rows)
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="empty split: held/crypto"):
        staging.stage(path, tmp_path / "stage")



def test_top_up_can_use_surplus_singleton_shards(tmp_path):
    documents = [split_text(f"Ordinary document {i}") for i in range(20)]
    result = {"train": {"code": []}, "held": defaultdict(list)}
    counts = Counter()
    for i, text in enumerate(documents):
        path = tmp_path / f"train-code-{i:06d}.jsonl"
        path.write_text(json.dumps({"text": text, "language": "python", "is_code": True}) + "\n")
        result["train"]["code"].append(path.name)
        counts[path.name] = 1

    staging.top_up_held(tmp_path, result, counts)
    held = {json.loads(line)["text"] for name in result["held"]["code"]
            for line in (tmp_path / name).read_text().splitlines()}
    assert held == set(sorted(documents, key=staging.document_hash)[:5])
    assert sum(bool((tmp_path / name).read_text()) for name in result["train"]["code"]) == 15
