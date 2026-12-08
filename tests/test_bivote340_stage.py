"""Offline staging regressions using the owner's pinned upstream paths."""
import hashlib
import itertools
import json
import sys
from types import SimpleNamespace

import pytest

from training.experiments.bivote340 import stage as staging
from training.experiments.bivote340.stream import sha256

EDU_REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
CODE_REV = "b5661e6b17396364b2bcf8e68977b0d28e1ebd19"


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
        ] + [dict(path="v2/validation.json.gz", split="held")]),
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
