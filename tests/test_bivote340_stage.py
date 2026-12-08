"""Offline staging regressions using the owner's pinned upstream paths."""
import hashlib
import itertools
import json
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


def test_hf_reader_uses_explicit_pinned_url_and_local_file(plan, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    for key, revision in (("edu", EDU_REV), ("code", CODE_REV)):
        source = plan["sources"][key]
        file = source["files"][0]
        assert staging.source_url(source, file) == (
            f"https://huggingface.co/datasets/{source['repo']}/resolve/{revision}/{file['path']}"
        )
        local = tmp_path / "local.parquet"
        pq.write_table(pa.table({"text": ["Example"]}), local)
        assert list(staging.rows(key, source, file, local)) == [{"text": "Example"}]


@pytest.fixture
def mock_verified(monkeypatch, tmp_path):
    # Existing row-routing tests isolate the reader. Fetch/receipt validation
    # and real local readers are covered independently and in the smoke.
    def fake(plan, root):
        return [(key, source, f, i, tmp_path/f["path"], {"sha256": "0"*64})
                for key, source, f, i, _, _ in staging.locations(plan, root)]

    monkeypatch.setattr(staging, "verified_sources", fake)


def split_text(prefix, held=False):
    """Make deterministic fixture text in the existing document-hash split."""
    for i in itertools.count():
        text = f"{prefix}\nExample {i}."
        split_hash = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) % 1000
        if (split_hash == 0) == held:
            return text


def test_stage_code_only_applied_crypto_through_prepare(plan, monkeypatch, tmp_path, mock_verified):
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
def test_undersized_hash_draw_is_topped_up_deterministically(plan, monkeypatch, tmp_path, with_hash_draw, mock_verified):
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



def test_stage_genuinely_empty_crypto_domain(plan, monkeypatch, tmp_path, mock_verified):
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


def test_checkpoint_detects_corruption_and_empty_source(tmp_path, monkeypatch):
    directory = tmp_path / "000000"
    source = {"files": [{"path": "x.parquet", "split": "train"}]}
    f = source["files"][0]
    calls = []
    data = [{"text": "one example"}]

    def reader(*args):
        calls.append(1)
        yield from data

    monkeypatch.setattr(staging, "rows", reader)
    args = ("edu", source, f, tmp_path/"unused", directory, "a"*64)
    first = staging.stage_file(*args)
    assert staging.stage_file(*args) == first
    assert len(calls) == 1
    (directory/"train-language.jsonl").write_text("corrupt")
    assert staging.stage_file(*args) == first
    assert len(calls) == 2
    data.clear()
    empty_args = (*args[:-1], "b"*64)
    assert staging.stage_file(*empty_args) == []
    assert staging.stage_file(*empty_args) == []
    assert len(calls) == 3


def test_changed_plan_cannot_reuse_root(plan, tmp_path):
    root = tmp_path/"root"
    with staging.workspace(root, plan):
        pass
    plan["sources"]["code"]["files"].reverse()
    with pytest.raises(ValueError, match="different ordered plan"):
        with staging.workspace(root, plan):
            pass


def test_real_offline_kill_restart_smoke(plan, tmp_path):
    """All six sources, actual Parquet/gzip/JSONL, real HTTP fetch, SIGKILL."""
    import gzip
    import os
    from pathlib import Path
    import signal
    import subprocess
    import sys
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    import pyarrow as pa
    import pyarrow.parquet as pq

    upstream = tmp_path/"upstream"
    inputs = tmp_path/"inputs"
    inputs.mkdir()
    # Unlike a one-file-per-source plan, this is production-valid:
    # 14 edu, 4 code (ordinary + applied), 5 math, 5 science, 4+4 local.
    for key, source in plan["sources"].items():
        for i, f in enumerate(source["files"]):
            text = split_text(f"{key} neutral document {i}")
            if key == "code":
                rows = [dict(text=split_text(f"Ordinary Python list example {i}"), language="python"),
                        dict(text=split_text(f"Public key documentation {i}"), language="python")]
                if i == 0:
                    rows += [dict(text=split_text("Held ordinary code", held=True), language="python"),
                             dict(text=split_text("Held cryptography code", held=True), language="python")]
            elif key in ("arxiv", "rfc"):
                rows = [dict(text=split_text(f"{key} cryptography document {i}"), categories="cs.CR")]
            else:
                rows = [dict(text=text)]
            path = (upstream/key/f["path"]) if key in staging.HF_IDS else inputs/f["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix == ".parquet":
                pq.write_table(pa.Table.from_pylist(rows), path)
            elif path.suffix == ".gz":
                with gzip.open(path, "wt") as out:
                    for row in rows:
                        out.write(json.dumps(row)+"\n")
            else:
                path.write_text("".join(json.dumps(row)+"\n" for row in rows))
            f["size"] = path.stat().st_size
            if key in ("arxiv", "rfc", "edu"):
                f["sha256"] = sha256(path)
    plan_path = inputs/"plan.json"
    plan_path.write_text(json.dumps(plan))

    requests = []
    class Handler(SimpleHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            return super().do_GET()

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(upstream)))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    # Keep the actual transfer and local reader; replace only the remote
    # origin for fixture files. The children enforce write and network
    # boundaries before importing the staging module.
    script = r"""
import os, pathlib, signal, sys
root = pathlib.Path(sys.argv[2]).resolve()
phase, plan, _, url, stop = sys.argv[0:5]
def under(path, dir_fd=-1):
    if isinstance(path, int):
        return
    path = pathlib.Path(os.fsdecode(path))
    if not path.is_absolute() and dir_fd >= 0:
        path = pathlib.Path(os.readlink(f"/proc/self/fd/{dir_fd}")) / path
    resolved = path.resolve()
    assert resolved.is_relative_to(root), f"write outside root: {resolved}"
def audit(event, args):
    if event == "open":
        path, mode, flags = args
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            under(path)
    elif event == "os.mkdir":
        under(args[0], args[2])
    elif event in ("os.remove", "os.rmdir"):
        under(args[0], args[1])
    elif event in ("os.rename", "os.link"):
        under(args[0], args[2]); under(args[1], args[3])
    elif event == "sqlite3.connect":
        under(args[0])
    elif phase == "stage" and event.startswith("socket."):
        raise AssertionError(f"network attempted in stage: {event}")
sys.addaudithook(audit)
from training.experiments.bivote340 import stage as s
s.source_url = lambda source, f: url + "/" + next(k for k, v in s.HF_IDS.items() if v == source["repo"]) + "/" + f["path"]
if stop == "kill":
    original = s.rows
    def rows(key, source, f, path):
        for row in original(key, source, f, path):
            yield row
            if key == "edu" and f["path"].endswith("004_00000.parquet"):
                os.kill(os.getpid(), signal.SIGKILL)
    s.rows = rows
(s.fetch if phase == "fetch" else s.stage)(plan, root)
"""
    repo = Path(staging.__file__).resolve().parents[3]
    roots = [tmp_path/"uninterrupted", tmp_path/"restarted"]
    env = dict(os.environ, HF_ENDPOINT="https://huggingface.invalid",
               HF_HOME=str(tmp_path/"forbidden-hf"), TMPDIR=str(tmp_path/"forbidden-tmp"))

    def run(phase, root, stop=""):
        root.mkdir(exist_ok=True)
        # With -c, argv[0] is "-c"; assign the phase in a tiny prefix.
        result = subprocess.run(
            [sys.executable, "-B", "-c", "import sys; sys.argv.pop(0)\n"+script,
             phase, str(plan_path), str(root), url, stop],
            cwd=repo, env=env, capture_output=True, text=True, timeout=60)
        return result

    try:
        for root in roots:
            result = run("fetch", root)
            assert result.returncode == 0, result.stderr
        count = len(requests)
        assert count == 2 * sum(len(plan["sources"][k]["files"]) for k in staging.HF_IDS)
        assert run("fetch", roots[0]).returncode == 0
        assert len(requests) == count
    finally:
        server.shutdown()
        thread.join()
        server.server_close()

    # Phase 2 has no server to connect to, invalid HF endpoint, and a
    # Python audit hook that fails on ANY socket call (including DNS).
    first = run("stage", roots[0])
    assert first.returncode == 0, first.stderr
    killed = run("stage", roots[1], "kill")
    assert killed.returncode == -signal.SIGKILL, killed.stderr
    done = roots[1]/".stage"/"files"/"edu"
    assert len(list(done.glob("*/done.json"))) == 4
    assert (done/"000004.partial").is_dir()
    old_mtimes = {p: p.stat().st_mtime_ns for p in done.glob("*/done.json")}
    resumed = run("stage", roots[1])
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.stdout.count("Skipped verified staged source") == 4
    assert all(p.stat().st_mtime_ns == t for p, t in old_mtimes.items())
    a, b = (p/"prepared"/"manifest.json" for p in roots)
    assert a.read_bytes() == b.read_bytes()
    assert sha256(a) == sha256(b)
    manifest = json.loads(a.read_text())
    assert manifest["sources"] == plan["sources"]
    for split in ("train", "held"):
        for shards in manifest[split].values():
            for shard in shards:
                assert sha256(a.parent/shard["path"]) == sha256(b.parent/shard["path"]) == shard["sha256"]
    assert (roots[0]/"spec.json").read_bytes() == (roots[1]/"spec.json").read_bytes()
    final = run("stage", roots[1])
    assert final.returncode == 0, final.stderr
    assert final.stdout.count("Skipped verified staged source") == 36
    assert "Skipped verified finalized corpus" in final.stdout
    assert a.read_bytes() == b.read_bytes()
    assert not (tmp_path/"forbidden-hf").exists()
    assert not (tmp_path/"forbidden-tmp").exists()
    print(f"Offline SIGKILL smoke: {len(requests)} HTTP fixture fetches; 4 checkpoints reused; manifest SHA-256 {sha256(a)}")
