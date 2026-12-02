"""HTTP transport tests for the raw capture runner."""
import io
import json
import re

import pytest

from gate0 import self_read as runner


class Response(io.BytesIO):
    status = 200


class Server:
    def __init__(self, monkeypatch, tmp_path):
        self.members = tmp_path / "members"
        self.members.mkdir()
        self.paths = {}
        for i, name in enumerate(runner.MEMBERS):
            path = self.members / f"t80+g81{name}.gguf"
            path.touch()
            self.paths[i] = str(path)
        self.scales = dict.fromkeys(self.paths, 0.0)
        self.active = None
        self.requests = []
        self.erase_ack = {"id_slot": 0, "n_erased": 0}
        self.outputs = {None: "base answer", 0: "same", 1: "same",
                        2: "third", 3: "other", 4: "other"}
        self.fail_once = False
        self.predicted_tokens = {}
        self.sticky = False
        self.identity = "/models/base.gguf"
        self.healthy = True
        self.settings = {"temperature": 0.8}
        self.sticky_on = object()
        monkeypatch.setattr(runner.urllib.request, "urlopen", self.open)

    def open(self, request, timeout):
        url = request if isinstance(request, str) else request.full_url
        data = None if isinstance(request, str) else request.data
        if url.endswith("/props"):
            return Response(json.dumps({"model_path": self.identity,
                                        "default_generation_settings": self.settings}).encode())
        if url.endswith("/v1/models"):
            return Response(b'{"data":[]}')
        if url.endswith("/health"):
            response = Response(b"{}")
            response.status = 200 if self.healthy else 503
            return response
        if url.endswith("/lora-adapters"):
            if data is not None:
                selection = json.loads(data)
                target = next((entry["id"] for entry in selection if entry["scale"]), None)
                if target == self.sticky_on:
                    self.sticky = True
                if not self.sticky:
                    self.scales = dict.fromkeys(self.paths, 0.0)
                    self.scales.update({entry["id"]: entry["scale"] for entry in selection})
                    self.active = next((i for i, scale in self.scales.items() if scale), None)
                return Response(b"{}")
            return Response(json.dumps([
                {"id": i, "scale": self.scales[i], "path": path}
                for i, path in self.paths.items()
            ]).encode())
        if url == "http://stub/slots/0?action=erase":
            assert request.get_method() == "POST"
            self.requests.append(("erase", self.active))
            return Response(json.dumps(self.erase_ack).encode())
        if url.endswith("/completion"):
            payload = json.loads(data)
            self.requests.append(("completion", self.active, payload))
            if self.fail_once:
                self.fail_once = False
                return Response(b'data: {"content":"partial"}\n')
            text = self.outputs[self.active]
            return Response(("data: " + json.dumps({"content": text, "stop": True,
                "timings": {"predicted_n": self.predicted_tokens.get(self.active, 5), "prompt_n": 3}}) + "\n").encode())
        raise AssertionError(url)

    def run(self, tmp_path, tasks=None, **kwargs):
        out = tmp_path / "out"
        runner.run("http://stub", self.members,
                   tasks or [("x", "Question?")], out, shuffle_seed=42, **kwargs)
        return out


def read(path):
    return json.loads(path.read_text())


def rows(out):
    return [json.loads(line) for line in (out / "records/requests.jsonl").read_text().splitlines()]


def routing_rows(out):
    return [json.loads(line) for line in (out / "records/collective.jsonl").read_text().splitlines()]


def assert_blinded(out):
    forbidden = (*runner.ARMS, "NO_CONSENSUS", "agreed", "code-matched-trunk",
                 "code-matched-sources", "no-consensus", "infra-failure", "route",
                 "witness", "retry", "attempt", "failure", "consistency", "passed")
    for path in (out / "blinded").rglob("*"):
        assert path.is_file()
        haystack = (path.name + path.read_text()).lower()
        assert not any(word.lower() in haystack for word in forbidden)
        if path.name != "identical_index.json":
            assert re.fullmatch(r"T\d+-ANS-\d+\.json", path.name)
            card = read(path)
            assert set(card) == {"task_id", "prompt", "raw_output"}
            assert isinstance(card["raw_output"], str)


def assert_progress(capsys, expected):
    captured = capsys.readouterr()
    assert not captured.err
    lines = captured.out.splitlines()
    assert all(re.fullmatch(r"[0-9a-f]{64}", line) for line in lines[-2:])
    pattern = r"tasks done: (\d+); generations done: (\d+); failures so far: (\d+)"
    assert all(re.fullmatch(pattern, line) for line in lines[:-2])
    assert [tuple(map(int, re.fullmatch(pattern, line).groups()))
            for line in lines[:-2]] == expected


def test_identity_mismatch(monkeypatch, tmp_path):
    server = Server(monkeypatch, tmp_path)
    server.paths[0], server.paths[1] = server.paths[1], server.paths[0]
    with pytest.raises(runner.InfraError):
        server.run(tmp_path)
    assert not server.requests


def test_initial_base_active(monkeypatch, tmp_path):
    server = Server(monkeypatch, tmp_path)
    server.scales[0] = 1.0
    with pytest.raises(runner.InfraError):
        server.run(tmp_path)
    assert not server.requests


def test_null_ack(monkeypatch, tmp_path, capsys):
    server = Server(monkeypatch, tmp_path)
    server.erase_ack = None
    out = server.run(tmp_path)
    assert all(r["status"] == "failure" and "not an object" in r["failure_detail"]
               for r in rows(out))
    assert all(not r["generation_requested"] for r in rows(out))
    assert all(event[0] == "erase" for event in server.requests)
    assert len(rows(out)) == 15  # six individual pairs plus two witnesses and one shared retry
    assert all(not r["slot_erase_confirmed"] and not r["clean_context_confirmed"]
               and not r["generation_completed"] for r in rows(out))
    assert routing_rows(out)[0]["consistency"] == {
        "passed": True, "byte_disagreement": False, "frozen_rule_evaluable": False}
    assert_blinded(out)
    assert_progress(capsys, [(1, 0, 15)])


@pytest.mark.parametrize("witnesses,route,answer,collective_calls", [
    (("a", "a", "c"), "agreed", "a", [0, 1]),
    (("a", "b", "a"), "code-matched-trunk", "a", [0, 1, 2]),
    (("a", "b", "b"), "code-matched-sources", "b", [0, 1, 2]),
    (("a", "b", "c"), "no-consensus", "", [0, 1, 2]),
    (("", "", "c"), "agreed", "", [0, 1]),
])
def test_collective(monkeypatch, tmp_path, witnesses, route, answer, collective_calls):
    server = Server(monkeypatch, tmp_path)
    server.outputs.update(enumerate(witnesses))
    out = server.run(tmp_path)
    mapping = read(out / "mapping/mapping.json")
    label = next(k for k, v in mapping["labels"].items() if v == "COLLECTIVE")
    assert set(mapping) == {"shuffle_seed", "labels"}
    record, = routing_rows(out)
    assert record["label"] == label and record["task_id"] == "x"
    assert record["consistency"] == {
        "passed": True, "byte_disagreement": witnesses[0] != witnesses[1],
        "frozen_rule_evaluable": True}
    assert record["route"] == route
    assert read(out / "blinded" / f"{label}.json")["raw_output"] == answer
    assert record["witnesses"]["code"]["raw_output"] == (witnesses[2] if len(collective_calls) == 3 else None)
    calls = [event[1] for event in server.requests if event[0] == "completion"]
    assert calls == [None, 0, 1, 2, 3, 4] + collective_calls
    assert_blinded(out)


def test_blinding_records_and_retry(monkeypatch, tmp_path, capsys):
    server = Server(monkeypatch, tmp_path)
    server.fail_once = True
    out = server.run(tmp_path, [("x", "Question?"), ("y", "Another?")])
    mapping_path = out / "mapping/mapping.json"
    mapping = read(mapping_path)
    for arm in runner.ARMS:
        labels = [k for k, v in mapping["labels"].items() if v == arm]
        assert len(labels) == 2 and labels[0] != labels[1]
    assert_blinded(out)
    attempts = rows(out)
    first, second = attempts[:2]
    assert first["status"] == "failure" and second["status"] == "success"
    assert (first["attempt"], second["attempt"]) == (1, 2)
    assert first["label"] == second["label"]
    assert first["generation_requested"] and not first["generation_completed"]
    assert second["generation_completed"]
    assert all(r["slot_erase_confirmed"] and r["clean_context_confirmed"]
               and r["cache_prompt"] is False for r in attempts)
    assert all(r["effective_prompt_hash"] == runner.digest(
        {"x": "Question?", "y": "Another?"}[r["task_id"]].encode()) for r in attempts)
    assert read(out / "records" / first["attempt_file"])["raw_output"] == "partial"
    assert read(out / "blinded" / (second["label"] + ".json"))["raw_output"] == "base answer"
    for erase, completion in zip(server.requests[::2], server.requests[1::2]):
        assert erase == ("erase", completion[1])
        assert completion[2] == {"prompt": completion[2]["prompt"], "n_predict": 1024,
            "temperature": 0, "seed": 42, "stream": True, "cache_prompt": False, "id_slot": 0}
    for tid, groups in read(out / "blinded/identical_index.json").items():
        assert sorted(len(group) for group in groups) == [2, 3]
        for group in groups:
            answers = [read(out / "blinded" / (label + ".json")) for label in group]
            assert all(item["task_id"] == tid for item in answers)
            assert len({item["raw_output"] for item in answers}) == 1
    commitment = runner.digest(mapping_path.read_bytes())
    assert (out / "MAPPING_COMMITMENT.txt").read_text().strip() == commitment
    assert_progress(capsys, [(1, 8, 1), (2, 16, 1)])


def test_exam_loader(tmp_path):
    exam = tmp_path / "exam.py"
    exam.write_text("def held_exam(per):\n"
                    "    assert per == 3\n"
                    "    return [(str(i), None, None, 'prompt', None) for i in range(30)]\n")
    assert runner.load_panel(exam) == [(str(i), "prompt") for i in range(30)]


def test_fresh_output(monkeypatch, tmp_path):
    server = Server(monkeypatch, tmp_path)
    server.run(tmp_path)
    with pytest.raises(ValueError, match="empty"):
        server.run(tmp_path)


def test_no_consensus_is_identical_to_empty_completion(monkeypatch, tmp_path):
    server = Server(monkeypatch, tmp_path)
    server.outputs.update({None: "", 0: "a", 1: "b", 2: "c"})
    out = server.run(tmp_path)
    labels = {arm: label for label, arm in read(out / "mapping/mapping.json")["labels"].items()}
    base, collective = labels["B0"], labels["COLLECTIVE"]
    assert (out / "blinded" / f"{base}.json").read_bytes() == (
        out / "blinded" / f"{collective}.json").read_bytes()
    assert {base, collective} in [set(group) for group in read(
        out / "blinded/identical_index.json")["x"]]
    assert_blinded(out)


@pytest.mark.parametrize("witnesses,route,bad_answer", [
    (("a", "a", "c"), "agreed", "wrong"),
    (("a", "b", "a"), "code-matched-trunk", "b"),
    (("a", "b", "b"), "code-matched-sources", "a"),
    (("a", "b", "c"), "no-consensus", "a"),
])
def test_inconsistent_selection_blocks_commitment(monkeypatch, tmp_path, witnesses, route, bad_answer):
    server = Server(monkeypatch, tmp_path)
    server.outputs.update(enumerate(witnesses))
    monkeypatch.setattr(runner, "collective_select", lambda *args: (bad_answer, route))
    with pytest.raises(runner.InfraError, match="routing consistency"):
        server.run(tmp_path)
    out = tmp_path / "out"
    assert routing_rows(out)[0]["consistency"]["passed"] is False
    assert not (out / "MAPPING_COMMITMENT.txt").exists()
    assert not (out / "blinded").exists()
    assert not list((out / "blinded.partial").iterdir())


def test_missing_cache_confirmation_blocks_request(monkeypatch, tmp_path, capsys):
    server = Server(monkeypatch, tmp_path)
    monkeypatch.setattr(runner, "CACHE_PROMPT", True)
    out = server.run(tmp_path)
    assert all(r["status"] == "failure" and r["slot_erase_confirmed"]
               and not r["clean_context_confirmed"] and not r["generation_completed"]
               and not r["generation_requested"] and "cache_prompt" in r["failure_detail"]
               for r in rows(out))
    assert all(event[0] == "erase" for event in server.requests)
    assert_progress(capsys, [(1, 0, 15)])


@pytest.mark.parametrize("text,tokens,finish", [
    ("", 1024, "cap"), ("nonsense", 1024, "cap"), ("nonsense", 5, "eos"), ("", 0, "eos"),
])
def test_completed_output_never_retried(monkeypatch, tmp_path, capsys, text, tokens, finish):
    server = Server(monkeypatch, tmp_path)
    server.outputs[None] = text
    server.predicted_tokens[None] = tokens
    out = server.run(tmp_path)
    first = rows(out)[0]
    assert first["attempt"] == 1 and first["status"] == "success"
    assert first["finish"] == finish and first["generation_completed"]
    assert first["clean_context_confirmed"]
    assert sum(r["label"] == first["label"] for r in rows(out)) == 1
    assert read(out / "blinded" / f"{first['label']}.json")["raw_output"] == text
    assert_progress(capsys, [(1, 8, 0)])


def test_per_task_label_and_card_order_shuffle(monkeypatch, tmp_path):
    server = Server(monkeypatch, tmp_path)
    written = []
    original = runner.write_json

    def track(path, obj):
        if path.parent.name == "blinded.partial" and path.name != "identical_index.json":
            assert not (tmp_path / "out/blinded").exists()
            assert not (tmp_path / "out/MAPPING_COMMITMENT.txt").exists()
            written.append(path.stem)
        original(path, obj)

    monkeypatch.setattr(runner, "write_json", track)
    out = server.run(tmp_path, [(str(i), "Question?") for i in range(30)])
    labels = read(out / "mapping/mapping.json")["labels"]
    assert len({label.rsplit("-", 1)[1] for label, arm in labels.items()
                if arm == "B0"}) > 1
    assert len(written) == 30 * len(runner.ARMS)
    orders = [tuple(labels[label] for label in written[i:i + len(runner.ARMS)])
              for i in range(0, len(written), len(runner.ARMS))]
    assert all(set(order) == set(runner.ARMS) for order in orders)
    assert len(set(orders)) > 1
    assert not (out / "blinded.partial").exists()


@pytest.mark.parametrize("ack", [
    {"id_slot": 1, "n_erased": 0},
    {"id_slot": False, "n_erased": 0},
    {"id_slot": 0},
    {"id_slot": 0, "n_erased": -1},
])
def test_invalid_erase_ack(monkeypatch, tmp_path, ack):
    server = Server(monkeypatch, tmp_path)
    server.erase_ack = ack
    client = runner.LlamaServerClient("http://stub", {})
    with pytest.raises(runner.InfraError) as exc:
        client.erase_slot(0)
    assert exc.value.operation == "slot_erase"
    assert server.requests == [("erase", None)]


def test_member_readback_mismatch_blocks_completion(monkeypatch, tmp_path):
    server = Server(monkeypatch, tmp_path)
    server.sticky_on = 0
    out = server.run(tmp_path)
    labels = read(out / "mapping/mapping.json")["labels"]
    attempts = [row for row in rows(out) if labels[row["label"]] == "trunk"]
    assert len(attempts) == 2
    assert all(row["status"] == "failure" and row["operation"] == "adapter_readback"
               and not row["generation_requested"] for row in attempts)
    assert [event[:2] for event in server.requests] == [("erase", None), ("completion", None)]


def test_base_readback_mismatch_aborts_after_partial_cards(monkeypatch, tmp_path):
    server = Server(monkeypatch, tmp_path)
    original = runner.Capture.progress

    def stick_after_first_task(capture):
        original(capture)
        if capture.tasks_done == 1:
            server.sticky = True

    monkeypatch.setattr(runner.Capture, "progress", stick_after_first_task)
    with pytest.raises(runner.InfraError, match="Bare-base"):
        server.run(tmp_path, [("x", "Question?"), ("y", "Another?")])
    out = tmp_path / "out"
    failed = rows(out)[-1]
    assert failed["task_id"] == "y" and failed["operation"] == "adapter_readback"
    assert failed["status"] == "failure" and not failed["generation_requested"]
    assert len([event for event in server.requests if event[0] == "completion"]) == 8
    assert not (out / "MAPPING_COMMITMENT.txt").exists()
    assert not (out / "blinded").exists()
    assert len(list((out / "blinded.partial").glob("*.json"))) == 7


@pytest.mark.parametrize("identity,base_id,healthy", [
    (None, None, True), ("/models/base.gguf", "wrong", True),
    ("/models/base.gguf", None, False),
])
def test_startup_base_validation(monkeypatch, tmp_path, identity, base_id, healthy):
    server = Server(monkeypatch, tmp_path)
    server.identity = identity
    server.healthy = healthy
    with pytest.raises(runner.InfraError):
        server.run(tmp_path, base_id=base_id)
    out = tmp_path / "out"
    initial = read(out / "records/initial_readback.json")
    assert initial["served_identity"] == identity
    assert initial["health"] == healthy
    assert initial["default_generation_settings"] == server.settings
    assert not server.requests
    assert not (out / "MAPPING_COMMITMENT.txt").exists()


def test_initial_identity_manifest_and_publication(monkeypatch, tmp_path, capsys):
    server = Server(monkeypatch, tmp_path)
    original = runner.Path.rename

    def check_commitment(path, target):
        if path.name == "blinded.partial":
            assert (path.parent / "MAPPING_COMMITMENT.txt").is_file()
            assert (path.parent / "RECORDS_MANIFEST_HASH.txt").is_file()
        return original(path, target)

    monkeypatch.setattr(runner.Path, "rename", check_commitment)
    out = server.run(tmp_path, base_id=server.identity)
    initial = read(out / "records/initial_readback.json")
    assert initial["served_identity"] == server.identity
    assert initial["health"] is True
    assert initial["default_generation_settings"] == server.settings
    assert len(initial["adapter_readback"]) == 5
    manifest_path = out / "records_manifest.json"
    records = out / "records"
    assert read(manifest_path) == {
        path.relative_to(records).as_posix(): runner.digest(path.read_bytes())
        for path in records.rglob("*") if path.is_file()
    }
    manifest_hash = runner.digest(manifest_path.read_bytes())
    assert (out / "RECORDS_MANIFEST_HASH.txt").read_text().strip() == manifest_hash
    assert capsys.readouterr().out.splitlines()[-2:] == [
        (out / "MAPPING_COMMITMENT.txt").read_text().strip(), manifest_hash]
    assert (out / "blinded").is_dir()
    assert not (out / "blinded.partial").exists()
