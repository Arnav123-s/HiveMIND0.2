"""HTTP transport tests for the raw capture runner."""
import io
import json
from pathlib import Path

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
        self.sticky = False
        monkeypatch.setattr(runner.urllib.request, "urlopen", self.open)

    def open(self, request, timeout):
        url = request if isinstance(request, str) else request.full_url
        data = None if isinstance(request, str) else request.data
        if url.endswith("/lora-adapters"):
            if data is not None:
                selection = json.loads(data)
                if not self.sticky:
                    self.scales = dict.fromkeys(self.paths, 0.0)
                    self.scales.update({entry["id"]: entry["scale"] for entry in selection})
                    self.active = next((i for i, scale in self.scales.items() if scale), None)
                return Response(b"{}")
            return Response(json.dumps([
                {"id": i, "scale": self.scales[i], "path": path}
                for i, path in self.paths.items()
            ]).encode())
        if url.endswith("?action=erase"):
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
                "timings": {"predicted_n": 5, "prompt_n": 3}}) + "\n").encode())
        raise AssertionError(url)

    def run(self, tmp_path, tasks=None):
        out = tmp_path / "out"
        runner.run("http://stub", self.members,
                   tasks or [("x", "Question?")], out, shuffle_seed=42)
        return out


def read(path):
    return json.loads(path.read_text())


def rows(out):
    return [json.loads(line) for line in (out / "records/requests.jsonl").read_text().splitlines()]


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


def test_null_ack(monkeypatch, tmp_path):
    server = Server(monkeypatch, tmp_path)
    server.erase_ack = None
    out = server.run(tmp_path)
    assert all(r["status"] == "failure" and "not an object" in r["failure_detail"]
               for r in rows(out))
    assert all(not r["generation_requested"] for r in rows(out))
    assert all(event[0] == "erase" for event in server.requests)
    assert len(rows(out)) == 15  # six individual pairs plus two witnesses and one shared retry


@pytest.mark.parametrize("witnesses,route,answer,collective_calls", [
    (("a", "a", "c"), "agreed", "a", [0, 1]),
    (("a", "b", "a"), "code-matched-trunk", "a", [0, 1, 2]),
    (("a", "b", "b"), "code-matched-sources", "b", [0, 1, 2]),
    (("a", "b", "c"), "no-consensus", None, [0, 1, 2]),
])
def test_collective(monkeypatch, tmp_path, witnesses, route, answer, collective_calls):
    server = Server(monkeypatch, tmp_path)
    server.outputs.update(enumerate(witnesses))
    out = server.run(tmp_path)
    mapping = read(out / "mapping/mapping.json")
    label = next(k for k, v in mapping["labels"].items() if v == "COLLECTIVE")
    record = mapping["collective"][label]
    assert record["route"] == route
    assert read(out / "blinded" / f"{label}.json")["raw_output"] == answer
    assert record["witnesses"]["code"]["raw_output"] == (witnesses[2] if len(collective_calls) == 3 else None)
    calls = [event[1] for event in server.requests if event[0] == "completion"]
    assert calls == [None, 0, 1, 2, 3, 4] + collective_calls


def test_blinding_records_and_retry(monkeypatch, tmp_path, capsys):
    server = Server(monkeypatch, tmp_path)
    server.fail_once = True
    out = server.run(tmp_path, [("x", "Question?"), ("y", "Another?")])
    mapping_path = out / "mapping/mapping.json"
    mapping = read(mapping_path)
    for arm in runner.ARMS:
        labels = [k for k, v in mapping["labels"].items() if v == arm]
        assert len(labels) == 2 and labels[0] != labels[1]
    for path in (out / "blinded").iterdir():
        haystack = (path.name + path.read_text()).lower()
        assert not any(arm.lower() in haystack for arm in runner.ARMS)
        if path.name != "identical_index.json":
            assert set(read(path)) == {"task_id", "prompt", "raw_output"}
    attempts = rows(out)
    first, second = attempts[:2]
    assert first["status"] == "failure" and second["status"] == "success"
    assert (first["attempt"], second["attempt"]) == (1, 2)
    assert first["label"] == second["label"]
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
    stdout = capsys.readouterr().out.splitlines()
    assert stdout[-1] == commitment
    assert all(line.startswith("tasks done:") for line in stdout[:-1])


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
