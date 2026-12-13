"""Exercise the laptop UI separately from the real P3b qualification run."""
from contextlib import nullcontext
import importlib.util
from pathlib import Path
import signal
from types import SimpleNamespace

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "hivemind_standalone.py"
spec = importlib.util.spec_from_file_location("laptop", SCRIPT)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class Fake:
    # Exercise the real sequence owner with a deterministic fake engine.
    generate = cli.Standalone.generate
    decode = cli.Standalone.decode
    _serving = nullcontext

    def __init__(self):
        self.engine = self
        self.store = SimpleNamespace(step=0, head="P3b")
        self.calls = []

    def infer(self, data):
        self.calls.append(data)
        return np.eye(256, dtype=np.float32)[[ord("A")] * len(data)]

    forward = infer

    def _append(self, prefix, byte):
        self.calls.append((byte, len(prefix)))
        return np.eye(256, dtype=np.float32)[ord("B")]


def test_greedy_cache_limits():
    m = Fake()
    assert cli.complete(m, b"hi", 3) == b"ABB"
    assert m.calls == [b"hi", (65, 2), (66, 3)]
    assert cli.complete(m, b"." * 512, 10) == b"A"
    with pytest.raises(ValueError):
        cli.complete(m, b"." * 513, 1)


def test_interactive_and_utf8(monkeypatch, capsys):
    lines = iter(["π", "x", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(lines))
    m = Fake()
    cli.chat(m, None, 1)
    assert m.calls == ["π".encode(), "πA\nx".encode()]
    assert capsys.readouterr().out.count("A") == 2


def test_wrong_cached_logits_refused(tmp_path):
    (tmp_path / "p3b_eval_slice.bin").write_bytes(bytes(512))
    with pytest.raises(RuntimeError, match="disagrees"):
        cli.bench(Fake(), tmp_path)


def test_interrupt_after_publish(monkeypatch, capsys):
    m = Fake()
    previous = signal.getsignal(signal.SIGINT)

    def save(data, *, file_boundary):
        assert file_boundary
        signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        m.store.step, m.store.head = 8, "durable"
        return [1.] * 8

    m.learn = save
    monkeypatch.setattr(cli, "run", lambda args: cli.learn(m, bytes(1025)))
    assert cli.main(["adapt", "example.txt"]) == 130
    assert signal.getsignal(signal.SIGINT) == previous
    assert "Saved step 8 at durable" in capsys.readouterr().err


def test_input_refusal_before_store(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "p3b_inputs", lambda export: None)
    monkeypatch.setattr(cli, "limit_process", lambda cap: pytest.fail("launched worker"))
    source = tmp_path / "short.txt"
    source.write_bytes(bytes(1025))
    for mode in ("adapt", "deep-adapt"):
        assert cli.main([mode, str(source), "--offset", "1"]) == 1
    assert cli.main(["chat", "--store", str(tmp_path / "data"), "--export", str(tmp_path)]) == 1


@pytest.mark.parametrize("args", [["chat", "--deep"], ["bench", "--threads", "-1"],
                                  ["chat", "--bytes", "0"], ["deep-adapt", "x", "--offset", "-1"]])
def test_invalid_arguments(args):
    with pytest.raises(SystemExit) as exc:
        cli.arguments(args)
    assert exc.value.code == 2


def test_qualify_isolated(tmp_path, monkeypatch):
    out = tmp_path / "new receipts"
    export = tmp_path / "export"
    def run(cmd, **kwargs):
        assert Path(cmd[1]).name == "sr3-laptop.py"
        assert cmd[2:] == [export, "--check", "--out", out]
        assert kwargs["check"] and kwargs["env"]["PYTHONUTF8"] == "1"
        out.mkdir()
        (out / "cli.jsonl").write_text("")
    monkeypatch.setattr(cli.subprocess, "run", run)
    cli.qualify(export, out)
