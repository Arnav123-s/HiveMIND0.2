"""Tests of safe defaults. No models, external services, or untrusted code."""
import hashlib
import io
import json
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

import pytest


def test_api_refuses_non_loopback_before_binding(monkeypatch):
    from team import api

    def no_bind(*args, **kwargs):
        pytest.fail("attempted to open a listener")

    monkeypatch.setattr(api, "ThreadingHTTPServer", no_bind)
    for host in ("0.0.0.0", "::", "192.0.2.12"):
        with pytest.raises(ValueError, match="loopback"):
            api.start(host=host, swarm=object())


def test_api_allows_local_client_and_rejects_a_different_origin(monkeypatch):
    from team import api

    monkeypatch.delenv("AGENT_TEAM_API_KEY", raising=False)
    monkeypatch.setattr(api, "SWARM", None)
    monkeypatch.setattr(api, "DEFAULTS", {"until_done": 0})
    server = api.start(port=0, host="localhost", swarm=object(), block=False)
    try:
        _, port = server.server_address
        url = f"http://127.0.0.1:{port}/v1/models"
        with urllib.request.urlopen(url, timeout=2) as reply:
            assert json.load(reply)["data"][0]["id"] == "hivemind"
        request = urllib.request.Request(url, headers={"Origin": "https://example.test"})
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(request, timeout=2)
        assert err.value.code == 401
        monkeypatch.setenv("AGENT_TEAM_API_KEY", "local-test-key")
        request = urllib.request.Request(url, headers={"Authorization": "Bearer local-test-key"})
        with urllib.request.urlopen(request, timeout=2) as reply:
            assert reply.status == 200
    finally:
        server.shutdown()
        server.server_close()


def test_generated_program_is_not_written_or_run(tmp_path):
    from team.tools.sandbox import run_python

    workdir = tmp_path / "work"
    result = run_python("print(42)", workdir)
    assert result["returncode"] != 0 and result["stdout"] == ""
    assert "isolated execution" in result["stderr"]
    assert not workdir.exists()


def test_local_state_requires_trusted_checksum_and_preserves_legitimate_restore(tmp_path, monkeypatch):
    from training import hive_state

    homes = {name: tmp_path / name for name in ("scratch", "harvest", "reports")}
    monkeypatch.setattr(hive_state, "_homes", lambda: homes)
    arc = tmp_path / "state.tar.gz"
    with tarfile.open(arc, "w:gz") as tar:
        for name, data in (
            ("manifest.json", b'{"cells": 1}'),
            ("scratch/stem.json", b"{}"),
        ):
            item = tarfile.TarInfo(name)
            item.size = len(data)
            tar.addfile(item, io.BytesIO(data))
    with pytest.raises(ValueError, match="requires"):
        hive_state.pull(arc)
    with pytest.raises(ValueError, match="does not match"):
        hive_state.pull(arc, sha256="0" * 64)
    assert not homes["scratch"].exists()
    checksum = hashlib.sha256(arc.read_bytes()).hexdigest()
    assert hive_state.pull(arc, sha256=checksum) == "restored 1 files from the verified local archive"
    assert (homes["scratch"] / "stem.json").read_bytes() == b"{}"


def test_local_backup_does_not_contact_github(tmp_path, monkeypatch):
    from training import hive_state

    homes = {name: tmp_path / name for name in ("scratch", "harvest", "reports")}
    monkeypatch.setattr(hive_state, "_homes", lambda: homes)
    monkeypatch.setenv("GH_TOKEN", "test-token-not-a-secret")
    homes["scratch"].mkdir()
    (homes["scratch"] / "stem.json").write_text("{}")
    saved = hive_state.save()
    assert saved["cells"] == 0
    with tarfile.open(homes["scratch"] / hive_state.NAME) as backup:
        assert sorted(backup.getnames()) == ["manifest.json", "scratch/stem.json"]


def test_restricted_checkpoint_loader_and_packed_cell(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from training import scratch

    monkeypatch.setattr(scratch, "HOME", tmp_path)
    ordinary = scratch.Tiny()
    scratch.whole(ordinary.state_dict(), tmp_path / "base.pt")
    assert set(scratch.load_checkpoint(tmp_path / "base.pt")) == set(ordinary.state_dict())
    packed = scratch.Tiny(bit=True)
    scratch.save_cell(packed, tmp_path / "packed.pt")
    raw = scratch.load_checkpoint(tmp_path / "packed.pt")
    assert all(v["plus"].dtype == torch.uint8 and v["minus"].dtype == torch.uint8
               for v in raw.values() if isinstance(v, dict))
    assert scratch.load_cell(tmp_path / "packed.pt").bit
    plain_checkpoint = tmp_path / "unsupported.pt"
    torch.save({"old_metadata": Path("example")}, plain_checkpoint)
    with pytest.raises(scratch.UnsupportedCheckpoint):
        scratch.load_checkpoint(plain_checkpoint)
    assert plain_checkpoint.is_file()
