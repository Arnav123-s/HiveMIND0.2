"""Keep release files reproducible, private and sufficient to build standalone."""
import hashlib
from pathlib import Path
import re
import zipfile

import pytest

import package_laptop as release


def test_archive_file_boundary(monkeypatch, tmp_path):
    export = tmp_path / "private export"
    export.mkdir()
    for suffix in release.P3B:
        (export / ("p3b_" + suffix)).write_bytes(suffix.encode())
    (export / "unrelated.txt").write_bytes(b"private")
    windows = tmp_path / "windows"
    windows.mkdir()
    for filename in release.WINDOWS:
        (windows / filename).write_bytes(filename.encode())
    (windows / "HEAD").write_text("no snapshot data")
    # Real input validation must happen before opening a destination.
    with pytest.raises(ValueError, match="hash list"):
        release.package(export, tmp_path / "bad.zip")
    assert not (tmp_path / "bad.zip").exists()
    monkeypatch.setattr(release, "p3b_inputs", lambda path: None)
    a, b = tmp_path / "a.zip", tmp_path / "b.zip"
    for target in (a, b):
        release.package(export, target, windows)
    assert a.read_bytes() == b.read_bytes()
    with zipfile.ZipFile(a) as archive:
        manifest = "HiveMIND/SHA256SUMS.txt"
        names = set(archive.namelist()) - {manifest}
        assert not any(s.endswith(("HEAD", "unrelated.txt")) for s in names)
        assert len([s for s in names if s.startswith("HiveMIND/p3b/")]) == 7
        for row in archive.read(manifest).decode().splitlines():
            digest, name = row.split("  ", 1)
            entry = "HiveMIND/" + name
            assert hashlib.sha256(archive.read(entry)).hexdigest() == digest
            names.remove(entry)
        assert not names
        for filename in release.CPU:
            if Path(filename).suffix in (".cpp", ".h", ".inc"):
                data = archive.read("HiveMIND/bench/cpu/" + filename).decode()
                for include in re.findall(r'^#include "([^"]+)"', data, re.M):
                    assert include in release.CPU


def test_windows_setup_waits_for_interrupt_save(monkeypatch):
    from unittest.mock import Mock
    import setup_laptop

    monkeypatch.setattr(setup_laptop, "WINDOWS", True)
    child = Mock()
    child.wait.side_effect = [KeyboardInterrupt, 130]
    start = Mock(return_value=child)
    monkeypatch.setattr(setup_laptop.subprocess, "Popen", start)
    assert setup_laptop.launch(["adapt", "private file.txt"]) == 130
    assert start.call_args.args[0][-2:] == ["adapt", "private file.txt"]
    child.kill.assert_not_called()


def test_windows_setup_uses_only_verified_binaries(monkeypatch, tmp_path):
    from unittest.mock import Mock
    import setup_laptop

    monkeypatch.setattr(setup_laptop, "WINDOWS", True)
    monkeypatch.setattr(setup_laptop, "CPU", tmp_path)
    invoke = Mock()
    monkeypatch.setattr(setup_laptop, "call", invoke)
    for name in release.WINDOWS:
        (tmp_path / name).touch()
    verified = {"bench/cpu/" + name for name in release.WINDOWS}
    setup_laptop.build(verified)
    invoke.assert_called_once_with(tmp_path / "binary_engine.exe", "--self-test")
    invoke.reset_mock()
    setup_laptop.build(verified - {"bench/cpu/libengine_b.dll"})
    assert "--build" in invoke.call_args_list[2].args
    assert "--install" in invoke.call_args_list[-1].args
