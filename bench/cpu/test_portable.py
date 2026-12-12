"""Exercise the OS branches on any host, without loading a model or changing real limits."""
import ctypes as C
import gc
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cpu_steal import elapsed, quiet, snapshot
import portable
from standalone import DEFAULT_CAP, limit_process


@pytest.fixture
def win32(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "resource", None)
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.delattr(os, "sched_setaffinity", raising=False)
    real_open = Path.open

    def open_file(path, *args, **kwargs):
        assert not path.as_posix().startswith(("/proc/", "/sys/"))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_file)
    process = Mock()
    process.cpu_affinity.return_value = [1, 3, 5, 7]
    process.memory_info.return_value = SimpleNamespace(peak_wset=400, rss=150, vms=500, private=300)
    psutil = SimpleNamespace(Process=lambda: process, cpu_count=lambda logical: 2, Error=RuntimeError)
    monkeypatch.setitem(sys.modules, "psutil", psutil)
    return process


def test_win32_memory_and_job_limit(win32, monkeypatch):
    def counters(handle, pointer, size):
        assert size == 80 and handle.value == C.c_void_p(-1).value
        pointer._obj.PeakWorkingSetSize = 123
        pointer._obj.PrivateUsage = 456
        return True

    kernel = Mock()
    kernel.CreateJobObjectW.return_value = 2**40
    kernel.GetProcessMemoryInfo.side_effect = counters
    monkeypatch.setattr(C, "WinDLL", lambda name, **kwargs: kernel, raising=False)
    monkeypatch.setattr(gc, "set_threshold", Mock())
    monkeypatch.setattr(portable, "_job", None)
    monkeypatch.setattr(portable, "_job_cap", None)
    assert portable.peak_rss_bytes() == 123
    assert portable.address_space_limit() is None
    with pytest.raises(MemoryError):
        limit_process(456)
    assert limit_process(DEFAULT_CAP + 1) == DEFAULT_CAP
    job, kind, data, size = kernel.SetInformationJobObject.call_args.args
    assert job == 2**40 and kind == 9 and size == 144
    assert data._obj.LimitFlags == 0x100 and data._obj.ProcessMemoryLimit == DEFAULT_CAP
    assert limit_process(5000) == limit_process(6000) == 5000
    kernel.AssignProcessToJobObject.assert_called_once()
    win32.memory_info.assert_not_called()


def test_win32_psutil_fallback(win32, monkeypatch):
    monkeypatch.setattr(C, "WinDLL", Mock(side_effect=OSError), raising=False)
    assert portable.peak_rss_bytes() == 400
    assert portable.available_cpus() == {1, 3, 5, 7}
    assert portable.set_affinity({3, 1})
    win32.cpu_affinity.assert_called_with([1, 3])
    win32.cpu_affinity.side_effect = PermissionError
    monkeypatch.setattr(os, "process_cpu_count", lambda: None, raising=False)
    assert portable.available_cpus() == {0}
    assert not portable.set_affinity({0})
    assert snapshot() is None and not quiet(elapsed(None))


def test_win32_offline_sr3_startup(win32, monkeypatch, tmp_path):
    root = tmp_path / "offline machine Ω"
    cpu = root / "bench" / "cpu"
    cpu.mkdir(parents=True)
    for lib in ("libengine_b.dll", "libhm_cpu.dll"):
        (cpu / lib).touch()
    assert portable.executable_path("binary_engine").name == "binary_engine.exe"
    runner = runpy.run_path(str(Path(__file__).with_name("sr3-laptop.py")))
    runpy.run_path(str(Path(__file__).with_name("standalone.py")))
    assert runner["worker_cpus"]() == [1, 3]
    cli = Mock()
    monkeypatch.setattr(subprocess, "run", Mock(side_effect=AssertionError("unexpected Git or build")))
    monkeypatch.setattr(sys, "argv", ["sr3-laptop.py", str(root), "--check", "--out", str(root / "out")])
    monkeypatch.setattr(os, "environ", os.environ.copy())
    runner["main"].__globals__.update(ROOT=root, cli_check=cli, p3b_inputs=Mock())
    runner["main"]()
    cli.assert_called_once()
    assert cli.call_args.args[:2] == (root, root)
    assert os.environ["OMP_NUM_THREADS"] == "2"
    assert os.environ["GIT_ALLOW_PROTOCOL"] == "file"


def test_darwin_rss_is_already_in_bytes(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    resource = Mock()
    resource.getrusage.return_value.ru_maxrss = 4000
    monkeypatch.setitem(sys.modules, "resource", resource)
    assert portable.library_path("libhm_cpu").name == "libhm_cpu.dylib"
    assert portable.peak_rss_bytes() == 4000
    assert portable.limit_memory(4001) == 4001
    with pytest.raises(MemoryError):
        portable.limit_memory(4000)
    resource.setrlimit.assert_not_called()
    assert snapshot() is None


def test_linux_restricted_proc(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    resource = Mock(RLIMIT_AS=9, RLIM_INFINITY=-1)
    resource.getrlimit.return_value = (8192, -1)
    resource.getrusage.return_value.ru_maxrss = 4
    monkeypatch.setitem(sys.modules, "resource", resource)
    monkeypatch.setattr(Path, "open", Mock(side_effect=PermissionError))
    assert snapshot() is None
    assert portable.peak_rss_bytes() == 4096
    assert portable.limit_memory(DEFAULT_CAP) == 8192
    resource.setrlimit.assert_called_once_with(9, (8192, 8192))
