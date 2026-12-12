"""Platform services for the standalone worker. No tensor libraries at import time."""
import ctypes as C
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def library_path(name):
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    return Path(__file__).resolve().with_name(name + suffix)


def executable_path(name):
    return Path(__file__).resolve().with_name(name + (".exe" if sys.platform == "win32" else ""))


def ensure_standalone(root, *, require_engine=False):
    """Use installed libraries offline, or build in a fresh source checkout."""
    cpu = Path(root).resolve() / "bench" / "cpu"
    needed = [library_path(name).name for name in ("libengine_b", "libhm_cpu")]
    if require_engine:
        needed.append(executable_path("binary_engine").name)
    if all((cpu / file).is_file() for file in needed):
        return
    if sys.platform.startswith("linux") and (cpu / "Makefile").is_file() and shutil.which("make"):
        subprocess.run(["make", "-C", "bench/cpu", "standalone"], cwd=root, check=True)
        return
    with tempfile.TemporaryDirectory() as build:
        subprocess.run(["cmake", "-S", cpu, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                        "-DBUILD_TESTING=OFF"], check=True)
        subprocess.run(["cmake", "--build", build, "--config", "Release", "--parallel", "4"], check=True)
        subprocess.run(["cmake", "--install", build, "--config", "Release", "--prefix", cpu], check=True)


def _windows_affinity(cpus=None):
    try:
        import psutil
    except ImportError:
        return None
    try:
        process = psutil.Process()
        if cpus is not None:
            process.cpu_affinity(sorted(cpus))
            return True
        return process.cpu_affinity()
    except (AttributeError, OSError, ValueError, psutil.Error):
        return None


def available_cpus():
    """Return eligible logical CPU IDs, including sparse affinity masks."""
    if sys.platform == "win32":
        cpus = _windows_affinity()
        if cpus:
            return set(cpus)
    elif hasattr(os, "sched_getaffinity"):
        try:
            cpus = os.sched_getaffinity(0)
            if cpus:
                return cpus
        except OSError:
            pass
    count = getattr(os, "process_cpu_count", os.cpu_count)()
    return set(range(count or 1))


def set_affinity(cpus):
    """Best effort. Timing tests that need pinning should require a true result."""
    if sys.platform == "win32":
        return bool(_windows_affinity(cpus))
    if hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, cpus)
            return True
        except OSError:
            pass
    return False


def _windows_memory():
    """Peak working set and private commit in bytes (PROCESS_MEMORY_COUNTERS_EX)."""
    class Counters(C.Structure):
        _fields_ = [
            ("cb", C.c_uint32), ("PageFaultCount", C.c_uint32),
            ("PeakWorkingSetSize", C.c_size_t), ("WorkingSetSize", C.c_size_t),
            ("PoolQuotas", C.c_size_t * 4), ("PagefileUsage", C.c_size_t),
            ("PeakPagefileUsage", C.c_size_t), ("PrivateUsage", C.c_size_t),
        ]

    try:
        get = C.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        get.argtypes = [C.c_void_p, C.POINTER(Counters), C.c_uint32]
        get.restype = C.c_int
        counters = Counters(cb=C.sizeof(Counters))
        # The -1 pseudo-handle refers to the current process and needs no CloseHandle.
        if get(C.c_void_p(-1), C.byref(counters), counters.cb):
            return counters.PeakWorkingSetSize, counters.PrivateUsage
    except (AttributeError, OSError):
        pass
    import psutil
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss), getattr(info, "private", info.vms)


def peak_rss_bytes():
    if sys.platform == "win32":
        return _windows_memory()[0]
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def address_space_limit():
    """Hard virtual address limit in bytes. Windows jobs limit commit instead."""
    if not sys.platform.startswith("linux"):
        return None
    import resource
    return resource.getrlimit(resource.RLIMIT_AS)[1]


# Retain the job handle for the worker lifetime, including repeated limit_process calls.
_job = None
_job_cap = None


def _limit_windows(cap):
    """Limit private committed memory for this process with a Windows Job Object."""
    global _job, _job_cap
    if _job_cap is not None:
        cap = min(cap, _job_cap)
    if max(_windows_memory()) >= cap:
        raise MemoryError("RAM cap exceeded by process")

    class ExtendedLimits(C.Structure):
        # JOBOBJECT_EXTENDED_LIMIT_INFORMATION, including BASIC_LIMIT_INFORMATION.
        _fields_ = [
            ("PerProcessUserTimeLimit", C.c_int64), ("PerJobUserTimeLimit", C.c_int64),
            ("LimitFlags", C.c_uint32), ("MinimumWorkingSetSize", C.c_size_t),
            ("MaximumWorkingSetSize", C.c_size_t), ("ActiveProcessLimit", C.c_uint32),
            ("Affinity", C.c_size_t), ("PriorityClass", C.c_uint32),
            ("SchedulingClass", C.c_uint32), ("IoInfo", C.c_uint64 * 6),
            ("ProcessMemoryLimit", C.c_size_t), ("JobMemoryLimit", C.c_size_t),
            ("PeakProcessMemoryUsed", C.c_size_t), ("PeakJobMemoryUsed", C.c_size_t),
        ]

    kernel = C.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [C.c_void_p, C.c_wchar_p]
    kernel.CreateJobObjectW.restype = C.c_void_p
    kernel.SetInformationJobObject.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_uint32]
    kernel.AssignProcessToJobObject.argtypes = [C.c_void_p, C.c_void_p]
    kernel.CloseHandle.argtypes = [C.c_void_p]
    job = _job or kernel.CreateJobObjectW(None, None)
    if not job:
        raise C.WinError(C.get_last_error())
    # JOB_OBJECT_LIMIT_PROCESS_MEMORY and JobObjectExtendedLimitInformation.
    info = ExtendedLimits(LimitFlags=0x100, ProcessMemoryLimit=cap)
    if (not kernel.SetInformationJobObject(job, 9, C.byref(info), C.sizeof(info))
            or (_job is None and not kernel.AssignProcessToJobObject(job, C.c_void_p(-1)))):
        error = C.WinError(C.get_last_error())
        if _job is None:
            kernel.CloseHandle(job)
        raise error
    _job, _job_cap = job, cap
    return cap


def limit_memory(cap):
    if sys.platform == "win32":
        return _limit_windows(cap)
    if not sys.platform.startswith("linux"):
        # Darwin's RLIMIT_AS is not a usable process memory cap. Check the
        # working set here and at trainer boundaries in addition to Engine B.
        if peak_rss_bytes() >= cap:
            raise MemoryError("RAM cap exceeded by process")
        return cap
    import resource
    limits = resource.getrlimit(resource.RLIMIT_AS)
    cap = min((cap, *(v for v in limits if v != resource.RLIM_INFINITY)))
    try:
        status = Path("/proc/self/status").read_text().splitlines()
        vm = next(int(line.split()[1]) * 1024 for line in status if line.startswith("VmSize:"))
    except (OSError, ValueError, IndexError, StopIteration):
        # A restricted /proc does not prevent installing the kernel limit.
        vm = peak_rss_bytes()
    if vm >= cap:
        raise MemoryError("RAM cap exceeded by process")
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    return cap
