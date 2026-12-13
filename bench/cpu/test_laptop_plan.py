"""Direct mixed-cache tuner tests, independent of the private checkpoint."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.fixture(scope="module")
def policy(tmp_path_factory):
    binary = tmp_path_factory.mktemp("policy") / "test_laptop_plan"
    flags = ["-fopenmp"] if sys.platform == "linux" else []
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-pthread", *flags,
                    "test_laptop_plan.cpp", "laptop_plan.cpp", "device_plan.cpp", "-o", binary],
                   cwd=Path(__file__).parent, check=True)
    return binary


@pytest.mark.parametrize("scenario", ["burst", "sustained", "split"])
def test_mixed_four_core_tuner(policy, scenario):
    cmd = [policy, scenario]
    if sys.platform == "linux":
        cpus = sorted(os.sched_getaffinity(0))[:4]
        cmd = ["taskset", "-c", ",".join(map(str, cpus)), *cmd]
    subprocess.run(cmd, check=True)
