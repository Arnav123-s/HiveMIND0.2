"""Run the native synthetic unit suite with unittest or pytest."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest


class K29Tests(unittest.TestCase):
    def test_native_counter(self):
        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory(prefix="k29-tests-") as folder:
            binary = Path(folder) / "unit"
            subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O3",
                            "-ffp-contract=off", "-I.", "tests/test_k29.cpp", "-o", binary],
                           cwd=root, check=True)
            result = subprocess.check_output([binary], text=True)
        print(result, end="")
        self.assertEqual(result.count("PASS "), 9)
        self.assertTrue(result.endswith("9 K29 unit tests passed\n"))
