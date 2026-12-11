"""Exercise the actual notebook guard without cloning or installing packages."""

import ast
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

NOTEBOOK = (
    Path(__file__).resolve().parents[1] / "training/experiments/core_k14_f_colab.ipynb"
)


class ColabCpuGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
        (guard,) = (
            node
            for cell in cells
            if cell["cell_type"] == "code"
            for node in ast.parse("".join(cell["source"])).body
            if isinstance(node, ast.If) and "COLAB_GPU" in ast.unparse(node.test)
        )
        cls.guard = compile(
            ast.Module(body=[guard], type_ignores=[]), str(NOTEBOOK), "exec"
        )

    def check_runtime(self, env, *, nvidia=False):
        def exists(path):
            self.assertEqual(path, Path("/dev/nvidia0"))
            return nvidia

        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(Path, "exists", exists),
        ):
            exec(self.guard, {"os": os, "Path": Path})  # noqa: S102 - only the checked-in guard

    def test_unset(self):
        self.check_runtime({})

    def test_empty(self):
        self.check_runtime({"COLAB_GPU": ""})

    def test_gpu_value(self):
        for value in ("1", "T4"):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(RuntimeError, "Select a CPU runtime"),
            ):
                self.check_runtime({"COLAB_GPU": value})

    def test_zero(self):
        self.check_runtime({"COLAB_GPU": "0"})

    def test_device_and_tpu_override_empty_flag(self):
        with self.assertRaisesRegex(RuntimeError, "Select a CPU runtime"):
            self.check_runtime({"COLAB_GPU": ""}, nvidia=True)
        with self.assertRaisesRegex(RuntimeError, "Select a CPU runtime"):
            self.check_runtime({"COLAB_GPU": "", "COLAB_TPU_ADDR": "localhost:8470"})
