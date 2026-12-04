"""Mechanical composition regression checks against the pinned E-XPBD base."""
import subprocess
import types
from pathlib import Path

import pytest
import torch

from training.experiments import micro_lab as lab


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def baseline():
    sha = "a7945f4acc076e8da2542a2fa83595152175d3a1"
    try:
        source = subprocess.check_output(
            ["git", "show", f"{sha}:training/experiments/micro_lab.py"],
            cwd=Path(lab.__file__).resolve().parents[2], stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("pinned E-XPBD base unavailable in checkout")
    module = types.ModuleType("micro_lab_expbd_base")
    module.__file__ = lab.__file__
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


@pytest.mark.parametrize("trainer", [
    "bin-expbd", "ste", "ternary", "bin-raw", "bin-half", "bin-center",
    "bin-routeA", "bin-bivote", "bin-muonbivote", "bin-pwm",
])
def test_off_matches_pinned_base_per_step(baseline, trainer, monkeypatch):
    cls = ("EXPBD" if trainer == "bin-expbd" else "STE" if trainer == "ste"
           else "BiVote" if trainer in ("bin-bivote", "bin-muonbivote", "bin-pwm")
           else "Vote")

    def run(module, **kw):
        snapshots = []
        original = getattr(module, cls)

        class Capture(original):
            def finish(self, model, *args, **kwargs):
                super().finish(model, *args, **kwargs)
                tensors = [*model.parameters(), torch.get_rng_state()]
                for attr in ("state", "evid", "count", "x", "log_s", "log_a", "beta", "alpha"):
                    tensors.extend(t for t in getattr(self, attr, []) if t is not None)
                if hasattr(self, "rng"):
                    tensors.append(self.rng.get_state())
                if getattr(self, "_expbd_moments", None) is not None:
                    tensors.extend(self._expbd_moments.moments.values())
                snapshots.append(tuple(t.detach().numpy().tobytes() for t in tensors))

        with monkeypatch.context() as patch:
            patch.setattr(module, cls, Capture)
            result = module.run_cell("add", trainer=trainer, steps=12, dim=8, bs=4,
                                     held_n=4, seed=7, diagnostics=True, **kw)
        result.pop("wall_s")
        assert len(snapshots) == 12
        return result, snapshots

    assert run(baseline) == run(lab) == run(lab, margin_gate=False)


@pytest.mark.parametrize("telemetry", [{"flip_telemetry": True}, {"trace": True}])
def test_expbd_margin_stack_smoke(telemetry):
    result = lab.run_cell("add", trainer="bin-expbd", steps=12, dim=8, bs=4,
                          held_n=4, seed=7, diagnostics=True,
                          margin_gate=True, **telemetry)
    assert result["margin_gate"] is True
    assert result["gamma"] == .98 and result["tau"] == 64
    assert result["alpha_beta_adamw"] is True
    assert result["expbd_identity"] is False
    assert result["diagnostics"]["flips_per_row_per_step"]["max"] <= 16
    assert len(result["margin_history"]) == 12
    for step, entry in enumerate(result["margin_history"], 1):
        assert entry["step"] == step
        assert .05 <= entry["rho_t"] <= 1.
        assert entry["s_t"] == max(.35, min(1., entry["rho_t"] / .25))
