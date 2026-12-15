"""The SANA-WM and Cosmos-Predict2.5 hooks on stand-in models: they call or predict as DARC decides."""
from __future__ import annotations

import sys
import types

import pytest
import torch
from conftest import flow_sigmas

from darc import DarcConfig
from darc.integrations import cosmos, sana_wm


def model_output(x: torch.Tensor, timestep) -> torch.Tensor:
    return torch.tanh(x) * (1.0 - float(torch.as_tensor(timestep).float().max()) / 1000.0) + 0.1


@pytest.fixture
def sana_model(monkeypatch):
    """A stand-in for ``diffusion.model.nets.sana_multi_scale_video_camctrl.SanaMSVideoCamCtrl``."""

    class SanaMSVideoCamCtrl(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward(self, x, timestep, y, mask=None, **kwargs):
            self.calls += 1
            if x.shape[0] == 2:      # CFG: [uncond, cond] inputs give [uncond, cond] outputs
                return torch.cat([model_output(0.85 * x[:1], timestep), model_output(x[1:], timestep)])
            return model_output(x, timestep)

    module = types.ModuleType("diffusion.model.nets.sana_multi_scale_video_camctrl")
    module.SanaMSVideoCamCtrl = SanaMSVideoCamCtrl
    for name in ("diffusion", "diffusion.model", "diffusion.model.nets"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    yield SanaMSVideoCamCtrl()
    sana_wm.uninstall()


def run_sana(model, steps: int, cfg_scale: float) -> None:
    sigmas = flow_sigmas(steps)
    x = torch.randn(1, 4, 3, 8, 8)
    for i in range(steps):
        timestep = float(sigmas[i]) * 1000.0
        if cfg_scale > 1.0:
            uncond, cond = model(torch.cat([x, x]), torch.full((2,), timestep), None).chunk(2)
            velocity = uncond + cfg_scale * (cond - uncond)
        else:
            velocity = model(x, torch.full((1,), timestep), None)
        x = x + (sigmas[i + 1] - sigmas[i]) * velocity


@pytest.mark.parametrize("cfg_scale", [1.0, 5.0])
def test_sana_wm_hook(sana_model, cfg_scale):
    steps = 30
    config = sana_wm.config(steps, 0.2, cfg_scale=cfg_scale)
    assert config.stacked_cfg == (cfg_scale > 1.0)
    sana_wm.install(config)
    sana_wm.install(config)                                # the same config again is a no-op
    with pytest.raises(RuntimeError):
        sana_wm.install(DarcConfig(num_steps=steps, error_budget=0.5))
    run_sana(sana_model, steps, cfg_scale)
    report = sana_wm.report()
    assert report["steps"] == steps
    assert report["model_calls"] == sana_model.calls < steps
    assert report["schedule"].startswith("EEE") and report["schedule"].endswith("E")


def test_sana_wm_uninstall_restores_the_model(sana_model):
    steps = 12
    sana_wm.install(sana_wm.config(steps, 0.2, cfg_scale=1.0))
    sana_wm.uninstall()
    run_sana(sana_model, steps, 1.0)
    assert sana_model.calls == steps
    with pytest.raises(RuntimeError):
        sana_wm.report()


class CosmosModel:
    """A stand-in for the Cosmos rectified-flow model: a scheduler and a guided velocity function per trajectory."""

    def __init__(self) -> None:
        self.sample_scheduler = types.SimpleNamespace(timesteps=None)
        self.calls = 0

    def get_velocity_fn_from_batch(self, batch, guidance, is_negative_prompt=False):
        def velocity(noise, x, timestep):
            self.calls += 1
            return model_output(x, timestep)
        return velocity

    def generate(self, steps: int) -> torch.Tensor:
        self.sample_scheduler.timesteps = torch.linspace(999, 20, steps)
        velocity_fn = self.get_velocity_fn_from_batch({}, 7.0)
        x = torch.randn(1, 16, 4, 8, 8)
        for timestep in self.sample_scheduler.timesteps:
            x = x - 0.02 * velocity_fn(None, x, timestep.reshape(1, 1))
        return x


def test_cosmos_hook():
    model = CosmosModel()
    handle = cosmos.install(model, error_budget=0.3)
    model.generate(10)                                     # outside a sample the model runs unchanged
    assert model.calls == 10
    with pytest.raises(RuntimeError):
        cosmos.install(model, error_budget=0.3)            # one handle per model

    model.calls = 0
    handle.begin_sample("sample_0")
    model.generate(35)
    report = handle.end_sample()
    assert report["trajectories"] == 1 and report["steps"] == 35
    assert report["model_calls"] == model.calls < 35
    assert report["dit_forwards"] == 2 * report["model_calls"]
    assert report["schedule"].startswith("EEE") and report["schedule"].endswith("E")

    handle.uninstall()
    model.calls = 0
    model.generate(12)
    assert model.calls == 12


def test_cosmos_autoregressive_sample_has_one_trajectory_per_chunk():
    model = CosmosModel()
    handle = cosmos.install(model, error_budget=0.3)
    handle.begin_sample("long_video")
    model.generate(35)
    model.generate(35)
    report = handle.end_sample()
    assert report["trajectories"] == 2 and report["steps"] == 70
    assert report["model_calls"] == model.calls
    assert report["schedule"].count("|") == 1


def test_cosmos_sample_lifecycle_errors():
    model = CosmosModel()
    handle = cosmos.install(model, error_budget=0.3)
    with pytest.raises(RuntimeError):
        handle.end_sample()
    handle.begin_sample("empty")
    with pytest.raises(RuntimeError):
        handle.end_sample()                                # no trajectory was sampled
    with pytest.raises(TypeError):
        cosmos.install(object(), error_budget=0.3)
