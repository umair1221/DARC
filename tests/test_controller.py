"""The DARC controller on a toy flow-matching sampler (CPU, no model weights)."""
from __future__ import annotations

import math

import pytest
import torch
from conftest import ToyModel, flow_sigmas

from darc import DarcConfig, DarcController, signal_weight


def sample(error_budget: float | None, steps: int = 40, seed: int = 0, **settings):
    """Flow-Euler sampling. ``error_budget`` None runs the model at every step."""
    torch.manual_seed(seed)
    model = ToyModel(seed=seed)
    sigmas = flow_sigmas(steps)
    x = torch.randn(1, 4, 2, 6, 6)
    darc = None
    if error_budget is not None:
        darc = DarcController(DarcConfig(num_steps=steps, error_budget=error_budget, **settings))
    for i in range(steps):
        timestep = float(sigmas[i]) * 1000.0
        if darc is None:
            velocity = model(x, timestep)
        else:
            darc.begin_step(timestep)
            decision = darc.decide(x)
            if decision.action == "exact":
                velocity = model(x, timestep)
                darc.commit_exact(x, velocity, decision)
            else:
                velocity = decision.prediction
                darc.commit_transport(decision)
        x = x + (sigmas[i + 1] - sigmas[i]) * velocity
    return x, model.calls, darc


def test_signal_weight():
    assert signal_weight(0.0) == 1.0
    assert signal_weight(0.5) == pytest.approx(2.0)
    assert math.isfinite(signal_weight(1.0))


@pytest.mark.parametrize("settings", [
    dict(num_steps=3, error_budget=0.1),
    dict(num_steps=10, error_budget=0.0),
    dict(num_steps=10, error_budget=float("nan")),
    dict(num_steps=10, error_budget=0.1, max_transport_span=1),
    dict(num_steps=10, error_budget=0.1, minimum_alpha=2.0, maximum_alpha=1.0),
    dict(num_steps=10, error_budget=0.1, predictor="unknown"),
])
def test_config_validation(settings):
    with pytest.raises(ValueError):
        DarcController(DarcConfig(**settings))


def test_mandatory_calls_and_span_cap():
    _, calls, darc = sample(error_budget=1e9, steps=40)
    schedule = darc.schedule
    assert schedule[:3] == "EEE" and schedule[-1] == "E"
    assert "T" * 10 not in schedule                      # span cap m = 10: at most 9 predictions in a row
    assert "T" * 9 in schedule
    assert calls == schedule.count("E") == darc.report()["model_calls"]


def test_span_cap_setting():
    _, _, darc = sample(error_budget=1e9, steps=40, max_transport_span=4)
    assert "TTTT" not in darc.schedule and "TTT" in darc.schedule


def test_tiny_budget_calls_every_step():
    x_darc, calls, _ = sample(error_budget=1e-12, steps=30)
    x_full, full_calls, _ = sample(error_budget=None, steps=30)
    assert calls == full_calls == 30
    assert torch.equal(x_darc, x_full)


def test_budget_is_monotone_and_close():
    x_full, _, _ = sample(error_budget=None)
    previous = None
    for error_budget in (0.01, 0.1, 1.0):
        x, calls, _ = sample(error_budget=error_budget)
        assert float((x - x_full).norm() / x_full.norm()) < 0.2
        if previous is not None:
            assert calls <= previous
        previous = calls


def test_report_is_consistent():
    _, calls, darc = sample(error_budget=0.1, steps=40)
    report = darc.report()
    assert report["steps"] == 40 == len(report["decisions"]) == len(report["schedule"])
    assert report["model_calls"] == calls and report["predicted_steps"] == 40 - calls
    assert report["call_ratio"] == pytest.approx(calls / 40)
    assert sum(report["exact_reasons"].values()) == calls
    assert report["forecast_relative_rms"]["count"] == calls - 2      # the first two calls have no forecast to check


def test_new_trajectory_resets():
    darc = DarcController(DarcConfig(num_steps=6, error_budget=0.1))
    for timestep in (900.0, 700.0, 500.0):
        darc.begin_step(timestep)
    darc.begin_step(950.0)                               # the timestep went up: a new trajectory starts
    assert darc.current_step == 0 and darc.trajectory_resets == 2


def test_stacked_cfg_view():
    darc = DarcController(DarcConfig(num_steps=8, error_budget=0.1, stacked_cfg=True, guidance_scale=3.0))
    raw = torch.stack([torch.zeros(2, 2), torch.ones(2, 2)])
    assert torch.allclose(darc._solver_view(raw), torch.full((1, 2, 2), 3.0))
    odd = torch.ones(3, 2)
    assert darc._solver_view(odd) is odd                 # a batch that cannot be split is used as it is


def test_anchors_are_released_after_the_last_step():
    _, _, darc = sample(error_budget=0.1, steps=20)
    assert darc._anchors == [] and darc._blend_weight is None
