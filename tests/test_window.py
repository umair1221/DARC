"""The sliding-window integration (MiniWorld, Astra) on toy rollouts (CPU, no model weights)."""
from __future__ import annotations

import pytest
import torch
from conftest import ToyModel

from darc.integrations.window import WindowDarc, window_charge


def test_window_charge():
    assert window_charge(timestep=torch.tensor([500.0])) == pytest.approx(2.0)
    levels = torch.tensor([[0.0, 0.5, 0.75]])
    assert window_charge(noise_levels=levels) == pytest.approx((2.0 + 4.0) / 2)      # clean frames are left out
    assert window_charge() == 1.0


def test_single_trajectory_window():
    """Astra style: one window, one trajectory, first and last step forced."""
    model = ToyModel()
    darc = WindowDarc(error_budget=0.05)
    darc.begin_sample("clip")
    x = torch.randn(1, 4, 3, 6, 6)
    steps = 30
    sigmas = torch.linspace(1.0, 0.0, steps + 1)
    for i in range(steps):
        forced = "first" if i == 0 else ("last" if i == steps - 1 else None)
        state = x.clone()
        velocity = darc.step(step=i, num_steps=steps, window=(0, 3), state=state, forced=forced,
                             velocity_fn=lambda _state=state, _i=i: model(_state, 1000 * sigmas[_i]),
                             step_size=float(sigmas[i] - sigmas[i + 1]),
                             timestep=torch.tensor([1000 * float(sigmas[i])]))
        x = x + (sigmas[i + 1] - sigmas[i]) * velocity
    assert darc.schedule[0] == "E"
    report = darc.end_sample()
    assert report["schedule"][0] == "E" and report["schedule"][-1] == "E"
    assert report["model_calls"] == model.calls < steps
    assert report["exact_reasons"]["first"] == report["exact_reasons"]["last"] == 1


def test_sliding_window_keeps_predicting_across_slides():
    """MiniWorld style: the window slides over the frames and anchors are re-expressed on the new window."""
    model = ToyModel()
    darc = WindowDarc(error_budget=1e9)                   # a huge budget: only forced and uncovered steps call
    darc.begin_sample("clip")
    total, width, steps_per_slide = 8, 4, 6
    steps = (total - width + 1) * steps_per_slide
    frames = torch.randn(1, 4, total, 6, 6)
    for step in range(steps):
        start = step // steps_per_slide
        window = (start, start + width)
        state = frames[:, :, window[0]:window[1]].clone()
        levels = torch.linspace(0.2, 0.9, width).unsqueeze(0)
        forced = "first" if step == 0 else ("last" if step == steps - 1 else None)
        velocity = darc.step(step=step, num_steps=steps, window=window, state=state, forced=forced,
                             velocity_fn=lambda _state=state: model(_state, 500.0), step_size=0.02,
                             noise_levels=levels)
        assert velocity.shape == state.shape
        frames[:, :, window[0]:window[1]] = state - 0.02 * velocity
    report = darc.end_sample()
    assert report["exact_reasons"]["uncovered"] == total - width      # one fresh call after every slide
    assert "T" in report["schedule"] and report["model_calls"] == model.calls < steps


def test_lifecycle_errors():
    darc = WindowDarc(error_budget=0.1)
    with pytest.raises(RuntimeError):
        darc.end_sample()
    darc.begin_sample("a")
    with pytest.raises(RuntimeError):
        darc.begin_sample("b")
