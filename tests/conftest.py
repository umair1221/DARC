"""Shared helpers for the CPU tests: a toy model and a toy flow-matching sampler."""
from __future__ import annotations

import math

import pytest
import torch


class ToyModel:
    """Smooth deterministic output that depends on the state and the timestep."""

    def __init__(self, channels: int = 4, seed: int = 0) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.weight = torch.randn(channels, channels, generator=generator) / math.sqrt(channels)
        self.calls = 0

    def __call__(self, x: torch.Tensor, timestep: float) -> torch.Tensor:
        self.calls += 1
        sigma = float(timestep) / 1000.0
        return torch.tanh(torch.einsum("bc...,cd->bd...", x, self.weight)) * (1.2 - sigma) + 0.1 * sigma


def flow_sigmas(steps: int, shift: float = 3.0) -> torch.Tensor:
    """Shifted flow-matching noise levels from 1 to 0 (steps + 1 values)."""
    sigmas = torch.linspace(1.0, 0.0, steps + 1)
    return shift * sigmas / (1 + (shift - 1) * sigmas)


@pytest.fixture
def toy_model() -> ToyModel:
    return ToyModel()
