"""DARC for Cosmos-Predict2.5 (https://github.com/nvidia-cosmos/cosmos-predict2.5).

DARC wraps the guided velocity function that ``get_velocity_fn_from_batch`` returns, after the conditional and
unconditional predictions have been combined by classifier-free guidance. One fresh call therefore costs the two DiT
forwards of CFG, and a predicted step costs none. The rectified-flow sampler, its timesteps and the decoder are
unchanged. The noise level of a step is sigma = t / 1000.

    from darc.integrations import cosmos
    handle = cosmos.install(inference.pipe.model, error_budget=0.25)
    handle.begin_sample("prompt_0")
    inference.generate([sample], output_dir)
    report = handle.end_sample()

The number of solver steps of a trajectory is read from the model's sample scheduler when the velocity function is
built (the scheduler's timesteps are set just before). ``end_sample`` checks that every one of them was visited.
Autoregressive generation samples one trajectory per chunk, and each chunk gets its own controller.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from types import MethodType
from typing import Any

import torch

from ..controller import DarcConfig, DarcController

__all__ = ["DarcHandle", "GuidedVelocityDarc", "install"]

GuidedVelocityFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


class GuidedVelocityDarc:
    """Callable that replaces one trajectory's guided velocity function."""

    def __init__(self, velocity_fn: GuidedVelocityFn, config: DarcConfig) -> None:
        self.velocity_fn = velocity_fn
        self.darc = DarcController(config)

    def __call__(self, noise: torch.Tensor, state: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        self.darc.begin_step(timestep)
        decision = self.darc.decide(state)
        if decision.action == "exact":
            output = self.velocity_fn(noise, state, timestep)
            if not isinstance(output, torch.Tensor) or output.shape != state.shape:
                raise RuntimeError("Cosmos DARC expected a guided velocity with the state's shape.")
            self.darc.commit_exact(state, output, decision)
            return output
        self.darc.commit_transport(decision)
        return decision.prediction


class DarcHandle:
    """DARC installed on one diffusion model, with an explicit per-sample lifecycle.

    Between ``begin_sample`` and ``end_sample`` every trajectory the model samples is routed by DARC. Outside that
    window the model runs unchanged.
    """

    def __init__(self, diffusion_model: Any, config: DarcConfig) -> None:
        config.validate()
        original = getattr(diffusion_model, "get_velocity_fn_from_batch", None)
        if not callable(original):
            raise TypeError("Cosmos DARC requires diffusion_model.get_velocity_fn_from_batch.")
        if getattr(diffusion_model, "_darc_handle", None) is not None:
            raise RuntimeError("This diffusion model already has a DARC handle.")
        self.diffusion_model = diffusion_model
        self.config = config
        self._original = original
        self._sample_id: str | None = None
        self._trajectories: list[GuidedVelocityDarc] = []

        def get_velocity_fn(model: Any, *args: Any, **kwargs: Any) -> GuidedVelocityFn:
            velocity_fn = self._original(*args, **kwargs)
            if self._sample_id is None:
                return velocity_fn
            wrapped = GuidedVelocityDarc(velocity_fn, self._trajectory_config(model))
            self._trajectories.append(wrapped)
            return wrapped

        diffusion_model.get_velocity_fn_from_batch = MethodType(get_velocity_fn, diffusion_model)
        diffusion_model._darc_handle = self

    def _trajectory_config(self, model: Any) -> DarcConfig:
        timesteps = getattr(getattr(model, "sample_scheduler", None), "timesteps", None)
        if timesteps is not None and len(timesteps) >= 4:
            return replace(self.config, num_steps=len(timesteps))
        return self.config

    def begin_sample(self, sample_id: str) -> None:
        if self._sample_id is not None:
            raise RuntimeError(f"DARC sample {self._sample_id!r} is still active.")
        self._sample_id = str(sample_id)
        self._trajectories = []

    def end_sample(self) -> dict[str, Any]:
        """Close the sample and return its report (totals over all of its trajectories)."""
        if self._sample_id is None:
            raise RuntimeError("DARC end_sample called without begin_sample.")
        sample_id, trajectories = self._sample_id, self._trajectories
        self._sample_id, self._trajectories = None, []
        if not trajectories:
            raise RuntimeError(f"DARC observed no sampling trajectory for sample {sample_id!r}.")
        reports = []
        for trajectory in trajectories:
            report = trajectory.darc.report()
            expected = trajectory.darc.config.num_steps
            if report["steps"] != expected:
                raise RuntimeError(f"Observed {report['steps']} guided steps but DARC expected {expected}.")
            reports.append(report)
        steps = sum(r["steps"] for r in reports)
        calls = sum(r["model_calls"] for r in reports)
        return {
            "method": "darc",
            "sample_id": sample_id,
            "trajectories": len(reports),
            "steps": steps,
            "model_calls": calls,
            "predicted_steps": steps - calls,
            "call_ratio": calls / steps,
            "dit_forwards": 2 * calls,
            "schedule": "|".join(r["schedule"] for r in reports),
            "trajectory_reports": reports,
        }

    def uninstall(self) -> None:
        """Restore the model's original velocity function."""
        self.diffusion_model.get_velocity_fn_from_batch = self._original
        self.diffusion_model._darc_handle = None


def install(diffusion_model: Any, *, error_budget: float, num_steps: int = 36, **settings: Any) -> DarcHandle:
    """Install DARC on a Cosmos diffusion model (``Inference(...).pipe.model``).

    ``num_steps`` is only a fallback for samplers without ``sample_scheduler.timesteps``.
    """
    return DarcHandle(diffusion_model, DarcConfig(num_steps=num_steps, error_budget=error_budget, **settings))
