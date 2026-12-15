"""DARC for SANA-WM (https://github.com/NVlabs/Sana).

DARC wraps ``SanaMSVideoCamCtrl.forward``, the Stage-1 camera-controlled transformer. Each forward is one solver
step. On a predicted step the transformer is not run and the prediction is returned in its place, so the flow-Euler
sampler, the timestep grid and the refiner stage stay exactly as released. One controller is kept per model instance.
The noise level of a flow-matching step is sigma = t / 1000.

With classifier-free guidance the transformer sees the stacked [uncond, cond] batch. DARC anchors and predicts that
raw output and measures its defects on the guided output the sampler forms from it, so pass the sampler's CFG scale
(``config(...)`` below does this).

    from darc.integrations import sana_wm
    sana_wm.install(sana_wm.config(num_steps=60, error_budget=0.075, cfg_scale=5.0))
    ...  # run the official SANA-WM inference
    print(sana_wm.report()["model_calls"])
"""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Any

import torch

from ..controller import DarcConfig, DarcController

__all__ = ["config", "install", "report", "uninstall"]

_installed: DarcConfig | None = None
_original_forward: Callable[..., Any] | None = None
_controllers: list[DarcController] = []
_by_model: weakref.WeakKeyDictionary[torch.nn.Module, DarcController] = weakref.WeakKeyDictionary()


def config(num_steps: int, error_budget: float, cfg_scale: float = 5.0, **settings: Any) -> DarcConfig:
    """DARC settings for SANA-WM. ``cfg_scale`` must be the scale of the run (the official default is 5.0)."""
    return DarcConfig(num_steps=num_steps, error_budget=error_budget, stacked_cfg=cfg_scale > 1.0,
                      guidance_scale=float(cfg_scale), **settings)


def install(config: DarcConfig) -> None:
    """Install DARC on ``SanaMSVideoCamCtrl`` in this process (a second call with the same config is a no-op)."""
    global _installed, _original_forward
    config.validate()
    if _installed is not None:
        if _installed != config:
            raise RuntimeError("DARC is already installed with a different config.")
        return
    from diffusion.model.nets.sana_multi_scale_video_camctrl import SanaMSVideoCamCtrl

    original_forward = SanaMSVideoCamCtrl.forward

    def controller_for(model: torch.nn.Module) -> DarcController:
        controller = _by_model.get(model)
        if controller is None:
            controller = _by_model[model] = DarcController(config)
            _controllers.append(controller)
        return controller

    def darc_forward(model: torch.nn.Module, x: torch.Tensor, timestep: torch.Tensor, *args: Any, **kwargs: Any):
        darc = controller_for(model)
        darc.begin_step(timestep)
        decision = darc.decide(x)
        if decision.action == "exact":
            output = original_forward(model, x, timestep, *args, **kwargs)
            if not isinstance(output, torch.Tensor):
                raise RuntimeError(f"DARC expected a tensor model output, got {type(output)!r}.")
            darc.commit_exact(x, output, decision)
            return output
        darc.commit_transport(decision)
        return decision.prediction

    SanaMSVideoCamCtrl.forward = darc_forward
    _original_forward = original_forward
    _installed = config


def uninstall() -> None:
    """Restore the original ``SanaMSVideoCamCtrl.forward`` and forget all controllers."""
    global _installed, _original_forward
    if _installed is None:
        return
    from diffusion.model.nets.sana_multi_scale_video_camctrl import SanaMSVideoCamCtrl

    SanaMSVideoCamCtrl.forward = _original_forward
    _installed = None
    _original_forward = None
    _controllers.clear()
    _by_model.clear()


def report() -> dict[str, Any]:
    """DARC report of the Stage-1 model (totals plus one report per model instance if several were run)."""
    if not _controllers:
        raise RuntimeError("DARC is installed but observed no model forward.")
    reports = [controller.report() for controller in _controllers]
    if len(reports) == 1:
        return reports[0]
    steps = sum(r["steps"] for r in reports)
    calls = sum(r["model_calls"] for r in reports)
    return {"method": "darc", "steps": steps, "model_calls": calls, "predicted_steps": steps - calls,
            "call_ratio": calls / steps if steps else None, "schedule": "|".join(r["schedule"] for r in reports),
            "model_reports": reports}
