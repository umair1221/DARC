"""DARC for sliding-window and diffusion-forcing world models (MiniWorld, Astra).

These models denoise a window of latent frames. DARC makes one decision per window step on the guided window
velocity. The model's sampling loop calls :meth:`WindowDarc.step` with a closure that computes the guided velocity
of the current window, and applies the returned velocity with its own solver update.

    MiniWorld  Diffusion forcing over a FIFO window of chunks at different noise levels. Cached anchors are tagged
               with the global latent frame at which they start and are re-expressed on the current window, so a
               slide keeps the overlap. The loop passes the window's per-frame noise levels, and the defect charge
               is the mean of 1 / (1 - t) over the frames that are still noisy.
    Astra      Each window of new frames is its own 50-step flow-matching trajectory with a fixed clean context.
               DARC starts afresh for every window and the charge is 1 / (1 - t / 1000) of the step's timestep.

The loop decides when a fresh call is mandatory and passes the reason as ``forced`` (first and last step, a chunk's
first or final step). Everything between is DARC's choice.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any

import torch

from ..controller import DarcConfig, DarcController, _Anchor, _sample_signature, signal_weight

__all__ = ["WindowController", "WindowDarc", "window_charge"]

_FRAME_AXIS = 2  # latents are (batch, channels, frames, height, width)


def _crop(tensor: torch.Tensor, tensor_start: int, start: int, end: int) -> torch.Tensor | None:
    """``tensor`` (whose first frame is global frame ``tensor_start``) cut to frames [start, end), or None if it
    does not cover them."""
    frames = tensor.shape[_FRAME_AXIS]
    if start < tensor_start or end > tensor_start + frames:
        return None
    return tensor.narrow(_FRAME_AXIS, start - tensor_start, end - start)


def _overlap(source: torch.Tensor, source_start: int, target: torch.Tensor,
             target_start: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Views of the frames that ``source`` and ``target`` share, or None if they share none."""
    low = max(source_start, target_start)
    high = min(source_start + source.shape[_FRAME_AXIS], target_start + target.shape[_FRAME_AXIS])
    if high <= low:
        return None
    return (source.narrow(_FRAME_AXIS, low - source_start, high - low),
            target.narrow(_FRAME_AXIS, low - target_start, high - low))


class WindowController(DarcController):
    """DARC controller whose two anchors are re-expressed on the current window before every decision."""

    def __init__(self, config: DarcConfig) -> None:
        super().__init__(config)
        # The last two fresh calls on their own windows: (first global frame, step, state, output).
        self._calls: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []

    def realign(self, start: int, end: int) -> bool:
        """Rebuild the two anchors on the window of global frames [start, end). True if both are usable.

        The latest call must cover the window. Frames that the older call also covers take its values, and the
        remaining frames fall back to the latest call.
        """
        if len(self._calls) < 2:
            return False
        latest_start, _, latest_state, latest_output = self._calls[-1]
        base_state = _crop(latest_state, latest_start, start, end)
        base_output = _crop(latest_output, latest_start, start, end)
        if base_state is None or base_output is None:
            return False
        anchors = []
        for call_start, call_step, call_state, call_output in self._calls[-2:]:
            state, output = base_state.clone(), base_output.clone()
            shared_state = _overlap(call_state, call_start, state, start)
            shared_output = _overlap(call_output, call_start, output, start)
            if shared_state is not None and shared_output is not None:
                shared_state[1].copy_(shared_state[0])
                shared_output[1].copy_(shared_output[0])
            anchors.append(_Anchor(step=call_step, timestep=float(call_step),
                                   state_signature=_sample_signature(state, self.config.signature_values),
                                   model_output=output))
        self._anchors = anchors
        return True

    def remember_call(self, start: int, state: torch.Tensor, output: torch.Tensor) -> None:
        """Keep a fresh call made on the window that starts at global frame ``start``."""
        self._calls.append((start, self.current_step, state.detach().clone(), output.detach().clone()))
        del self._calls[:-2]

    def release(self) -> None:
        super().release()
        self._calls = []


def window_charge(timestep: Any = None, noise_levels: torch.Tensor | None = None) -> float:
    """Defect charge of a window step: 1 / (1 - t/1000) for a timestep, or the mean of 1 / (1 - t) over the noisy
    frames of a per-frame noise-level tensor (values in [0, 1])."""
    if timestep is not None:
        return signal_weight(float(torch.as_tensor(timestep).float().max()) / 1000.0)
    if noise_levels is not None:
        levels = noise_levels.float()
        levels = levels[levels > 0]
        if levels.numel():
            return float((1.0 / (1.0 - levels).clamp_min(1.0e-3)).mean())
    return 1.0


class WindowDarc:
    """DARC for one sample of a window model.

    Call ``begin_sample`` before a rollout, ``step`` once per window step, and ``end_sample`` for the report::

        darc = WindowDarc(error_budget=0.2)
        darc.begin_sample("clip_0")
        for step in range(num_steps):
            velocity = darc.step(step=step, num_steps=num_steps, window=(first_frame, last_frame + 1),
                                 state=window_latents, velocity_fn=guided_velocity, step_size=abs(dt),
                                 forced=reason_or_none, noise_levels=per_frame_levels)
            ...  # the model's own solver update with ``velocity``
        report = darc.end_sample()
    """

    def __init__(self, error_budget: float, max_transport_span: int = 10, **settings: Any) -> None:
        self.settings = dict(settings, error_budget=float(error_budget), max_transport_span=int(max_transport_span))
        self.sample_id: str | None = None
        self._controller: WindowController | None = None
        self._reasons: Counter[str] = Counter()
        self._schedule: list[str] = []

    def begin_sample(self, sample_id: str) -> None:
        if self.sample_id is not None:
            raise RuntimeError(f"DARC sample {self.sample_id!r} is still active.")
        self.sample_id = str(sample_id)
        self._controller = None
        self._reasons = Counter()
        self._schedule = []

    def end_sample(self) -> dict[str, Any]:
        if self.sample_id is None:
            raise RuntimeError("DARC end_sample called without begin_sample.")
        steps = len(self._schedule)
        calls = self._schedule.count("E")
        report = {"method": "darc", "settings": self.settings, "sample_id": self.sample_id, "steps": steps,
                  "model_calls": calls, "call_ratio": calls / max(steps, 1), "exact_reasons": dict(self._reasons),
                  "schedule": "".join(self._schedule)}
        if self._controller is not None:
            report["forecast_relative_rms"] = self._controller.report()["forecast_relative_rms"]
            self._controller.release()
        self._controller = None
        self.sample_id = None
        return report

    @property
    def schedule(self) -> str:
        """Schedule of the active sample so far: 'E' for a model call, 'T' for a predicted velocity."""
        return "".join(self._schedule)

    def step(self, *, step: int, num_steps: int, window: tuple[int, int], state: torch.Tensor,
             velocity_fn: Callable[[], torch.Tensor], step_size: float, forced: str | None = None,
             timestep: Any = None, noise_levels: torch.Tensor | None = None) -> torch.Tensor:
        """Guided velocity for one window step, from the model or from DARC's prediction.

        Args:
            step: index of this step in the rollout (or in the window's own trajectory).
            num_steps: number of steps of that rollout or trajectory.
            window: global latent frames [start, end) that ``state`` covers.
            state: the window latents the model would see at this step.
            velocity_fn: computes the guided velocity of the window. Called only when DARC needs a fresh output.
            step_size: noise-level change of this step (the mean over the frames that are updated).
            forced: reason for a mandatory fresh call, or None to let DARC decide.
            timestep: timestep of the step on a 0-1000 scale (single-trajectory windows).
            noise_levels: per-frame noise levels in [0, 1] (diffusion forcing). Give this or ``timestep``.
        """
        if self.sample_id is None:
            raise RuntimeError("DARC step called outside begin_sample/end_sample.")
        if self._controller is None:
            self._controller = WindowController(DarcConfig(num_steps=int(num_steps), **self.settings))
        darc = self._controller
        darc.set_step(step, step_size, charge_weight=window_charge(timestep, noise_levels))
        aligned = darc.realign(*window)
        if forced or not aligned:
            reason = forced or ("bootstrap" if step <= 1 else "uncovered")
            decision = darc.forced_exact(reason, state if aligned and step > 1 else None)
        else:
            decision = darc.decide(state)
        self._reasons[decision.reason] += 1
        if decision.action == "exact":
            velocity = velocity_fn()
            darc.commit_exact(state, velocity, decision)
            darc.remember_call(window[0], state, velocity)
            self._schedule.append("E")
            return velocity
        darc.commit_transport(decision)
        self._schedule.append("T")
        return decision.prediction
