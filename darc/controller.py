"""DARC: the Defect-Adaptive Reanchoring Controller.

DARC sits between a video world model and its solver. At every solver step it either calls the model or predicts
the model's complete output from the two most recent fresh outputs (the anchors). Each fresh call is used twice. It
becomes a new anchor, and it measures how far the forecast saved before the call was from the true output. That
measured forecast defect, together with cheap geometry of the current state, is accumulated into an exposure score.
DARC calls the model again when the next prediction would take the score to the budget epsilon, or once
``max_transport_span`` steps have passed since the last call.

The solver, the timestep grid and the checkpoint are untouched. Only the choice between "call" and "predict" changes.

Per step k, the controller works with
    * the anchors j0 < j1 with their timesteps, compact state signatures z_j and outputs Y_j,
    * a schedule coordinate alpha_t (timestep progress past j1, relative to the anchor interval) and a state
      coordinate alpha_x (projection of the current signature displacement onto the anchor chord), mixed by the
      squared cosine between displacement and chord,
    * the prediction  Y_hat = H + beta * (S - H)  with the hold H = Y_j1 and the secant S = Y_j1 + alpha (Y_j1 - Y_j0),
      where beta in [0, 1] is refitted at every fresh call by least squares in the solver-facing view,
    * the exposure increment  d * gamma_k * (1 + w_ch * chord_deviation + w_q * min(|alpha_x - alpha_t|, q_max))
      * w(sigma_k),  where d is the last measured forecast defect (relative RMS, or w_betaq * beta * disagreement
      if larger), gamma_k the native timestep gap and w(sigma) = 1 / (1 - sigma) charges the defect relative to the
      signal left in the state at noise level sigma.

The first three steps and the last step always call the model.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch

__all__ = ["DarcConfig", "DarcController", "DarcDecision", "signal_weight"]

Action = Literal["exact", "transport"]
Predictor = Literal["secant", "calibrated_blend"]

_SIGNAL_FLOOR = 1.0e-3


def signal_weight(sigma: float) -> float:
    """Charge weight w(sigma) = 1 / (1 - sigma), floored so that sigma = 1 stays finite."""
    return 1.0 / max(1.0 - float(sigma), _SIGNAL_FLOOR)


@dataclass(frozen=True)
class DarcConfig:
    """DARC settings. ``error_budget`` (epsilon) is the only value set per model; every other default is shared.

    Paper symbols: epsilon = error_budget, m = max_transport_span, w_ch = transverse_weight,
    w_q = coordinate_disagreement_weight, q_max = maximum_coordinate_disagreement,
    w_betaq = embedded_disagreement_weight.
    """

    num_steps: int
    """Solver steps (model evaluations without DARC) in one trajectory. The last one is always a fresh call."""
    error_budget: float
    """Exposure budget epsilon. Larger values give fewer model calls."""
    max_transport_span: int = 10
    """Span cap m: at most m - 1 consecutive predicted steps after an anchor."""
    signature_values: int = 8192
    """Number of deterministically strided latent values kept as a state signature."""
    transverse_weight: float = 1.0
    coordinate_disagreement_weight: float = 1.0
    maximum_coordinate_disagreement: float = 1.0
    minimum_alpha: float = -0.25
    maximum_alpha: float = 2.0
    predictor: Predictor = "calibrated_blend"
    embedded_disagreement_weight: float = 1.0
    stacked_cfg: bool = False
    """True when the model output stacks [unconditional, conditional] along the batch and the solver sees
    uncond + g * (cond - uncond). DARC then measures defects and fits beta in that guided view (a batch that is not
    even is used as it is)."""
    guidance_scale: float = 1.0
    """Guidance scale g of the guided view (only used with ``stacked_cfg``; can also be set per step)."""

    def validate(self) -> None:
        if self.num_steps < 4:
            raise ValueError("DARC num_steps must be >= 4.")
        if not math.isfinite(self.error_budget) or self.error_budget <= 0.0:
            raise ValueError("DARC error_budget must be finite and positive.")
        if self.max_transport_span < 2:
            raise ValueError("DARC max_transport_span must be >= 2.")
        if self.signature_values < 64:
            raise ValueError("DARC signature_values must be >= 64.")
        for name in ("transverse_weight", "coordinate_disagreement_weight",
                     "maximum_coordinate_disagreement", "embedded_disagreement_weight"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"DARC {name} must be finite and non-negative.")
        if self.maximum_coordinate_disagreement <= 0.0:
            raise ValueError("DARC maximum_coordinate_disagreement must be positive.")
        if not (math.isfinite(self.minimum_alpha) and math.isfinite(self.maximum_alpha)):
            raise ValueError("DARC alpha bounds must be finite.")
        if self.minimum_alpha >= self.maximum_alpha:
            raise ValueError("DARC minimum_alpha must be below maximum_alpha.")
        if self.predictor not in ("secant", "calibrated_blend"):
            raise ValueError(f"Unknown DARC predictor {self.predictor!r}.")
        if not math.isfinite(self.guidance_scale):
            raise ValueError("DARC guidance_scale must be finite.")


@dataclass
class _Anchor:
    step: int
    timestep: float
    state_signature: torch.Tensor
    model_output: torch.Tensor


@dataclass
class DarcDecision:
    """Outcome of :meth:`DarcController.decide` for the current step."""

    action: Action
    reason: str
    prediction: torch.Tensor | None
    geometry: dict[str, Any] | None
    risk_increment: float
    projected_risk: float
    hold_prediction: torch.Tensor | None = None
    secant_prediction: torch.Tensor | None = None
    predictor_disagreement: float = 0.0


def _scalar_timestep(value: torch.Tensor | float | int) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().float().max().item())
    return float(value)


def _sample_signature(tensor: torch.Tensor, max_values: int) -> torch.Tensor:
    if tensor.ndim < 1:
        raise RuntimeError("DARC signatures require a batched tensor.")
    flat = tensor.detach().reshape(tensor.shape[0], -1)
    stride = max(1, flat.shape[1] // max_values)
    return flat[:, ::stride][:, :max_values].float()


def _relative_rms(exact: torch.Tensor, predicted: torch.Tensor) -> list[float]:
    exact_flat = exact.detach().float().flatten(1)
    predicted_flat = predicted.detach().float().flatten(1)
    numerator = (exact_flat - predicted_flat).square().mean(dim=1).sqrt()
    denominator = exact_flat.square().mean(dim=1).sqrt().clamp_min(1.0e-6)
    return [float(value) for value in (numerator / denominator).tolist()]


class DarcController:
    """One DARC trajectory controller.

    Typical use inside a sampling loop::

        darc = DarcController(DarcConfig(num_steps=len(timesteps), error_budget=0.1))
        for t, sigma in zip(timesteps, sigmas):
            darc.begin_step(t, sigma=sigma)
            decision = darc.decide(latents)
            if decision.action == "exact":
                output = model(latents, t)
                darc.commit_exact(latents, output, decision)
            else:
                output = decision.prediction
                darc.commit_transport(decision)
            latents = solver_step(latents, output, t)

    ``begin_step`` takes the native timestep (on a 0-1000 scale). The timestep gap divided by 1000 is the step size
    gamma used in the exposure score, and a timestep that goes up starts a new trajectory. Integrations that drive
    the controller by step index instead (sliding-window models) use :meth:`set_step`.
    """

    def __init__(self, config: DarcConfig) -> None:
        config.validate()
        self.config = config
        self.guidance_scale = float(config.guidance_scale)
        self._anchors: list[_Anchor] = []
        self._previous_timestep: float | None = None
        self._trajectory_step = 0
        self.current_step = -1
        self.current_timestep = 0.0
        self.current_delta_sigma = 0.0
        self.charge_weight = 1.0
        self._last_forecast_defect: float | None = None
        self._blend_weight: torch.Tensor | None = None
        self._accumulated_risk = 0.0
        self.trajectory_resets = 0
        self.exact_forwards = 0
        self.transported_forwards = 0
        self.records: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ stepping
    def begin_step(self, timestep: torch.Tensor | float | int, *, sigma: float | None = None,
                   charge_weight: float | None = None) -> None:
        """Start a solver step at ``timestep`` (0-1000 scale).

        The defect charge uses ``charge_weight`` if given, else ``signal_weight(sigma)``, else
        ``signal_weight(timestep / 1000)`` (the flow-matching convention sigma = t / 1000).
        """
        value = _scalar_timestep(timestep)
        reset = self._previous_timestep is None or value > self._previous_timestep + 1.0e-4
        if reset:
            self._reset_trajectory()
        else:
            self.current_delta_sigma = abs(value - self._previous_timestep) / 1000.0
        self.current_step = self._trajectory_step
        self.current_timestep = value
        self._trajectory_step += 1
        self._previous_timestep = value
        self._set_charge(charge_weight, sigma if sigma is not None else value / 1000.0)

    def set_step(self, step: int, delta_sigma: float, *, sigma: float | None = None,
                 charge_weight: float | None = None) -> None:
        """Index-driven stepping for window integrations: step k with step size ``delta_sigma``.

        The step index plays the role of the timestep in the schedule coordinate.
        """
        self.current_step = int(step)
        self.current_timestep = float(step)
        self.current_delta_sigma = float(delta_sigma)
        self._set_charge(charge_weight, sigma)

    def _set_charge(self, charge_weight: float | None, sigma: float | None) -> None:
        if charge_weight is not None:
            self.charge_weight = float(charge_weight)
        elif sigma is not None:
            self.charge_weight = signal_weight(sigma)
        else:
            self.charge_weight = 1.0
        if not math.isfinite(self.charge_weight) or self.charge_weight <= 0.0:
            raise ValueError(f"DARC charge weight must be finite and positive, got {self.charge_weight!r}.")

    def _reset_trajectory(self) -> None:
        self._anchors = []
        self._trajectory_step = 0
        self._last_forecast_defect = None
        self._blend_weight = None
        self._accumulated_risk = 0.0
        self.current_delta_sigma = 0.0
        self.trajectory_resets += 1

    # ------------------------------------------------------------------ views
    def _solver_view(self, tensor: torch.Tensor) -> torch.Tensor:
        """The quantity the solver consumes: the guided output when outputs are stacked [uncond, cond]."""
        if not self.config.stacked_cfg or tensor.shape[0] % 2 != 0:
            return tensor
        unconditioned, conditioned = tensor.chunk(2)
        return unconditioned + self.guidance_scale * (conditioned - unconditioned)

    @staticmethod
    def _expand_blend_weight(blend_weight: torch.Tensor, raw_batch_size: int) -> torch.Tensor:
        if blend_weight.shape[0] == raw_batch_size:
            return blend_weight
        if raw_batch_size % blend_weight.shape[0] != 0:
            raise RuntimeError("DARC could not broadcast the solver blend across raw branches.")
        return blend_weight.repeat(raw_batch_size // blend_weight.shape[0])

    # ------------------------------------------------------------------ prediction
    def _coordinates(self, state: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        if len(self._anchors) < 2:
            raise RuntimeError("DARC transport requires two exact anchors.")
        previous, latest = self._anchors[-2:]
        denominator = latest.timestep - previous.timestep
        time_alpha = 0.0 if abs(denominator) < 1.0e-8 else (self.current_timestep - latest.timestep) / denominator
        time_alpha = max(self.config.minimum_alpha, min(self.config.maximum_alpha, time_alpha))

        current_signature = _sample_signature(state, self.config.signature_values)
        chord = latest.state_signature - previous.state_signature
        displacement = current_signature - latest.state_signature
        chord_energy = chord.square().sum(dim=1).clamp_min(1.0e-8)
        displacement_energy = displacement.square().sum(dim=1).clamp_min(1.0e-8)
        dot = (displacement * chord).sum(dim=1)
        state_alpha = (dot / chord_energy).clamp(self.config.minimum_alpha, self.config.maximum_alpha)
        cosine = dot / (chord_energy.sqrt() * displacement_energy.sqrt())
        confidence = cosine.abs().clamp(0.0, 1.0).square()
        alpha = confidence * state_alpha + (1.0 - confidence) * time_alpha

        projected = state_alpha.unsqueeze(1) * chord
        transverse_ratio = (displacement - projected).square().sum(dim=1).sqrt() / displacement_energy.sqrt()
        return alpha, {
            "time_alpha": time_alpha,
            "state_alpha": [float(v) for v in state_alpha.tolist()],
            "directional_confidence": [float(v) for v in confidence.tolist()],
            "transport_alpha": [float(v) for v in alpha.tolist()],
            "transverse_ratio": [float(v) for v in transverse_ratio.tolist()],
        }

    def predict(self, state: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any], torch.Tensor, torch.Tensor, float]:
        """Predicted output at the current step, with the geometry, hold, secant and their disagreement."""
        previous, latest = self._anchors[-2:]
        alpha, geometry = self._coordinates(state)
        broadcast = alpha.reshape(alpha.shape[0], *([1] * (latest.model_output.ndim - 1)))
        hold = latest.model_output
        secant = latest.model_output + broadcast.to(latest.model_output.dtype) * (
            latest.model_output - previous.model_output)
        disagreement = max(_relative_rms(self._solver_view(secant), self._solver_view(hold)))
        if self.config.predictor == "secant":
            prediction = secant
            blend_weight = torch.ones(self._solver_view(secant).shape[0], device=secant.device, dtype=torch.float32)
        else:
            blend_weight = self._blend_weight
            if blend_weight is None:
                blend_weight = torch.zeros(self._solver_view(secant).shape[0], device=secant.device,
                                           dtype=torch.float32)
            raw_blend_weight = self._expand_blend_weight(blend_weight, secant.shape[0])
            blend = raw_blend_weight.reshape(raw_blend_weight.shape[0], *([1] * (secant.ndim - 1))).to(secant.dtype)
            prediction = hold + blend * (secant - hold)
        geometry["predictor"] = self.config.predictor
        geometry["blend_weight"] = [float(v) for v in blend_weight.tolist()]
        geometry["embedded_disagreement"] = disagreement
        return prediction, geometry, hold, secant, disagreement

    def _calibrate_blend(self, exact: torch.Tensor, hold: torch.Tensor,
                         secant: torch.Tensor) -> tuple[torch.Tensor, dict[str, list[float]]]:
        exact_signature = _sample_signature(self._solver_view(exact), self.config.signature_values)
        hold_signature = _sample_signature(self._solver_view(hold), self.config.signature_values)
        secant_signature = _sample_signature(self._solver_view(secant), self.config.signature_values)
        direction = secant_signature - hold_signature
        target = exact_signature - hold_signature
        denominator = direction.square().sum(dim=1).clamp_min(1.0e-8)
        blend = ((target * direction).sum(dim=1) / denominator).clamp(0.0, 1.0)
        blended_signature = hold_signature + blend.unsqueeze(1) * direction
        return blend.detach(), {
            "weight": [float(v) for v in blend.tolist()],
            "hold_relative_rms": _relative_rms(exact_signature, hold_signature),
            "secant_relative_rms": _relative_rms(exact_signature, secant_signature),
            "blended_relative_rms": _relative_rms(exact_signature, blended_signature),
        }

    # ------------------------------------------------------------------ routing
    def decide(self, state: torch.Tensor) -> DarcDecision:
        """Decide whether the current step calls the model ("exact") or uses the prediction ("transport")."""
        if self.current_step <= 1:
            return DarcDecision("exact", "bootstrap", None, None, 0.0, 0.0)
        prediction, geometry, hold, secant, disagreement = self.predict(state)
        if self.current_step == 2:
            return DarcDecision("exact", "bootstrap_calibration", prediction, geometry, 0.0, 0.0,
                                hold, secant, disagreement)
        if self.current_step == self.config.num_steps - 1:
            return DarcDecision("exact", "terminal", prediction, geometry, 0.0, self._accumulated_risk,
                                hold, secant, disagreement)
        if self._last_forecast_defect is None:
            return DarcDecision("exact", "missing_defect_calibration", prediction, geometry, 0.0,
                                self._accumulated_risk, hold, secant, disagreement)

        transverse = max(geometry["transverse_ratio"])
        disagreement = max(abs(v - geometry["time_alpha"]) for v in geometry["state_alpha"])
        bounded_disagreement = min(disagreement, self.config.maximum_coordinate_disagreement)
        inflation = (1.0 + self.config.transverse_weight * transverse
                     + self.config.coordinate_disagreement_weight * bounded_disagreement)
        defect_estimate = self._last_forecast_defect
        if self.config.predictor == "calibrated_blend":
            blend_scale = float(self._blend_weight.abs().max().item()) if self._blend_weight is not None else 0.0
            defect_estimate = max(defect_estimate,
                                  self.config.embedded_disagreement_weight * blend_scale * disagreement)
        # Measured defect x step size x geometry inflation, charged relative to the signal left in the state.
        risk_increment = defect_estimate * self.current_delta_sigma * inflation * self.charge_weight
        projected_risk = self._accumulated_risk + risk_increment
        span = self.current_step - self._anchors[-1].step
        if projected_risk >= self.config.error_budget:
            action: Action = "exact"
            reason = "error_budget"
        elif span >= self.config.max_transport_span:
            action = "exact"
            reason = "maximum_span"
        else:
            action = "transport"
            reason = "within_budget"
        return DarcDecision(action, reason, prediction, geometry, risk_increment, projected_risk,
                            hold, secant, disagreement)

    def forced_exact(self, reason: str, state: torch.Tensor | None = None) -> DarcDecision:
        """A fresh call imposed by the integration (e.g. a chunk boundary). Keeps the forecast for feedback."""
        pred = geo = hold = sec = None
        dis = 0.0
        if state is not None and len(self._anchors) >= 2 and self.current_step > 1:
            pred, geo, hold, sec, dis = self.predict(state)
        return DarcDecision("exact", reason, pred, geo, 0.0, self._accumulated_risk, hold, sec, dis)

    # ------------------------------------------------------------------ commits
    def commit_exact(self, state: torch.Tensor, model_output: torch.Tensor, decision: DarcDecision) -> None:
        """Record a fresh model output: measure the saved forecast, refit beta, and re-anchor."""
        forecast_defect = None
        blend_calibration = None
        if decision.prediction is not None:
            forecast_defect = _relative_rms(self._solver_view(model_output), self._solver_view(decision.prediction))
            self._last_forecast_defect = max(forecast_defect)
        if (self.config.predictor == "calibrated_blend" and decision.hold_prediction is not None
                and decision.secant_prediction is not None):
            self._blend_weight, blend_calibration = self._calibrate_blend(
                model_output, decision.hold_prediction, decision.secant_prediction)
        self._anchors.append(_Anchor(
            step=self.current_step, timestep=self.current_timestep,
            state_signature=_sample_signature(state, self.config.signature_values).detach(),
            model_output=model_output.detach()))
        self._anchors = self._anchors[-2:]
        self._accumulated_risk = 0.0
        self.exact_forwards += 1
        self.records.append({
            "step": self.current_step, "timestep": self.current_timestep, "delta_sigma": self.current_delta_sigma,
            "charge_weight": self.charge_weight, "action": "exact", "reason": decision.reason,
            "forecast_relative_rms": forecast_defect, "blend_calibration": blend_calibration,
            "risk_before_reanchor": decision.projected_risk, "next_defect_estimate": self._last_forecast_defect,
        })
        if self.current_step == self.config.num_steps - 1:
            self.release()

    def commit_transport(self, decision: DarcDecision) -> None:
        """Record a predicted step."""
        if decision.prediction is None:
            raise RuntimeError("DARC transport decision without a prediction.")
        self._accumulated_risk = decision.projected_risk
        self.transported_forwards += 1
        self.records.append({
            "step": self.current_step, "timestep": self.current_timestep, "delta_sigma": self.current_delta_sigma,
            "charge_weight": self.charge_weight, "action": "transport", "reason": decision.reason,
            "risk_increment": decision.risk_increment, "accumulated_risk": self._accumulated_risk,
            "defect_estimate": self._last_forecast_defect, "transport_alpha": (decision.geometry or {}).get(
                "transport_alpha"),
        })

    def release(self) -> None:
        """Free the anchor tensors (done automatically after the terminal step)."""
        self._anchors = []
        self._blend_weight = None

    # ------------------------------------------------------------------ reporting
    @property
    def schedule(self) -> str:
        """One character per step: 'E' for a model call, 'T' for a predicted (transported) output."""
        return "".join("E" if r["action"] == "exact" else "T" for r in self.records)

    def report(self) -> dict[str, Any]:
        """Summary of everything this controller has routed: call counts, the schedule and the per-step decisions."""
        defects = [v for r in self.records for v in (r.get("forecast_relative_rms") or [])]
        reasons: dict[str, int] = {}
        for r in self.records:
            if r["action"] == "exact":
                reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
        steps = self.exact_forwards + self.transported_forwards
        return {
            "method": "darc",
            "config": asdict(self.config),
            "steps": steps,
            "model_calls": self.exact_forwards,
            "predicted_steps": self.transported_forwards,
            "call_ratio": self.exact_forwards / steps if steps else None,
            "trajectories": max(self.trajectory_resets, 1),
            "exact_reasons": reasons,
            "schedule": self.schedule,
            "forecast_relative_rms": {
                "count": len(defects),
                "mean": sum(defects) / len(defects) if defects else None,
                "max": max(defects) if defects else None,
            },
            "decisions": list(self.records),
        }
