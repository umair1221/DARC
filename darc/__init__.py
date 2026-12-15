"""DARC: training-free acceleration of video world models by defect-adaptive reanchoring."""

from .controller import DarcConfig, DarcController, DarcDecision, signal_weight

__all__ = ["DarcConfig", "DarcController", "DarcDecision", "signal_weight"]
__version__ = "1.0.0"
