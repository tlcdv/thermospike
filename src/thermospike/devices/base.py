"""Common interface of the device layer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class OperatingConditions:
    """Ambient conditions a device works in.

    temperature_k:
        Ambient temperature in kelvin.
    dose_gy:
        Total ionising dose in gray. Kept in the interface so that medical and
        space use share one device description. A device model states what it
        does with it; the HfOx models in this package ignore it (see their
        documentation for the evidence and its limits).
    """

    temperature_k: float = 293.0
    dose_gy: float = 0.0

    def __post_init__(self):
        if self.temperature_k <= 0:
            raise ValueError("temperature must be positive (kelvin)")
        if self.dose_gy < 0:
            raise ValueError("dose cannot be negative")


class MemristiveDevice(Protocol):
    """What the rest of the library needs from a programmable conductance."""

    def conductance(self, state: np.ndarray) -> np.ndarray:
        """Read conductance [S] of each device for its state."""
        ...

    def potentiate(self, state: np.ndarray, pulses: np.ndarray) -> np.ndarray:
        """State after ``pulses`` identical SET pulses (per device)."""
        ...

    def depress(self, state: np.ndarray, pulses: np.ndarray) -> np.ndarray:
        """State after ``pulses`` identical RESET pulses (per device)."""
        ...
