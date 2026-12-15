"""Resistance-oriented interaction primitives.

The current signature is a transparent feature baseline. It is not yet a
learned representation and should be replaced or compared with a trained
encoder only after the measurement protocol is stable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class ContactResidual:
    score: float
    detected: bool
    residual: NDArray[np.float64]


class ContactResidualDetector:
    """Detect departures from a learned free-space prediction."""

    def __init__(self, threshold: float) -> None:
        if threshold < 0:
            raise ValueError("threshold must be non-negative")
        self.threshold = float(threshold)

    def detect(self, predicted: ArrayLike, observed: ArrayLike) -> ContactResidual:
        prediction = np.asarray(predicted, dtype=np.float64)
        observation = np.asarray(observed, dtype=np.float64)
        if prediction.shape != observation.shape:
            raise ValueError("predicted and observed states must have identical shapes")
        if not np.isfinite(prediction).all() or not np.isfinite(observation).all():
            raise ValueError("states must contain only finite values")
        residual = observation - prediction
        score = float(np.linalg.norm(residual.ravel(), ord=2))
        return ContactResidual(score, score >= self.threshold, residual)


@dataclass(frozen=True)
class ResistanceSignature:
    """Descriptive features extracted from one action–force–motion probe.

    Force and displacement are vector time series with shape (T, D). The
    signature captures response magnitude, movement, work proxy and a
    simple force/displacement slope. It is not a unique physical identifier.
    """

    peak_force: float
    mean_force: float
    force_std: float
    total_displacement: float
    work_proxy: float
    force_displacement_slope: float

    @classmethod
    def from_trace(
        cls, force: ArrayLike, displacement: ArrayLike
    ) -> "ResistanceSignature":
        forces = np.asarray(force, dtype=np.float64)
        motion = np.asarray(displacement, dtype=np.float64)
        if forces.ndim != 2 or motion.ndim != 2:
            raise ValueError("force and displacement must have shape (T, D)")
        if forces.shape != motion.shape or forces.shape[0] < 2:
            raise ValueError("traces must have matching (T, D) shapes with T >= 2")
        if not np.isfinite(forces).all() or not np.isfinite(motion).all():
            raise ValueError("traces must contain only finite values")

        force_norm = np.linalg.norm(forces, axis=1)
        displacement_norm = np.linalg.norm(motion, axis=1)
        increments = np.diff(motion, axis=0)
        work_proxy = float(np.sum(np.abs(np.sum(forces[1:] * increments, axis=1))))

        x = displacement_norm - displacement_norm.mean()
        y = force_norm - force_norm.mean()
        denominator = float(np.dot(x, x))
        slope = float(np.dot(x, y) / denominator) if denominator > 1e-12 else 0.0

        return cls(
            peak_force=float(force_norm.max()),
            mean_force=float(force_norm.mean()),
            force_std=float(force_norm.std()),
            total_displacement=float(np.linalg.norm(np.diff(motion, axis=0), axis=1).sum()),
            work_proxy=work_proxy,
            force_displacement_slope=slope,
        )

    def as_array(self) -> NDArray[np.float64]:
        return np.asarray(
            [
                self.peak_force,
                self.mean_force,
                self.force_std,
                self.total_displacement,
                self.work_proxy,
                self.force_displacement_slope,
            ],
            dtype=np.float64,
        )
