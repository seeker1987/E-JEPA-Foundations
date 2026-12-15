"""A small baseline for predicting free-space sensorimotor consequences.

This is an intentionally simple reference model. It establishes the residual
signal needed by the contact detector before a recurrent neural world model is
introduced.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


class LinearFreeSpaceModel:
    """Ridge-regression predictor for next proprioceptive state.

    Inputs are concatenated current proprioception and action. Training data
    must come from free-space transitions; contact transitions are excluded.
    """

    def __init__(self, ridge: float = 1e-5) -> None:
        if ridge < 0:
            raise ValueError("ridge must be non-negative")
        self.ridge = float(ridge)
        self.weights: NDArray[np.float64] | None = None
        self.input_dim: int | None = None

    @staticmethod
    def _as_2d(values: ArrayLike, name: str) -> NDArray[np.float64]:
        array = np.asarray(values, dtype=np.float64)
        if array.ndim == 1:
            array = array[None, :]
        if array.ndim != 2:
            raise ValueError(f"{name} must be a 1D or 2D array")
        if not np.isfinite(array).all():
            raise ValueError(f"{name} must contain only finite values")
        return array

    def fit(
        self,
        proprioception: ArrayLike,
        actions: ArrayLike,
        next_proprioception: ArrayLike,
    ) -> "LinearFreeSpaceModel":
        state = self._as_2d(proprioception, "proprioception")
        action = self._as_2d(actions, "actions")
        target = self._as_2d(next_proprioception, "next_proprioception")
        if not (len(state) == len(action) == len(target)):
            raise ValueError("training arrays must have the same number of rows")

        features = np.concatenate([state, action], axis=1)
        design = np.concatenate(
            [features, np.ones((len(features), 1), dtype=np.float64)], axis=1
        )
        penalty = np.eye(design.shape[1], dtype=np.float64) * self.ridge
        penalty[-1, -1] = 0.0  # Do not regularise the intercept.
        self.weights = np.linalg.solve(design.T @ design + penalty, design.T @ target)
        self.input_dim = features.shape[1]
        return self

    def predict(self, proprioception: ArrayLike, actions: ArrayLike) -> NDArray[np.float64]:
        if self.weights is None or self.input_dim is None:
            raise RuntimeError("model must be fitted before calling predict")
        state = self._as_2d(proprioception, "proprioception")
        action = self._as_2d(actions, "actions")
        if len(state) != len(action):
            raise ValueError("proprioception and actions must have matching rows")
        features = np.concatenate([state, action], axis=1)
        if features.shape[1] != self.input_dim:
            raise ValueError(
                f"expected {self.input_dim} input features, received {features.shape[1]}"
            )
        design = np.concatenate(
            [features, np.ones((len(features), 1), dtype=np.float64)], axis=1
        )
        return design @ self.weights
