"""Compact learned forward model for E-JEPA v0.1.

Predicts the change in proprioceptive state caused by a motor command.
This is a small NumPy MLP so the first executable model has no heavyweight
runtime dependency. It is a baseline neural world model, not yet a JEPA
encoder/EMA-target architecture.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


class NeuralFreeSpaceModel:
    """Two-hidden-layer MLP trained to predict next-state delta."""

    def __init__(
        self, *, hidden_dim: int = 128, learning_rate: float = 1e-3,
        epochs: int = 300, batch_size: int = 128, weight_decay: float = 1e-5,
        seed: int = 0,
    ) -> None:
        if hidden_dim < 4 or learning_rate <= 0 or epochs < 1 or batch_size < 1:
            raise ValueError("invalid neural model configuration")
        if weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        self.hidden_dim = int(hidden_dim)
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)
        self.fitted = False
        self.history: list[float] = []

    @staticmethod
    def _matrix(value: ArrayLike, name: str) -> NDArray[np.float64]:
        result = np.asarray(value, dtype=np.float64)
        if result.ndim == 1:
            result = result[None, :]
        if result.ndim != 2 or not np.isfinite(result).all():
            raise ValueError(f"{name} must be a finite 1D or 2D array")
        return result

    @staticmethod
    def _fit_scale(x: NDArray[np.float64]):
        mean = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale < 1e-8] = 1.0
        return mean, scale

    def fit(self, state: ArrayLike, action: ArrayLike, next_state: ArrayLike):
        state = self._matrix(state, "state")
        action = self._matrix(action, "action")
        target_state = self._matrix(next_state, "next_state")
        if not (len(state) == len(action) == len(target_state)) or len(state) < 4:
            raise ValueError("training arrays must have equal length >= 4")
        if state.shape[1] != target_state.shape[1]:
            raise ValueError("state and next_state dimensions must match")

        x = np.concatenate([state, action], axis=1)
        delta = target_state - state
        self.x_mean, self.x_scale = self._fit_scale(x)
        self.y_mean, self.y_scale = self._fit_scale(delta)
        x = (x - self.x_mean) / self.x_scale
        y = (delta - self.y_mean) / self.y_scale

        rng = np.random.default_rng(self.seed)
        d_in, d_out = x.shape[1], y.shape[1]
        h = self.hidden_dim
        self.W1 = rng.normal(0, np.sqrt(2 / d_in), (d_in, h))
        self.b1 = np.zeros(h)
        self.W2 = rng.normal(0, np.sqrt(2 / h), (h, h))
        self.b2 = np.zeros(h)
        self.W3 = rng.normal(0, np.sqrt(1 / h), (h, d_out))
        self.b3 = np.zeros(d_out)
        params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
        first = [np.zeros_like(p) for p in params]
        second = [np.zeros_like(p) for p in params]
        step = 0
        self.history = []

        for _epoch in range(self.epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(x), self.batch_size):
                idx = order[start:start + self.batch_size]
                xb, yb = x[idx], y[idx]
                z1 = xb @ self.W1 + self.b1
                a1 = np.maximum(z1, 0.0)
                z2 = a1 @ self.W2 + self.b2
                a2 = np.maximum(z2, 0.0)
                pred = a2 @ self.W3 + self.b3
                err = pred - yb
                n = len(xb)
                dp = (2.0 / (n * d_out)) * err
                gW3 = a2.T @ dp + self.weight_decay * self.W3
                gb3 = dp.sum(axis=0)
                da2 = dp @ self.W3.T
                dz2 = da2 * (z2 > 0)
                gW2 = a1.T @ dz2 + self.weight_decay * self.W2
                gb2 = dz2.sum(axis=0)
                da1 = dz2 @ self.W2.T
                dz1 = da1 * (z1 > 0)
                gW1 = xb.T @ dz1 + self.weight_decay * self.W1
                gb1 = dz1.sum(axis=0)
                grads = [gW1, gb1, gW2, gb2, gW3, gb3]
                step += 1
                for i, (param, grad) in enumerate(zip(params, grads)):
                    first[i] = 0.9 * first[i] + 0.1 * grad
                    second[i] = 0.999 * second[i] + 0.001 * grad * grad
                    mhat = first[i] / (1 - 0.9**step)
                    vhat = second[i] / (1 - 0.999**step)
                    param -= self.learning_rate * mhat / (np.sqrt(vhat) + 1e-8)
            self.history.append(float(np.mean((self._forward(x) - y) ** 2)))
        self.fitted = True
        return self

    def _forward(self, x):
        return np.maximum(
            np.maximum(x @ self.W1 + self.b1, 0.0) @ self.W2 + self.b2, 0.0
        ) @ self.W3 + self.b3

    def predict(self, state: ArrayLike, action: ArrayLike) -> NDArray[np.float64]:
        if not self.fitted:
            raise RuntimeError("model must be fitted before predict")
        state = self._matrix(state, "state")
        action = self._matrix(action, "action")
        if len(state) != len(action):
            raise ValueError("state and action must have matching rows")
        x = (np.concatenate([state, action], axis=1) - self.x_mean) / self.x_scale
        delta = self._forward(x) * self.y_scale + self.y_mean
        return state + delta

    def save(self, path: str) -> None:
        if not self.fitted:
            raise RuntimeError("model must be fitted before save")
        np.savez_compressed(
            path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
            W3=self.W3, b3=self.b3, x_mean=self.x_mean, x_scale=self.x_scale,
            y_mean=self.y_mean, y_scale=self.y_scale,
            hidden_dim=np.asarray(self.hidden_dim), seed=np.asarray(self.seed),
        )
