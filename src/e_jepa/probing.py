"""Deterministic, label-free motor excitation patterns for early M2 data collection."""
from __future__ import annotations

import numpy as np

from .simulation import ACTION_SIZE, LEG_NAMES


def scripted_probe_excitation(
    step: int, rng: np.random.Generator,
) -> np.ndarray:
    """Generate bounded multi-leg excitation without reading simulator state."""
    phase = step * 0.045
    action = np.zeros(ACTION_SIZE, dtype=np.float64)
    for leg_index in range(len(LEG_NAMES)):
        offset = leg_index * np.pi / 2.0
        action[2 * leg_index] = 0.55 * np.sin(phase + offset)
        action[2 * leg_index + 1] = 0.55 * np.sin(
            0.7 * phase + offset + np.pi / 2
        )
    action += rng.normal(0.0, 0.025, size=ACTION_SIZE)
    return np.clip(action, -0.8, 0.8)


__all__ = ["scripted_probe_excitation"]
