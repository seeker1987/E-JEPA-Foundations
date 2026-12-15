"""Minimal aligned sensorimotor episode logging."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np


class EpisodeRecorder:
    """Record policy-visible streams and actuator output, not simulator truth."""

    def __init__(self) -> None:
        self._observations: list[dict[str, np.ndarray]] = []
        self._next_observations: list[dict[str, np.ndarray]] = []
        self._actions: list[np.ndarray] = []
        self._actuator_outputs: list[np.ndarray] = []
        self._times: list[float] = []

    def record(
        self,
        observation: Mapping[str, np.ndarray],
        action: np.ndarray,
        next_observation: Mapping[str, np.ndarray],
        actuator_output: np.ndarray,
        time_seconds: float,
    ) -> None:
        if set(observation) != set(next_observation):
            raise ValueError("observation schemas must match")
        self._observations.append({k: np.asarray(v).copy() for k, v in observation.items()})
        self._next_observations.append({k: np.asarray(v).copy() for k, v in next_observation.items()})
        self._actions.append(np.asarray(action, dtype=np.float32).copy())
        self._actuator_outputs.append(np.asarray(actuator_output, dtype=np.float32).copy())
        self._times.append(float(time_seconds))

    def save(self, path: str | Path) -> Path:
        """Write a compressed NPZ containing only logged sensorimotor streams."""
        if not self._actions:
            raise RuntimeError("cannot save an empty episode")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        keys = tuple(self._observations[0])
        arrays: dict[str, np.ndarray] = {
            "action": np.stack(self._actions),
            "actuator_output": np.stack(self._actuator_outputs),
            "time_seconds": np.asarray(self._times, dtype=np.float64),
        }
        for key in keys:
            arrays[f"observation_{key}"] = np.stack([item[key] for item in self._observations])
            arrays[f"next_observation_{key}"] = np.stack([item[key] for item in self._next_observations])
        np.savez_compressed(destination, **arrays)
        return destination

    def __len__(self) -> int:
        return len(self._actions)
