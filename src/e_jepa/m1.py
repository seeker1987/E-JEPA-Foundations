"""M1 data collection, deterministic splitting and baseline evaluation."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np
from numpy.typing import NDArray
from .free_space import FreeSpaceEnvironment
from .prediction import LinearFreeSpaceModel
from .simulation import ACTION_SIZE, JOINT_NAMES


@dataclass(frozen=True)
class TransitionDataset:
    state: NDArray[np.float64]
    action: NDArray[np.float64]
    next_state: NDArray[np.float64]
    seed: NDArray[np.int64]
    episode_step: NDArray[np.int64]

    def __len__(self) -> int:
        return int(self.state.shape[0])

    def save(self, path: str) -> None:
        np.savez_compressed(
            path, state=self.state, action=self.action,
            next_state=self.next_state, seed=self.seed,
            episode_step=self.episode_step,
        )


def collect_free_space_transitions(
    seeds: list[int], *, steps_per_episode: int = 400,
    action_hold: int = 8, touch_tolerance: float = 1e-7,
) -> TransitionDataset:
    """Collect transitions; reject any sample with non-zero tactile contact."""
    if not seeds or steps_per_episode < 2 or action_hold < 1:
        raise ValueError("provide seeds, at least two steps and positive action_hold")
    states, actions, next_states = [], [], []
    sample_seeds, episode_steps = [], []
    env = FreeSpaceEnvironment(max_episode_steps=steps_per_episode)
    try:
        for seed in seeds:
            observation, _ = env.reset(seed=seed)
            rng = np.random.default_rng(seed + 1_000_003)
            command = np.zeros(ACTION_SIZE, dtype=np.float64)
            for step in range(steps_per_episode):
                if step % action_hold == 0:
                    command = rng.uniform(-0.65, 0.65, size=ACTION_SIZE)
                current = observation
                next_observation, _, terminated, truncated, _ = env.step(command)
                current_touch = np.asarray(current["touch_force"], dtype=np.float64)
                next_touch = np.asarray(next_observation["touch_force"], dtype=np.float64)
                if (
                    np.max(np.abs(current_touch), initial=0.0) <= touch_tolerance
                    and np.max(np.abs(next_touch), initial=0.0) <= touch_tolerance
                ):
                    states.append(np.asarray(current["proprioception"], dtype=np.float64))
                    actions.append(command.copy())
                    next_states.append(np.asarray(next_observation["proprioception"], dtype=np.float64))
                    sample_seeds.append(seed)
                    episode_steps.append(step)
                observation = next_observation
                if terminated or truncated:
                    break
    finally:
        env.close()
    if not states:
        raise RuntimeError("no contact-free transitions were collected")
    return TransitionDataset(
        state=np.stack(states), action=np.stack(actions),
        next_state=np.stack(next_states),
        seed=np.asarray(sample_seeds, dtype=np.int64),
        episode_step=np.asarray(episode_steps, dtype=np.int64),
    )


def evaluate_predictor(
    model: LinearFreeSpaceModel, dataset: TransitionDataset,
) -> dict[str, Any]:
    """Compare learned predictions with persistence (zero-change) baseline."""
    prediction = model.predict(dataset.state, dataset.action)
    persistence = dataset.state
    error = prediction - dataset.next_state
    persistence_error = persistence - dataset.next_state
    per_dimension = {}
    names = ([f"qpos_{joint}" for joint in JOINT_NAMES]
             + [f"qvel_{joint}" for joint in JOINT_NAMES])
    for index, name in enumerate(names):
        per_dimension[name] = {
            "rmse": float(np.sqrt(np.mean(error[:, index] ** 2))),
            "mae": float(np.mean(np.abs(error[:, index]))),
            "persistence_rmse": float(np.sqrt(np.mean(persistence_error[:, index] ** 2))),
        }
    rmse = float(np.sqrt(np.mean(error ** 2)))
    persistence_rmse = float(np.sqrt(np.mean(persistence_error ** 2)))
    return {
        "samples": len(dataset),
        "aggregate_rmse": rmse,
        "aggregate_mae": float(np.mean(np.abs(error))),
        "persistence_rmse": persistence_rmse,
        "rmse_improvement_vs_persistence": (
            float(1.0 - rmse / persistence_rmse) if persistence_rmse > 0 else None
        ),
        "per_dimension": per_dimension,
    }


def fit_and_evaluate(
    train: TransitionDataset, validation: TransitionDataset, *, ridge: float = 1e-5,
) -> tuple[LinearFreeSpaceModel, dict[str, Any]]:
    if set(np.unique(train.seed)).intersection(np.unique(validation.seed)):
        raise ValueError("training and validation seeds must be disjoint")
    model = LinearFreeSpaceModel(ridge=ridge).fit(
        train.state, train.action, train.next_state
    )
    return model, evaluate_predictor(model, validation)


__all__ = [
    "TransitionDataset", "collect_free_space_transitions",
    "evaluate_predictor", "fit_and_evaluate",
]
