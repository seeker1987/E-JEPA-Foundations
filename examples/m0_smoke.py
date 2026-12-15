"""Run a short headless M0 episode and save aligned sensorimotor streams."""

from pathlib import Path

import numpy as np

from e_jepa.logging import EpisodeRecorder
from e_jepa.simulation import ACTION_SIZE, RSMEnvironment


def main() -> None:
    env = RSMEnvironment(max_episode_steps=200)
    observation, _ = env.reset(seed=7)
    recorder = EpisodeRecorder()
    rng = np.random.default_rng(7)

    for _ in range(env.max_episode_steps):
        action = rng.uniform(-0.15, 0.15, size=ACTION_SIZE)
        next_observation, _, _, truncated, info = env.step(action)
        recorder.record(
            observation,
            action,
            next_observation,
            info["actuator_output"],
            env.data.time,
        )
        observation = next_observation
        if truncated:
            break

    output = recorder.save(Path("runs") / "m0_smoke.npz")
    print(f"Saved {len(recorder)} transitions to {output}")
    print("Policy observation fields:", ", ".join(observation))
    env.close()


if __name__ == "__main__":
    main()
