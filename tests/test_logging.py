import numpy as np

from e_jepa.logging import EpisodeRecorder


def test_episode_recorder_saves_aligned_policy_streams(tmp_path):
    recorder = EpisodeRecorder()
    obs = {
        "proprioception": np.zeros(4, dtype=np.float32),
        "touch_force": np.zeros(2, dtype=np.float32),
    }
    next_obs = {key: value + 1 for key, value in obs.items()}
    recorder.record(obs, np.zeros(2), next_obs, np.ones(2), 0.01)
    output = recorder.save(tmp_path / "episode.npz")

    with np.load(output) as data:
        assert data["action"].shape == (1, 2)
        assert data["actuator_output"].shape == (1, 2)
        assert data["observation_proprioception"].shape == (1, 4)
        assert data["next_observation_touch_force"].shape == (1, 2)
        assert "object_mass" not in data.files
