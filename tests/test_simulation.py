import numpy as np
import pytest

pytest.importorskip("mujoco")

from e_jepa.simulation import ACTION_SIZE, RSMEnvironment


def test_reset_and_step_have_expected_sensor_streams():
    env = RSMEnvironment(object_count=3, max_episode_steps=4)
    obs, info = env.reset(seed=123)

    assert info["seed"] == 123
    assert info["simulator"] == "MuJoCo"
    assert info["simulator_version"] != "unknown"
    assert info["domain_randomization"]["mass_kg"] == [0.15, 8.0]
    assert obs["proprioception"].shape == (2 * ACTION_SIZE,)
    assert obs["imu_acceleration"].shape == (3,)
    assert obs["imu_angular_velocity"].shape == (3,)
    assert obs["touch_force"].shape == (5,)\n    assert obs["sensor_time"].shape == (1,)
    assert obs["tactile_pad_deflection"].shape == (4, 3)
    assert obs["tactile_pad_deflection_velocity"].shape == (4, 3)
    assert obs["tactile_pad_force_estimate"].shape == (4, 3)
    assert obs["efference_copy"].shape == (ACTION_SIZE,)
    assert all(np.isfinite(value).all() for value in obs.values())

    next_obs, reward, terminated, truncated, step_info = env.step(np.zeros(ACTION_SIZE))
    assert reward == 0.0
    assert not terminated
    assert not truncated
    assert step_info["actuator_output"].shape == (ACTION_SIZE,)
    np.testing.assert_array_equal(next_obs["efference_copy"], np.zeros(ACTION_SIZE))
    env.close()


def test_seed_reproduces_hidden_episode_parameters_but_not_in_observation():
    env = RSMEnvironment(object_count=4)
    first_obs, _ = env.reset(seed=44)
    first_eval = env.get_evaluation_state()
    second_obs, _ = env.reset(seed=44)
    second_eval = env.get_evaluation_state()

    first_params = [item["parameters"] for item in first_eval["objects"]]
    second_params = [item["parameters"] for item in second_eval["objects"]]
    assert first_params == second_params
    assert set(first_obs) == set(second_obs)
    assert "objects" not in first_obs
    assert "mass" not in first_obs
    env.close()


def test_episode_truncates_at_limit():
    env = RSMEnvironment(object_count=0, max_episode_steps=1)
    env.reset(seed=1)
    _, _, terminated, truncated, _ = env.step(np.zeros(ACTION_SIZE))
    assert not terminated
    assert truncated
    evaluation_mask = env.get_evaluation_object_contact_mask()
    assert evaluation_mask.shape == (4,)
    assert evaluation_mask.dtype == np.bool_
    assert not evaluation_mask.any(), "floor support must not count as object contact"
    env.close()


def test_invalid_actions_are_rejected():
    env = RSMEnvironment(object_count=0)
    env.reset(seed=2)
    with pytest.raises(ValueError):
        env.step(np.zeros(ACTION_SIZE + 1))
    with pytest.raises(ValueError):
        env.step(np.full(ACTION_SIZE, np.nan))
    env.close()


def test_seeded_episode_runs_with_finite_sensor_streams():
    env = RSMEnvironment(object_count=5, max_episode_steps=100)
    obs, _ = env.reset(seed=2026)
    rng = np.random.default_rng(2026)

    max_pad_force = 0.0
    for _ in range(100):
        action = rng.uniform(-0.15, 0.15, size=ACTION_SIZE)
        obs, _, terminated, truncated, info = env.step(action)
        assert not terminated
        assert np.isfinite(info["actuator_output"]).all()
        assert all(np.isfinite(value).all() for value in obs.values())
        max_pad_force = max(max_pad_force, float(obs["touch_force"].max()))
        np.testing.assert_allclose(
            obs["tactile_pad_force_estimate"],
            250.0 * obs["tactile_pad_deflection"]
            + 2.0 * obs["tactile_pad_deflection_velocity"],
            rtol=1e-5, atol=1e-6,
        )
        if truncated:
            break

    assert truncated
    assert env.steps == 100
    assert max_pad_force > 0.0, "foot touch sensors should register floor contact"
    assert np.abs(obs["tactile_pad_deflection"]).max() > 0.0
    env.close()



def test_sensor_time_is_monotonic_and_touch_channels_are_separately_addressable():
    env = RSMEnvironment(object_count=0, frame_skip=3)
    obs, _ = env.reset(seed=91)
    initial_time = float(obs["sensor_time"][0])
    assert obs["touch_force"].shape == (5,)
    previous_time = initial_time
    for _ in range(5):
        obs, *_ = env.step(np.zeros(ACTION_SIZE))
        current_time = float(obs["sensor_time"][0])
        assert current_time > previous_time
        previous_time = current_time
    expected_elapsed = 5 * 3 * env.timestep
    np.testing.assert_allclose(previous_time - initial_time, expected_elapsed, rtol=1e-6)
    env.close()
