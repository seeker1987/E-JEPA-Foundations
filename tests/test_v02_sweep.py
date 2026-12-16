import numpy as np
import pytest

pytest.importorskip("mujoco")

from scripts.collect_v02_sweep import collect_sweep


def test_sweep_keeps_condition_labels_out_of_sensor_inputs_and_groups_episodes():
    sensors, evaluation, reports = collect_sweep(
        masses=[0.5, 1.0],
        frictions=[0.4],
        stiffnesses=[1000.0],
        cycles=1,
    )
    assert set(sensors) == {"command", "pusher_position_velocity", "touch_force"}
    assert "mass" not in sensors
    assert "condition_id" not in sensors
    assert set(evaluation) == {
        "object_position", "object_velocity", "mass", "friction",
        "stiffness", "damping", "condition_id",
    }
    n = len(sensors["command"])
    assert all(value.shape[0] == n for value in sensors.values())
    assert all(value.shape[0] == n for value in evaluation.values())
    assert set(np.unique(evaluation["condition_id"]).tolist()) == {0, 1}
    assert len(reports) == 2
    assert all(item["steps"] > 0 for item in reports)
    assert np.isfinite(np.concatenate(
        [value.reshape(n, -1) for value in sensors.values()], axis=1
    )).all()
