import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "collect_v02_sweep.py"
_SPEC = importlib.util.spec_from_file_location("collect_v02_sweep", _SCRIPT)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC is not None and _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)
collect_sweep = _MODULE.collect_sweep


def test_sweep_keeps_condition_labels_out_of_sensor_inputs_and_groups_episodes():
    sensors, evaluation, reports = collect_sweep(
        masses=[0.5, 1.0], frictions=[0.4], stiffnesses=[1000.0], cycles=1,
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
    # Every physical condition must produce both a real contact signal and
    # measurable object motion; aggregate success must not hide dead conditions.
    assert all(item["contact_samples_above_0_01N"] > 0 for item in reports)
    assert all(item["maximum_touch_force_N"] > 0.01 for item in reports)
    assert all(item["object_displacement_m"] > 0.01 for item in reports)
    assert np.isfinite(np.concatenate(
        [value.reshape(n, -1) for value in sensors.values()], axis=1
    )).all()
