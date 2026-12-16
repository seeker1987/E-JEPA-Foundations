import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "collect_v02_controlled_pushes.py"
_SPEC = importlib.util.spec_from_file_location("collect_v02_controlled_pushes", _SCRIPT)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC is not None and _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)
collect = _MODULE.collect


def test_controlled_push_produces_contact_and_object_motion_without_leaking_labels():
    sensors, evaluation = collect(cycles=2, mass=0.5, friction=0.4)
    assert set(sensors) == {"command", "pusher_position_velocity", "touch_force"}
    assert "object_position" not in sensors
    assert "mass" not in sensors
    assert set(evaluation) == {
        "object_position", "object_velocity", "mass", "friction", "stiffness", "damping"
    }
    n = len(sensors["command"])
    assert all(value.shape[0] == n for value in sensors.values())
    assert all(value.shape[0] == n for key, value in evaluation.items()
               if key in {"object_position", "object_velocity"})
    assert np.isfinite(np.concatenate([v.reshape(n, -1) for v in sensors.values()], axis=1)).all()
    assert sensors["touch_force"].max() > 0.01
    displacement = np.linalg.norm(evaluation["object_position"][-1] -
                                  evaluation["object_position"][0])
    assert displacement > 0.01
