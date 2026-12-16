"""Integrity tests for the v0.2 sensor/evaluation archive boundary."""
import numpy as np
import pytest

pytest.importorskip("mujoco")

from scripts.collect_v02_object_outcomes import collect


def test_v02_archives_keep_hidden_outcomes_out_of_sensor_inputs():
    steps = 8
    object_count = 3
    sensors, evaluation = collect(seed=31415, steps=steps, object_count=object_count)

    # Every recorded stream must describe the same transitions.
    assert sensors
    assert all(array.shape[0] == steps for array in sensors.values())
    assert evaluation["object_positions"].shape == (steps, object_count, 3)
    assert evaluation["object_orientations"].shape == (steps, object_count, 4)
    assert evaluation["pad_object_contact"].shape == (steps, 4)

    # Physical properties and simulator object state are evaluation-only.
    forbidden = {
        "object_positions", "object_orientations", "object_ids",
        "mass", "friction", "stiffness", "damping", "pad_object_contact",
    }
    assert forbidden.isdisjoint(sensors)
    assert forbidden.issubset(evaluation)

    # Observable model inputs are finite and contain action/sensor streams only.
    expected_sensor_keys = {
        "action", "proprioception", "touch_force",
        "tactile_pad_force_estimate", "tactile_pad_deflection",
    }
    assert set(sensors) == expected_sensor_keys
    assert all(np.isfinite(array).all() for array in sensors.values())
    assert all(np.isfinite(evaluation[key]).all() for key in (
        "object_positions", "object_orientations",
        "mass", "friction", "stiffness", "damping",
    ))
