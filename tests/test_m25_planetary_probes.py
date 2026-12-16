import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

ROOT = Path(__file__).resolve().parents[1]
COLLECTOR_PATH = ROOT / "scripts" / "collect_m25_planetary_probes.py"
BENCHMARK_PATH = ROOT / "scripts" / "benchmark_m25_physics.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


collector = _load("collector_m25", COLLECTOR_PATH)
benchmark = _load("benchmark_m25", BENCHMARK_PATH)


def _model():
    return collector.mujoco.MjModel.from_xml_string(
        collector._model_xml(1.0, 0.8, 1500.0, 9.81, 1.0, 20.0)
    )


def test_randomized_probe_episode_repeats_by_seed_and_changes_across_seeds():
    model = _model()
    parameters = {
        "mass": 1.0, "friction": 0.8, "stiffness": 1500.0,
        "gravity": 9.81, "ground_friction": 1.0, "context_id": 2,
    }
    a = collector.run_episode(model, parameters, 19001, 0, 0, 0, 0, 0.0, 0.0)
    again = collector.run_episode(model, parameters, 19001, 0, 0, 0, 0, 0.0, 0.0)
    other = collector.run_episode(model, parameters, 19002, 1, 0, 1, 0, 0.0, 0.0)
    for key in a[0]:
        np.testing.assert_array_equal(a[0][key], again[0][key])
        assert np.isfinite(a[0][key]).all()
    assert a[2] == again[2]
    assert not np.array_equal(a[0]["command"], other[0]["command"])
    assert len(a[0]["command"]) != 440
    model = None


def test_collection_keeps_ground_truth_out_of_sensor_archive_and_matches_probe_seeds(tmp_path):
    sensors, evaluation, summaries = collector.collect_sweep(
        tmp_path, episodes_per_condition=2, base_seed=21000,
        masses=(0.5, 1.0), frictions=(0.2,), stiffnesses=(500.0,),
        contexts=collector.PLANET_CONTEXTS[:2],
        directions=(0.0, 90.0, 45.0), contact_offsets=(0.0, 0.035),
    )
    assert set(sensors) == {
        "command", "pusher_position_velocity", "touch_force",
        "tactile_pad_deflection", "tactile_pad_deflection_velocity",
        "imu_acceleration", "imu_angular_velocity",
    }
    assert {"object_position", "mass", "friction", "stiffness", "gravity",
            "condition_id", "probe_direction_deg"} <= set(evaluation)
    assert "object_position" not in sensors and "mass" not in sensors
    assert len(summaries) == len(np.unique(evaluation["episode_id"]))
    assert all(row["touch_samples_above_0_01N"] > 0 for row in summaries)
    assert all(np.isfinite(value).all() for value in sensors.values())

    # The same randomized action schedule is paired across physical contexts.
    seeds = evaluation["episode_seed"].reshape(-1)
    for seed in np.unique(seeds):
        episode_rows = np.flatnonzero(seeds == seed)
        episodes = np.unique(evaluation["episode_id"].reshape(-1)[episode_rows])
        assert len(episodes) > 1
        command_traces = []
        for episode_id in episodes:
            rows = np.flatnonzero(evaluation["episode_id"].reshape(-1) == episode_id)
            command_traces.append(sensors["command"][rows])
        for trace in command_traces[1:]:
            np.testing.assert_array_equal(trace, command_traces[0])


def test_benchmark_predictor_uses_sensor_targets_not_hidden_object_states(tmp_path):
    sensors, evaluation, _ = collector.collect_sweep(
        tmp_path, episodes_per_condition=2, base_seed=23000,
        masses=(0.5, 1.0), frictions=(0.2, 0.8), stiffnesses=(500.0, 1500.0),
        contexts=collector.PLANET_CONTEXTS[:2],
        directions=(0.0, 90.0, 45.0), contact_offsets=(0.0, 0.035),
    )
    x1, y1, meta1 = benchmark.make_samples(sensors, evaluation)
    changed = dict(evaluation)
    changed["object_position"] = evaluation["object_position"] + 123.0
    changed["object_velocity"] = evaluation["object_velocity"] - 456.0
    changed["mass"] = evaluation["mass"] * 7.0
    x2, y2, meta2 = benchmark.make_samples(sensors, changed)
    np.testing.assert_array_equal(x1, x2)
    np.testing.assert_array_equal(y1, y2)
    assert set(meta1) == set(meta2)

    masks = benchmark._split_masks(meta1)
    for name, (train, test, _) in masks.items():
        assert train.any() and test.any(), name
        assert not np.intersect1d(meta1["episode_id"][train],
                                  meta1["episode_id"][test]).size, name
    train, test, _ = masks["heldout_randomized_action_seeds"]
    assert not np.intersect1d(meta1["episode_seed"][train],
                              meta1["episode_seed"][test]).size
    assert set(np.unique(meta1["replicate_id"][test])) == {0}
    train, test, _ = masks["heldout_probe_direction"]
    assert set(np.unique(meta1["probe_direction_deg"][test])) == {45.0}
    assert not np.isclose(meta1["probe_direction_deg"][train], 45.0).any()
    train, test, _ = masks["heldout_contact_point"]
    assert np.allclose(meta1["contact_offset_m"][test], 0.035)
    assert not np.isclose(meta1["contact_offset_m"][train], 0.035).any()
