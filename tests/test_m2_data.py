import numpy as np

from e_jepa.m2_data import (
    estimate_floor_shear_threshold,
    derive_sensor_contact_candidates,
    evaluate_contact_candidates,
    extract_contact_probes,
    save_probe_traces,
    load_probe_traces,
)


def test_extract_and_roundtrip_training_probes(tmp_path):
    n = 64
    rng = np.random.default_rng(12)
    episode = tmp_path / "episode.npz"
    action = rng.normal(size=(n, 8))
    pad_deflection = rng.normal(scale=0.002, size=(n, 4, 3))
    next_pad_deflection = pad_deflection + 0.001 * rng.normal(size=(n, 4, 3))
    pad_force = rng.normal(size=(n, 4, 3))
    next_pad_force = pad_force + 0.1 * rng.normal(size=(n, 4, 3))
    touch = np.zeros((n, 4))
    next_touch = np.zeros((n, 4))
    touch[0:32, 0] = 1.0
    next_touch[0:32, 0] = 1.1
    touch[32:64, 1] = 0.8
    next_touch[32:64, 1] = 0.9
    np.savez_compressed(
        episode, action=action,
        observation_touch_force=touch,
        next_observation_touch_force=next_touch,
        observation_tactile_pad_deflection=pad_deflection,
        next_observation_tactile_pad_deflection=next_pad_deflection,
        observation_tactile_pad_force_estimate=pad_force,
        next_observation_tactile_pad_force_estimate=next_pad_force,
    )
    mask = np.zeros((n, 4), dtype=bool)
    mask[:32, 0] = True
    mask[32:, 1] = True
    eval_ids = np.full((n, 4), -1, dtype=np.int64)
    eval_ids[:32, 0] = 7
    eval_ids[32:, 1] = 8

    traces = extract_contact_probes(
        episode, mask, window_steps=16, evaluation_object_ids=eval_ids
    )
    assert len(traces) == 4
    assert {item.contact_track_id for item in traces} == {0, 1}
    assert [item.evaluation_object_id for item in traces] == [7, 7, 8, 8]
    assert traces[0].force.shape == (16, 3)
    assert traces[0].motion.shape == (16, 6)
    np.testing.assert_allclose(
        traces[0].force, 0.5 * (pad_force[:16, 0] + next_pad_force[:16, 0])
    )
    np.testing.assert_allclose(
        traces[0].motion[:, :3], next_pad_deflection[:16, 0]
    )
    np.testing.assert_allclose(
        traces[0].motion[:, 3:],
        next_pad_deflection[:16, 0] - pad_deflection[:16, 0],
    )

    saved = tmp_path / "probes.npz"
    save_probe_traces(saved, traces)
    loaded = load_probe_traces(saved)
    assert len(loaded) == 4
    assert all(item.evaluation_object_id is None for item in loaded)
    np.testing.assert_array_equal(loaded[0].action, traces[0].action)



def test_floor_calibration_and_lateral_contact_candidates():
    rng = np.random.default_rng(91)
    floor_deflection = rng.normal(scale=0.0002, size=(256, 4, 3))
    threshold = estimate_floor_shear_threshold(
        floor_deflection, quantile=0.995, safety_factor=1.5
    )
    touch = np.full((3, 4), 1.0)
    deflection = np.zeros((3, 4, 3))
    deflection[1, 2, 0] = threshold * 2.0
    deflection[2, 1, 1] = threshold * 3.0
    candidates = derive_sensor_contact_candidates(
        touch, deflection, shear_threshold=threshold, min_touch_force=0.5
    )
    assert not candidates[0].any()
    assert candidates[1, 2]
    assert candidates[2, 1]
    assert candidates.sum() == 2


def test_contact_candidates_require_touch_and_lateral_deflection():
    touch = np.array([[0.0, 1.0]])
    deflection = np.zeros((1, 2, 3))
    deflection[0, :, 0] = 0.01
    candidates = derive_sensor_contact_candidates(
        touch, deflection, shear_threshold=0.001, min_touch_force=0.5
    )
    np.testing.assert_array_equal(candidates, [[False, True]])



def test_evaluate_sensor_contact_candidates_against_hidden_labels():
    labels = np.array([[False, True], [False, True], [True, False]])
    candidates = np.array([[False, True], [True, True], [True, False]])
    metrics = evaluate_contact_candidates(candidates, labels)
    assert metrics["true_positive"] == 3
    assert metrics["false_positive"] == 1
    assert metrics["false_negative"] == 0
    assert metrics["true_negative"] == 2
    assert metrics["precision"] == 0.75
    assert metrics["recall"] == 1.0
    assert metrics["false_positive_rate"] == 1 / 3
