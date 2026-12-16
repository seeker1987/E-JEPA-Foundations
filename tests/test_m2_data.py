import numpy as np

from e_jepa.m2_data import (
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
