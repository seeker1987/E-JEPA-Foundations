import numpy as np

from e_jepa.m2 import (
    ProbeTrace,
    build_cross_probe_pairs,
    ResistanceEncoder,
    evaluate_cross_probe,
    evaluate_reidentification,
    evaluate_property_sensitivity,
    evaluate_nuisance_invariance,
    evaluate_contact_detection,
)


def make_trace(object_id, track_id, probe_id, mass, friction, stiffness,
               direction, magnitude, location=0.0):
    t = np.linspace(0.0, 1.0, 24)
    direction = np.asarray(direction, dtype=float)
    pulse = magnitude * np.sin(np.pi * t)[:, None] * direction[None, :]
    action = np.concatenate([pulse, location + 0.05 * pulse], axis=1)
    motion = pulse / (mass + 0.2 * friction)
    force = friction * pulse + stiffness * motion * 0.05
    return ProbeTrace(
        action=action,
        force=force,
        motion=motion,
        contact_track_id=track_id,
        probe_id=probe_id,
        evaluation_object_id=object_id,
        evaluation_properties={
            "mass": mass, "friction": friction, "stiffness": stiffness,
            "damping": 2.0 + 0.1 * mass,
        },
        nuisance={"probe_direction": str(probe_id), "probe_strength": magnitude},
    )


def make_population(start_id, count):
    traces = []
    for index in range(count):
        object_id = start_id + index
        mass = 0.5 + 0.4 * (object_id + 1)
        friction = 0.3 + 0.15 * (object_id + 1)
        stiffness = 2.0 + 0.7 * (object_id + 1)
        traces.append(make_trace(
            object_id, object_id, 0, mass, friction, stiffness,
            [1.0, 0.0], 0.35,
        ))
        traces.append(make_trace(
            object_id, object_id, 1, mass, friction, stiffness,
            [0.0, 1.0], 0.55,
        ))
    return traces


def test_pair_builder_uses_contact_tracks_not_object_metadata():
    traces = make_population(0, 4)
    pairs = build_cross_probe_pairs(traces, seed=4)
    assert len(pairs) > 0
    assert pairs.support.shape[0] == len(pairs.same_track)
    assert set(np.unique(pairs.same_track)) == {0.0, 1.0}
    assert not hasattr(pairs, "object_id")
    assert not hasattr(pairs, "evaluation_properties")


def test_encoder_fits_and_predicts_other_probe_response():
    train = make_population(0, 6)
    pairs = build_cross_probe_pairs(train, seed=3)
    model = ResistanceEncoder(latent_dim=5, epochs=80, seed=2).fit(pairs)
    support, query = train[0], train[1]
    prediction = model.predict_response(support, query)
    assert prediction.shape == query.response_features.shape
    assert np.isfinite(prediction).all()
    assert np.isfinite(model.encode(support)).all()
    assert len(model.history) == 80

    report = evaluate_cross_probe(model, [(support, query)])
    assert report["pairs"] == 1
    assert np.isfinite(report["cross_probe_rmse"])
    assert np.isfinite(report["query_only_rmse"])


def test_reidentification_and_property_metrics_are_evaluation_only():
    train = make_population(0, 6)
    model = ResistanceEncoder(latent_dim=5, epochs=80, seed=2).fit(
        build_cross_probe_pairs(train, seed=3)
    )
    held_out = make_population(20, 4)
    references = [trace for trace in held_out if trace.probe_id == 0]
    queries = [trace for trace in held_out if trace.probe_id == 1]
    report = evaluate_reidentification(model, references, queries)
    assert report["candidates"] == 4
    assert 0.0 <= report["top1_accuracy"] <= 1.0
    sensitivity = evaluate_property_sensitivity(model, held_out)
    assert sensitivity["pairs"] == 28
    assert np.isfinite(sensitivity["latent_physics_distance_correlation"])


def test_pair_builder_requires_multiple_contact_tracks():
    traces = make_population(0, 1)
    try:
        build_cross_probe_pairs(traces)
    except ValueError as exc:
        assert "two contact tracks" in str(exc)
    else:
        raise AssertionError("expected insufficient-track error")


def test_nuisance_invariance_metric_separates_conditions_from_objects():
    train = make_population(0, 6)
    model = ResistanceEncoder(latent_dim=5, epochs=60, seed=2).fit(
        build_cross_probe_pairs(train, seed=3)
    )
    held_out = make_population(20, 4)
    report = evaluate_nuisance_invariance(model, held_out, "probe_direction")
    assert report["nuisance_key"] == "probe_direction"
    assert report["cross_condition_pairs"] == 4
    assert report["between_object_pairs"] == 24
    assert np.isfinite(report["cross_condition_to_between_object_ratio"])


def test_contact_residual_is_compared_with_raw_touch_force():
    labels = np.array([0, 0, 0, 1, 1, 1])
    residual = np.array([[0.1], [0.2], [0.3], [1.0], [1.2], [1.4]])
    touch = np.array([[0.1], [0.2], [0.3], [0.2], [0.3], [0.4]])
    report = evaluate_contact_detection(labels, residual, touch)
    assert report["residual_roc_auc"] == 1.0
    assert report["raw_touch_roc_auc"] < report["residual_roc_auc"]
