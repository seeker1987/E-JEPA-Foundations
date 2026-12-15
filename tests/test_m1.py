import numpy as np
import pytest
from e_jepa.m1 import TransitionDataset, collect_free_space_transitions, fit_and_evaluate
from e_jepa.prediction import LinearFreeSpaceModel


def test_free_space_collection_has_no_touch_and_reproducible():
    first = collect_free_space_transitions([31], steps_per_episode=30)
    second = collect_free_space_transitions([31], steps_per_episode=30)
    np.testing.assert_array_equal(first.state, second.state)
    np.testing.assert_array_equal(first.action, second.action)
    assert first.state.shape == (30, 16)
    assert first.action.shape == (30, 8)
    assert first.next_state.shape == (30, 16)


def test_train_validation_seed_overlap_is_rejected():
    state = np.zeros((4, 16))
    action = np.zeros((4, 8))
    target = np.ones((4, 16))
    train = TransitionDataset(state, action, target, np.array([1]*4), np.arange(4))
    validation = TransitionDataset(state, action, target, np.array([1]*4), np.arange(4))
    with pytest.raises(ValueError, match="disjoint"):
        fit_and_evaluate(train, validation)


def test_metrics_include_persistence_baseline():
    rng = np.random.default_rng(8)
    state = rng.normal(size=(100, 16))
    action = rng.normal(size=(100, 8))
    target = 0.7 * state + 0.1 * action[:, :1] + 0.02
    train = TransitionDataset(state, action, target, np.arange(100), np.arange(100))
    val_state = rng.normal(size=(40, 16))
    val_action = rng.normal(size=(40, 8))
    val_target = 0.7 * val_state + 0.1 * val_action[:, :1] + 0.02
    validation = TransitionDataset(val_state, val_action, val_target,
                                   np.arange(1000, 1040), np.arange(40))
    model, report = fit_and_evaluate(train, validation)
    assert isinstance(model, LinearFreeSpaceModel)
    assert report["samples"] == 40
    assert "persistence_rmse" in report
    assert len(report["per_dimension"]) == 16
