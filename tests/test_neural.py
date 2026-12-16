import numpy as np
import pytest

from e_jepa.neural import NeuralFreeSpaceModel


def test_neural_forward_model_learns_nonlinear_dynamics():
    rng = np.random.default_rng(4)
    state = rng.normal(size=(600, 6))
    action = rng.uniform(-1, 1, size=(600, 3))
    delta = np.concatenate(
        [
            0.08 * np.tanh(state[:, :3] + action),
            0.015 * state[:, 3:6] ** 2,
        ],
        axis=1,
    )
    target = state + delta
    model = NeuralFreeSpaceModel(
        hidden_dim=48, learning_rate=0.003, epochs=180, batch_size=64, seed=3
    ).fit(state[:480], action[:480], target[:480])
    prediction = model.predict(state[480:], action[480:])
    learned = np.mean((prediction - target[480:]) ** 2)
    persistence = np.mean((state[480:] - target[480:]) ** 2)
    assert learned < persistence * 0.45
    assert np.isfinite(model.history).all()


def test_neural_model_requires_fit_and_rejects_bad_shapes():
    model = NeuralFreeSpaceModel()
    with pytest.raises(RuntimeError, match="fitted"):
        model.predict(np.zeros((2, 4)), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        model.fit(np.zeros((3, 4)), np.zeros((2, 2)), np.zeros((3, 4)))
