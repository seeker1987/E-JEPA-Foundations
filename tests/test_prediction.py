import numpy as np

from e_jepa.prediction import LinearFreeSpaceModel


def test_linear_free_space_model_recovers_linear_dynamics():
    rng = np.random.default_rng(7)
    state = rng.normal(size=(200, 2))
    action = rng.normal(size=(200, 1))
    next_state = np.column_stack(
        [0.8 * state[:, 0] + 0.3 * action[:, 0] + 0.1,
         0.5 * state[:, 1] - 0.2 * action[:, 0] - 0.05]
    )

    model = LinearFreeSpaceModel(ridge=0.0).fit(state, action, next_state)
    prediction = model.predict(state[:10], action[:10])

    np.testing.assert_allclose(prediction, next_state[:10], atol=1e-9)


def test_predict_requires_fit():
    model = LinearFreeSpaceModel()
    try:
        model.predict([[0.0]], [[0.0]])
    except RuntimeError:
        pass
    else:
        raise AssertionError("predict should fail before fit")
