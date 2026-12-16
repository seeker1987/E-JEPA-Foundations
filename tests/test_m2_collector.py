import numpy as np

from e_jepa.probing import scripted_probe_excitation
from e_jepa.simulation import ACTION_SIZE


def test_exploratory_probe_excitation_is_seeded_and_bounded():
    first = scripted_probe_excitation(20, np.random.default_rng(12))
    second = scripted_probe_excitation(20, np.random.default_rng(12))
    np.testing.assert_array_equal(first, second)
    assert first.shape == (ACTION_SIZE,)
    assert np.all(np.abs(first) <= 0.8)
