import pytest

from e_jepa.m3 import (
    InteroceptiveState,
    ViabilityConfig,
    combine_intrinsic_reward,
    update_interoception,
    viability_score,
    viability_valence,
)


def test_effort_drains_energy_and_nutrient_contact_refills_it():
    state = InteroceptiveState(energy=0.8, integrity=1.0)
    drained = update_interoception(
        state, effort=2.0, impact=0.0, nutrient_contact=False, dt=1.0
    )
    refilled = update_interoception(
        drained, effort=0.0, impact=0.0, nutrient_contact=True, dt=1.0
    )
    assert drained.energy == pytest.approx(0.72)
    assert refilled.energy == pytest.approx(0.92)


def test_only_impact_above_threshold_damages_integrity():
    state = InteroceptiveState()
    below = update_interoception(
        state, effort=0.0, impact=0.5, nutrient_contact=False, dt=1.0
    )
    above = update_interoception(
        state, effort=0.0, impact=2.5, nutrient_contact=False, dt=1.0
    )
    assert below.integrity == 1.0
    assert above.integrity == pytest.approx(0.8)


def test_state_is_bounded_at_zero_and_one():
    empty = update_interoception(
        InteroceptiveState(0.01, 0.01),
        effort=100.0, impact=100.0, nutrient_contact=False, dt=10.0,
    )
    full = update_interoception(
        InteroceptiveState(0.99, 0.99),
        effort=0.0, impact=0.0, nutrient_contact=True, dt=10.0,
    )
    assert empty == InteroceptiveState(0.0, 0.0)
    assert full == InteroceptiveState(1.0, 0.99)


def test_valence_is_change_in_weighted_viability():
    before = InteroceptiveState(energy=0.4, integrity=0.8)
    after = InteroceptiveState(energy=0.8, integrity=0.8)
    assert viability_score(before) == pytest.approx(0.6)
    assert viability_valence(before, after) == pytest.approx(0.2)
    assert viability_valence(before, before) == 0.0


def test_intrinsic_reward_combines_valence_and_curiosity():
    assert combine_intrinsic_reward(-0.2, 0.1, curiosity_weight=0.5) == pytest.approx(-0.15)


@pytest.mark.parametrize("state", [
    (-0.1, 1.0), (1.1, 1.0), (0.5, float("nan"))
])
def test_invalid_interoceptive_state_is_rejected(state):
    with pytest.raises(ValueError):
        InteroceptiveState(*state)


@pytest.mark.parametrize("kwargs", [
    {"effort": -1.0, "impact": 0.0, "nutrient_contact": False, "dt": 1.0},
    {"effort": 0.0, "impact": -1.0, "nutrient_contact": False, "dt": 1.0},
    {"effort": 0.0, "impact": 0.0, "nutrient_contact": False, "dt": 0.0},
])
def test_invalid_update_inputs_are_rejected(kwargs):
    with pytest.raises(ValueError):
        update_interoception(InteroceptiveState(), **kwargs)


def test_invalid_config_weights_are_rejected():
    with pytest.raises(ValueError):
        ViabilityConfig(energy_weight=0.0, integrity_weight=0.0)


def test_nutrient_contact_requires_an_observable_boolean():
    with pytest.raises(ValueError):
        update_interoception(
            InteroceptiveState(), effort=0.0, impact=0.0,
            nutrient_contact=1, dt=1.0,
        )
