import numpy as np
import pytest

from e_jepa.physics_stimulator import (
    PhysicsStimulus,
    PhysicsWorld,
    rank_stimuli,
    simulate_stimulus,
    standard_physics_stimuli,
)


def _constant_force(name, force_N, steps=300, timestep_s=0.001):
    return PhysicsStimulus(
        name=name,
        law_targets=("test",),
        force_command_N=np.full(steps, force_N),
        timestep_s=timestep_s,
    )


def test_free_robot_obeys_newtons_second_law_and_imu_reports_gravity():
    world = PhysicsWorld(gravity_m_s2=3.71)
    stimulus = _constant_force("free-space", 4.0, steps=2)
    sensors, _ = simulate_stimulus(
        world, stimulus,
        initial_robot_position_m=-0.5,
        initial_object_position_m=0.5,
    )
    np.testing.assert_allclose(
        sensors["imu_specific_force_m_s2"][0], [4.0 / world.robot_mass_kg, 3.71]
    )


def test_static_and_kinetic_coulomb_friction_depend_on_normal_load():
    world = PhysicsWorld(
        object_mass_kg=1.0, surface_friction=0.5, gravity_m_s2=10.0,
        contact_stiffness_N_m=2000.0, contact_damping_N_s_m=20.0,
    )
    below_threshold, truth_low = simulate_stimulus(world, _constant_force("low", 3.0))
    above_threshold, truth_high = simulate_stimulus(world, _constant_force("high", 7.0))
    assert np.max(np.abs(truth_low["object_position_velocity"][:, 1])) < 1e-5
    assert np.max(np.abs(truth_high["object_position_velocity"][:, 1])) > 0.05
    assert np.max(above_threshold["touch_force_N"]) > np.max(below_threshold["touch_force_N"])


def test_sensor_force_matches_unilateral_kelvin_voigt_contact_law():
    world = PhysicsWorld(contact_stiffness_N_m=1700.0, contact_damping_N_s_m=12.0)
    sensors, truth = simulate_stimulus(world, _constant_force("contact", 9.0))
    object_velocity = truth["object_position_velocity"][:, 1:2]
    predicted = np.maximum(
        0.0,
        world.contact_stiffness_N_m * truth["contact_overlap_m"]
        + world.contact_damping_N_s_m * truth["contact_relative_velocity_m_s"],
    )
    # The separate relative velocity is the pre-integration contact velocity.
    np.testing.assert_allclose(sensors["touch_force_N"], predicted, rtol=2e-5, atol=2e-5)
    assert np.isfinite(object_velocity).all()


def test_probe_ranking_prefers_sensor_disagreement_and_is_deterministic():
    probes = standard_physics_stimuli()
    worlds = [
        PhysicsWorld(object_mass_kg=mass, surface_friction=0.2)
        for mass in (0.5, 2.0)
    ]
    first = rank_stimuli(probes, worlds)
    second = rank_stimuli(probes, worlds)
    assert [score.name for score in first] == [score.name for score in second]
    by_name = {score.name: score for score in first}
    assert by_name["gravity_reference"].expected_sensor_separation == 0.0
    assert by_name["impulse_and_coast"].expected_sensor_separation > 0.0
    safe_scores = [score for score in first if score.safe]
    unsafe_scores = [score for score in first if not score.safe]
    if safe_scores and unsafe_scores:
        assert first.index(safe_scores[-1]) < first.index(unsafe_scores[0])


def test_world_and_stimulus_reject_nonphysical_values():
    with pytest.raises(ValueError, match="must be positive"):
        PhysicsWorld(object_mass_kg=0.0)
    with pytest.raises(ValueError, match="nonnegative"):
        PhysicsWorld(surface_friction=-0.1)
    with pytest.raises(ValueError, match="nonempty finite"):
        PhysicsStimulus("bad", (), np.asarray([np.nan]), 0.001)


def test_sensor_and_hidden_state_archives_are_separate():
    sensors, evaluation = simulate_stimulus(
        PhysicsWorld(), standard_physics_stimuli()[1]
    )
    assert set(sensors) == {
        "command_force_N", "robot_position_velocity", "touch_force_N",
        "imu_specific_force_m_s2",
    }
    assert "object_position_velocity" not in sensors
    assert "object_mass_kg" not in sensors
    assert "object_position_velocity" in evaluation
    assert "object_mass_kg" in evaluation
