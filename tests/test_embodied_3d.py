from pathlib import Path

import numpy as np
import pytest

from e_jepa.embodied_3d import Embodied3D, WorldFields


ROOT = Path(__file__).resolve().parents[1]
HEXAPOD = ROOT / "examples" / "hexapod_scout.xml"


def test_hexapod_mjcf_exposes_arbitrary_actions_and_sensor_modalities():
    world = Embodied3D(mjcf_path=HEXAPOD, fields=WorldFields(gravity_m_s2=(0, 0, 0)))
    try:
        assert world.model.nbody >= 20
        assert len(world.actuator_names) == 12
        assert "front_left_hip_motor" in world.action_spec
        expected = {
            "base_accelerometer", "base_gyroscope", "front_left_touch",
            "front_left_force", "front_left_torque", "front_left_hip_position",
            "front_left_knee_velocity",
        }
        assert expected <= set(world.sensor_names)
        obs = world.reset()
        assert set(obs) == set(world.sensor_names)
        assert all(np.isfinite(value).all() for value in obs.values())

        step = world.step({"front_left_hip_motor": 50.0}, substeps=4)
        assert step["action"]["front_left_hip_motor"] == 2.0
        assert step["time_s"] == pytest.approx(0.008)
        assert np.isfinite(step["sensors"]["front_left_force"]).all()
    finally:
        world.close()


def test_uniform_gravity_vector_and_custom_3d_force_field_affect_motion():
    fields = WorldFields(
        gravity_m_s2=(0.0, 0.0, 0.0),
        gravity_gradient_s2=((0, 0, 0), (0, 0, 0), (0, 0, 0)),
    )

    def constant_acceleration(_time, _position, _velocity, mass):
        return np.asarray([mass * 1.5, 0.0, 0.0]), np.zeros(3)

    with Embodied3D(
        mjcf_path=HEXAPOD, fields=fields,
        vector_fields=(constant_acceleration,),
    ) as world:
        np.testing.assert_array_equal(world.model.opt.gravity, [0.0, 0.0, 0.0])
        start_x = float(world.data.qpos[0])
        world.step({}, substeps=10)
        assert float(world.data.qpos[0]) > start_x


def test_spatial_gravity_gradient_and_linear_drag_validate_and_run():
    fields = WorldFields(
        gravity_m_s2=(0.0, 0.0, -1.62),
        gravity_gradient_s2=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.01)),
        linear_drag_kg_s=0.2,
        flow_velocity_m_s=(0.0, 0.1, 0.0),
    )
    with Embodied3D(mjcf_path=HEXAPOD, fields=fields) as world:
        world.step({}, substeps=5)
        assert np.isfinite(world.data.qpos).all()
        assert np.isfinite(world.data.qvel).all()
    with pytest.raises(ValueError, match="3x3"):
        WorldFields(gravity_gradient_s2=((0.0, 0.0, 0.0),))


def test_unknown_actions_and_malformed_custom_field_are_rejected():
    with Embodied3D(mjcf_path=HEXAPOD, fields=WorldFields(gravity_m_s2=(0, 0, 0))) as world:
        with pytest.raises(KeyError, match="unknown actuator"):
            world.step({"not_a_joint": 1.0})
    bad_field = lambda _t, _p, _v, _m: (np.zeros(2), np.zeros(3))
    with Embodied3D(
        mjcf_path=HEXAPOD,
        fields=WorldFields(gravity_m_s2=(0, 0, 0)),
        vector_fields=(bad_field,),
    ) as world:
        with pytest.raises(ValueError, match="two 3D vectors"):
            world.step({}, substeps=1)
