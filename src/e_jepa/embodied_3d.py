"""3D articulated robot simulation with named actions, sensors, and fields.

MuJoCo supplies the rigid-body, joint, actuator, and contact solver. Robot
geometry and topology are supplied as MJCF, so one runner can load different
body shapes and sensor layouts without changing the action/sensor interface.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

import mujoco
import numpy as np


VectorField = Callable[
    [float, np.ndarray, np.ndarray, float], tuple[np.ndarray, np.ndarray]
]


@dataclass(frozen=True)
class WorldFields:
    """Configurable local environment fields, in SI units.

    ``gravity_gradient_s2`` adds a linear spatial gradient to uniform gravity.
    ``linear_drag_kg_s`` applies isotropic drag relative to ``flow_velocity_m_s``.
    Additional custom fields may be supplied as callbacks to ``Embodied3D``.
    """

    gravity_m_s2: tuple[float, float, float] = (0.0, 0.0, -9.81)
    gravity_gradient_s2: tuple[tuple[float, float, float], ...] = (
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
    )
    gravity_origin_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    linear_drag_kg_s: float = 0.0
    flow_velocity_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self):
        values = np.concatenate((
            np.asarray(self.gravity_m_s2, dtype=np.float64).reshape(-1),
            np.asarray(self.gravity_gradient_s2, dtype=np.float64).reshape(-1),
            np.asarray(self.gravity_origin_m, dtype=np.float64).reshape(-1),
            np.asarray(self.flow_velocity_m_s, dtype=np.float64).reshape(-1),
            np.asarray([self.linear_drag_kg_s], dtype=np.float64),
        ))
        if not np.isfinite(values).all():
            raise ValueError("field values must be finite")
        if np.asarray(self.gravity_m_s2).shape != (3,):
            raise ValueError("gravity_m_s2 must have three components")
        if np.asarray(self.gravity_gradient_s2).shape != (3, 3):
            raise ValueError("gravity_gradient_s2 must be a 3x3 matrix")
        if np.asarray(self.gravity_origin_m).shape != (3,):
            raise ValueError("gravity_origin_m must have three components")
        if np.asarray(self.flow_velocity_m_s).shape != (3,):
            raise ValueError("flow_velocity_m_s must have three components")
        if self.linear_drag_kg_s < 0:
            raise ValueError("linear_drag_kg_s must be nonnegative")


class Embodied3D:
    """Run arbitrary MJCF robot morphologies through a shared sensorimotor API.

    Every numeric sensor declared in MJCF is returned by its sensor name.
    Camera images are available with :meth:`render_camera`. Named actuator
    controls define the robot's action space. Custom environment callbacks
    return ``(force_xyz_N, torque_xyz_Nm)`` for each dynamic body.
    """

    def __init__(
        self,
        *,
        mjcf_path: str | Path | None = None,
        mjcf_xml: str | None = None,
        fields: WorldFields = WorldFields(),
        vector_fields: tuple[VectorField, ...] = (),
        assets: Mapping[str, bytes] | None = None,
    ):
        if (mjcf_path is None) == (mjcf_xml is None):
            raise ValueError("provide exactly one of mjcf_path or mjcf_xml")
        if mjcf_path is not None:
            self.model = mujoco.MjModel.from_xml_path(str(Path(mjcf_path).expanduser()))
        else:
            if assets:
                self.model = mujoco.MjModel.from_xml_string(mjcf_xml, assets=dict(assets))
            else:
                self.model = mujoco.MjModel.from_xml_string(mjcf_xml)
        self.data = mujoco.MjData(self.model)
        self.fields = fields
        self.vector_fields = tuple(vector_fields)
        self._set_fields(fields)
        self._sensor_slices = self._index_sensors()
        self._actuator_ids = self._index_actuators()
        self._renderer = None
        self._renderer_size = None
        mujoco.mj_forward(self.model, self.data)

    def _index_sensors(self) -> dict[str, slice]:
        result = {}
        for sensor_id in range(self.model.nsensor):
            name = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_id
            ) or f"sensor_{sensor_id}"
            start = int(self.model.sensor_adr[sensor_id])
            stop = start + int(self.model.sensor_dim[sensor_id])
            if name in result:
                raise ValueError(f"duplicate sensor name: {name}")
            result[name] = slice(start, stop)
        return result

    def _index_actuators(self) -> dict[str, int]:
        result = {}
        for actuator_id in range(self.model.nu):
            name = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_id
            ) or f"actuator_{actuator_id}"
            if name in result:
                raise ValueError(f"duplicate actuator name: {name}")
            result[name] = actuator_id
        return result

    def _set_fields(self, fields: WorldFields) -> None:
        self.fields = fields
        self.model.opt.gravity[:] = np.asarray(fields.gravity_m_s2, dtype=np.float64)
        self._gravity_gradient = np.asarray(fields.gravity_gradient_s2, dtype=np.float64)
        self._gravity_origin = np.asarray(fields.gravity_origin_m, dtype=np.float64)
        self._flow_velocity = np.asarray(fields.flow_velocity_m_s, dtype=np.float64)

    @property
    def sensor_names(self) -> tuple[str, ...]:
        return tuple(self._sensor_slices)

    @property
    def actuator_names(self) -> tuple[str, ...]:
        return tuple(self._actuator_ids)

    @property
    def action_spec(self) -> dict[str, dict[str, object]]:
        spec = {}
        for name, actuator_id in self._actuator_ids.items():
            limited = bool(self.model.actuator_ctrllimited[actuator_id])
            spec[name] = {
                "control_limited": limited,
                "control_range": tuple(float(x) for x in self.model.actuator_ctrlrange[actuator_id]),
            }
        return spec

    @property
    def sensor_spec(self) -> dict[str, dict[str, int]]:
        return {
            name: {"start": value.start, "stop": value.stop, "dimension": value.stop - value.start}
            for name, value in self._sensor_slices.items()
        }

    def reset(self) -> dict[str, np.ndarray]:
        mujoco.mj_resetData(self.model, self.data)
        self.data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self.sensors()

    def sensors(self) -> dict[str, np.ndarray]:
        return {
            name: self.data.sensordata[slc].copy()
            for name, slc in self._sensor_slices.items()
        }

    def _apply_fields(self) -> None:
        self.data.xfrc_applied[:] = 0.0
        for body_id in range(1, self.model.nbody):
            mass = float(self.model.body_mass[body_id])
            if mass <= 0.0:
                continue
            position = self.data.xipos[body_id].copy()
            velocity6 = np.zeros(6, dtype=np.float64)
            mujoco.mj_objectVelocity(
                self.model,
                self.data,
                mujoco.mjtObj.mjOBJ_BODY,
                body_id,
                velocity6,
                0,
            )
            velocity = velocity6[3:6]
            gradient_acceleration = self._gravity_gradient @ (position - self._gravity_origin)
            force = mass * gradient_acceleration
            force -= self.fields.linear_drag_kg_s * (velocity - self._flow_velocity)
            torque = np.zeros(3, dtype=np.float64)
            for field in self.vector_fields:
                extra_force, extra_torque = field(
                    float(self.data.time), position.copy(), velocity.copy(), mass
                )
                extra_force = np.asarray(extra_force, dtype=np.float64)
                extra_torque = np.asarray(extra_torque, dtype=np.float64)
                if extra_force.shape != (3,) or extra_torque.shape != (3,):
                    raise ValueError("custom fields must return two 3D vectors")
                if not np.isfinite(extra_force).all() or not np.isfinite(extra_torque).all():
                    raise ValueError("custom field force and torque must be finite")
                force += extra_force
                torque += extra_torque
            # MuJoCo stores Cartesian force first and torque second.
            self.data.xfrc_applied[body_id, 0:3] = force
            self.data.xfrc_applied[body_id, 3:6] = torque

    def step(
        self,
        action: Mapping[str, float],
        *,
        substeps: int = 1,
    ) -> dict[str, object]:
        """Apply named actuator commands, advance the world, return sensors."""
        if not isinstance(substeps, int) or substeps < 1:
            raise ValueError("substeps must be a positive integer")
        unknown = set(action) - set(self._actuator_ids)
        if unknown:
            raise KeyError(f"unknown actuator(s): {sorted(unknown)}")
        applied_action = {}
        self.data.ctrl[:] = 0.0
        for name, value in action.items():
            value = float(value)
            if not np.isfinite(value):
                raise ValueError(f"action for {name} must be finite")
            actuator_id = self._actuator_ids[name]
            if self.model.actuator_ctrllimited[actuator_id]:
                low, high = self.model.actuator_ctrlrange[actuator_id]
                value = float(np.clip(value, low, high))
            self.data.ctrl[actuator_id] = value
            applied_action[name] = value
        for _ in range(substeps):
            self._apply_fields()
            mujoco.mj_step(self.model, self.data)
        return {
            "time_s": float(self.data.time),
            "action": applied_action,
            "sensors": self.sensors(),
        }

    def render_camera(
        self,
        camera: str | int,
        *,
        width: int = 320,
        height: int = 240,
    ) -> np.ndarray:
        """Render a configured MJCF camera as an RGB frame."""
        if width <= 0 or height <= 0:
            raise ValueError("render dimensions must be positive")
        if self._renderer is None or self._renderer_size != (width, height):
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
            self._renderer_size = (width, height)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render().copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
            self._renderer_size = None

    def __enter__(self) -> "Embodied3D":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
